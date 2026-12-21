"""Zero-overhead HyperGAN auxiliary feature lookup backed by safetensors caches.

Design (HyperGAN #14 Contract #2):
- `JevFeatureLookup` (`role = "auxiliary"`, `trainable = false`) takes ONLY `row_id`
  (`[B]` int64, 1 element/sample — safely inside HyperGAN's 65,536-element non-image
  preview input budget) and returns:
      {"h_ans": [B, 1024], "h_vis_grid": [B, 144, 1024],
       "h_txt": [B, 32, 1024], "txt_mask": [B, 32]}
- Backing cache tensors & mmap handles live in a process-level singleton OUTSIDE
  `_modules` and `_buffers` with custom `__deepcopy__`, so `ema_graph` deepcopy,
  HyperGAN preview snapshots (`MAX_SNAPSHOT_BYTES = 1 GiB`), and checkpoints remain
  < 10 KB and never duplicate or serialize GB-scale feature caches.
- GPU calls keep the active split's fp16 safetensors resident on CUDA (~2.7 GB for
  train, ~0.3 GB for val) for <0.1 ms indexing.
- CPU calls (e.g. HyperGAN's `preview_worker` with `CUDA_VISIBLE_DEVICES=''`) perform
  zero-copy row slicing via `safetensors.safe_open(..., device="cpu")` without loading
  the full multi-GB cache into RAM.
- Global `row_id` encoding (`split_id * SPLIT_ROW_STRIDE + local_idx`, with `train=0`,
  `val=1`, `test_holdout=2`) allows ONE `[networks.jev_features]` component in a
  HyperGAN TOML config to serve training, val interval evaluations, and holdout evals
  transparently without split collisions!
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from .encoder import (
    JEV_HIDDEN_SIZE,
    JEV_IMAGE_SIZE,
    JEV_MAX_TXT_LEN,
    JEV_NUM_VIS_TOKENS,
)

SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test_holdout")
SPLIT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SPLIT_ORDER)}
ID_TO_SPLIT: dict[int, str] = {i: name for i, name in enumerate(SPLIT_ORDER)}
SPLIT_ROW_STRIDE: int = 1_000_000

CACHE_FILE_PREFIX = "jev_vision_08b_384"
REQUIRED_KEYS: tuple[str, ...] = ("h_ans", "h_vis_grid", "h_txt", "txt_mask")


def cache_safetensors_path(cache_dir: str | Path, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{CACHE_FILE_PREFIX}_{split}.safetensors"


def cache_metadata_path(cache_dir: str | Path, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{CACHE_FILE_PREFIX}_{split}.json"


def encode_row_id(split: str, local_idx: int) -> int:
    """Encode `(split, local_idx)` into a split-disjoint global integer row ID.

    Note that `encode_row_id("train", i) == i`, so plain `0..N_train-1` indices
    automatically map to the `train` split under `split="auto"`.
    """
    if split not in SPLIT_TO_ID:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLIT_ORDER}")
    idx = int(local_idx)
    if not 0 <= idx < SPLIT_ROW_STRIDE:
        raise ValueError(f"local_idx must be in [0, {SPLIT_ROW_STRIDE}), got {idx}")
    return SPLIT_TO_ID[split] * SPLIT_ROW_STRIDE + idx


def decode_row_id(row_id: int) -> tuple[str, int]:
    """Decode a global row ID back into `(split, local_idx)`."""
    rid = int(row_id)
    if rid < 0:
        raise ValueError(f"row_id must be non-negative, got {rid}")
    split_id, local_idx = divmod(rid, SPLIT_ROW_STRIDE)
    if split_id not in ID_TO_SPLIT:
        raise ValueError(
            f"Unknown split_id={split_id} decoded from row_id={rid} (valid: {ID_TO_SPLIT})"
        )
    return ID_TO_SPLIT[split_id], local_idx


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _SplitCacheStore:
    """Process-level singleton store for safetensors feature caches under one `cache_dir`."""

    def __init__(self, cache_dir: Path, verify_sha256: bool = True) -> None:
        self.cache_dir = cache_dir.resolve()
        self.verify_sha256 = bool(verify_sha256)
        self._lock = threading.Lock()
        self._verified_splits: set[str] = set()
        # Resident GPU tables: (split, device_str) -> {key: tensor}
        self._resident: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        # Open CPU mmap safetensors handles: split -> safe_open handle
        self._cpu_handles: dict[str, Any] = {}
        self._split_lengths: dict[str, int] = {}

    def _ensure_verified(self, split: str) -> Path:
        path = cache_safetensors_path(self.cache_dir, split)
        if split in self._verified_splits:
            return path
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Jev feature cache for split={split!r}: {path}. "
                f"Run scripts/extract_jev_cache.py first."
            )
        if self.verify_sha256:
            meta_path = cache_metadata_path(self.cache_dir, split)
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_steps_sha = meta.get("steps_sha256")
                steps_path = self.cache_dir.parent / "steps" / f"{split}.jsonl"
                if expected_steps_sha and steps_path.is_file():
                    actual_steps_sha = sha256_file(steps_path)
                    if actual_steps_sha != expected_steps_sha:
                        raise ValueError(
                            f"Jev feature cache {path.name} is stale: steps/{split}.jsonl "
                            f"sha256={actual_steps_sha[:12]} != cached {expected_steps_sha[:12]}. "
                            f"Rerun scripts/extract_jev_cache.py --force."
                        )
            with safe_open(str(path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                missing = [k for k in REQUIRED_KEYS if k not in keys]
                if missing:
                    raise ValueError(f"Jev cache {path} missing keys: {missing}")
                self._split_lengths[split] = int(f.get_slice("h_ans").get_shape()[0])
        else:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                self._split_lengths[split] = int(f.get_slice("h_ans").get_shape()[0])
        self._verified_splits.add(split)
        return path

    def _get_resident(self, split: str, device: torch.device) -> dict[str, torch.Tensor]:
        key = (split, str(device))
        cached = self._resident.get(key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._resident.get(key)
            if cached is not None:
                return cached
            path = self._ensure_verified(split)
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(path), framework="pt", device=str(device)) as f:
                for name in REQUIRED_KEYS:
                    tensors[name] = f.get_tensor(name)
            self._resident[key] = tensors
            return tensors

    def _get_cpu_handle(self, split: str) -> Any:
        handle = self._cpu_handles.get(split)
        if handle is not None:
            return handle
        with self._lock:
            handle = self._cpu_handles.get(split)
            if handle is not None:
                return handle
            path = self._ensure_verified(split)
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._cpu_handles[split] = handle
            return handle

    def lookup_split(
        self,
        split: str,
        local_ids: torch.Tensor,
        *,
        target_device: torch.device,
        resident_on_cuda: bool = True,
        resident_on_cpu: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Slice `[B]` rows from one split into float32/bool tensors on `target_device`."""
        use_resident = (target_device.type == "cuda" and resident_on_cuda) or (
            target_device.type == "cpu" and resident_on_cpu
        )
        if use_resident:
            table = self._get_resident(split, target_device)
            idx = local_ids.to(device=target_device, dtype=torch.long)
            n_rows = int(table["h_ans"].shape[0])
            if int(idx.min().item()) < 0 or int(idx.max().item()) >= n_rows:
                raise IndexError(
                    f"local_idx out of bounds for split={split!r} (size={n_rows}): "
                    f"min={int(idx.min().item())}, max={int(idx.max().item())}"
                )
            return {
                "h_ans": table["h_ans"].index_select(0, idx).float(),
                "h_vis_grid": table["h_vis_grid"].index_select(0, idx).float(),
                "h_txt": table["h_txt"].index_select(0, idx).float(),
                "txt_mask": table["txt_mask"].index_select(0, idx).bool(),
            }

        # Zero-copy safetensors slicing on CPU (no full multi-GB tensor load).
        handle = self._get_cpu_handle(split)
        idx_list = local_ids.detach().cpu().to(torch.long).tolist()
        n_rows = self._split_lengths[split]
        for i in idx_list:
            if not 0 <= i < n_rows:
                raise IndexError(
                    f"local_idx={i} out of bounds for split={split!r} (size={n_rows})"
                )

        slices = {name: handle.get_slice(name) for name in REQUIRED_KEYS}
        out: dict[str, torch.Tensor] = {}
        for name in REQUIRED_KEYS:
            sl = slices[name]
            rows = [sl[i : i + 1] for i in idx_list]
            stacked = torch.cat(rows, dim=0)
            if name == "txt_mask":
                out[name] = stacked.to(device=target_device, dtype=torch.bool)
            else:
                out[name] = stacked.to(device=target_device, dtype=torch.float32)
        return out


_CACHE_STORES: dict[tuple[str, bool], _SplitCacheStore] = {}
_CACHE_STORE_LOCK = threading.Lock()


def _get_cache_store(cache_dir: str | Path, verify_sha256: bool = True) -> _SplitCacheStore:
    resolved = str(Path(cache_dir).expanduser().resolve())
    key = (resolved, bool(verify_sha256))
    with _CACHE_STORE_LOCK:
        store = _CACHE_STORES.get(key)
        if store is None:
            store = _SplitCacheStore(Path(resolved), verify_sha256=verify_sha256)
            _CACHE_STORES[key] = store
        return store


def clear_cache_stores() -> None:
    """Release cached GPU/CPU handles (primarily for unit tests)."""
    with _CACHE_STORE_LOCK:
        _CACHE_STORES.clear()


class JevFeatureLookup(nn.Module):
    """HyperGAN auxiliary (`trainable = false`) module looking up cached Jev features.

    Takes only `row_id` (`[B]` int64) and returns:
      `{"h_ans": [B, 1024], "h_vis_grid": [B, 144, 1024],
        "h_txt": [B, 32, 1024], "txt_mask": [B, 32]}`
    with float32 feature tensors and bool `txt_mask` on `row_id.device`.
    """

    def __init__(
        self,
        cache_dir: str = "data/unjev/xs/cache",
        split: str = "auto",
        resident_on_cuda: bool = True,
        resident_on_cpu: bool = False,
        verify_sha256: bool = True,
    ) -> None:
        super().__init__()
        if split != "auto" and split not in SPLIT_TO_ID:
            raise ValueError(f"split must be 'auto' or one of {SPLIT_ORDER}, got {split!r}")
        self.cache_dir = str(Path(cache_dir).expanduser().resolve())
        self.split = str(split)
        self.resident_on_cuda = bool(resident_on_cuda)
        self.resident_on_cpu = bool(resident_on_cpu)
        self.verify_sha256 = bool(verify_sha256)
        self.hidden_size = JEV_HIDDEN_SIZE
        self.num_vis_tokens = JEV_NUM_VIS_TOKENS
        self.max_txt_len = JEV_MAX_TXT_LEN
        self.image_size = JEV_IMAGE_SIZE

    def __deepcopy__(self, memo: dict[int, Any]) -> "JevFeatureLookup":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.cache_dir = self.cache_dir
        result.split = self.split
        result.resident_on_cuda = self.resident_on_cuda
        result.resident_on_cpu = self.resident_on_cpu
        result.verify_sha256 = self.verify_sha256
        result.hidden_size = self.hidden_size
        result.num_vis_tokens = self.num_vis_tokens
        result.max_txt_len = self.max_txt_len
        result.image_size = self.image_size
        return result

    def forward(self, row_id: torch.Tensor) -> dict[str, torch.Tensor]:
        if not isinstance(row_id, torch.Tensor):
            raise TypeError(f"row_id must be a torch.Tensor, got {type(row_id).__name__}")
        flat_ids = row_id.reshape(-1)
        bsz = int(flat_ids.shape[0])
        if bsz == 0:
            raise ValueError("row_id batch must be non-empty")

        target_device = row_id.device
        store = _get_cache_store(self.cache_dir, verify_sha256=self.verify_sha256)

        if self.split != "auto":
            return store.lookup_split(
                self.split,
                flat_ids,
                target_device=target_device,
                resident_on_cuda=self.resident_on_cuda,
                resident_on_cpu=self.resident_on_cpu,
            )

        ids_long = flat_ids.to(dtype=torch.long)
        split_ids = torch.div(ids_long, SPLIT_ROW_STRIDE, rounding_mode="floor")
        local_ids = torch.remainder(ids_long, SPLIT_ROW_STRIDE)

        unique_splits = torch.unique(split_ids).detach().cpu().tolist()
        if len(unique_splits) == 1:
            sid = int(unique_splits[0])
            if sid not in ID_TO_SPLIT:
                raise ValueError(f"Unknown split_id={sid} in row_id")
            return store.lookup_split(
                ID_TO_SPLIT[sid],
                local_ids,
                target_device=target_device,
                resident_on_cuda=self.resident_on_cuda,
                resident_on_cpu=self.resident_on_cpu,
            )

        # Mixed-split batch fallback: lookup per split and scatter back into batch order.
        h_ans = torch.empty((bsz, self.hidden_size), dtype=torch.float32, device=target_device)
        h_vis = torch.empty(
            (bsz, self.num_vis_tokens, self.hidden_size), dtype=torch.float32, device=target_device
        )
        h_txt = torch.empty(
            (bsz, self.max_txt_len, self.hidden_size), dtype=torch.float32, device=target_device
        )
        txt_mask = torch.empty((bsz, self.max_txt_len), dtype=torch.bool, device=target_device)

        for sid in unique_splits:
            sid_int = int(sid)
            if sid_int not in ID_TO_SPLIT:
                raise ValueError(f"Unknown split_id={sid_int} in row_id")
            mask = split_ids == sid_int
            sub = store.lookup_split(
                ID_TO_SPLIT[sid_int],
                local_ids[mask],
                target_device=target_device,
                resident_on_cuda=self.resident_on_cuda,
                resident_on_cpu=self.resident_on_cpu,
            )
            h_ans[mask] = sub["h_ans"]
            h_vis[mask] = sub["h_vis_grid"]
            h_txt[mask] = sub["h_txt"]
            txt_mask[mask] = sub["txt_mask"]

        return {
            "h_ans": h_ans,
            "h_vis_grid": h_vis,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
        }
