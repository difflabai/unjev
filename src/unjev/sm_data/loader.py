"""PyTorch Dataset loaders for data/unjev/sm (compatible with JevVisual101MLookup & HyperGAN)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from unjev.sm_data.integrity import sha256_file
from unjev.sm_env.schema import (
    SmAction,
    SmEpisodeSpec,
    SmValidAction,
    encode_sm_action_vector,
)
from unjev.vlm.visual101m import encode_sm_row_id


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class SmStepDataset(Dataset):
    """Flat 640x384 step dataset returning D_action=142 tensors + metadata for training & offline eval."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        source: str | None = None,
        holdout_bucket: str | None = None,
        include_alt_modes: bool = True,
        load_images: bool = False,
        image_range: str = "neg11",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.source = source
        self.holdout_bucket = holdout_bucket
        self.include_alt_modes = include_alt_modes
        self.load_images = load_images
        self.image_range = image_range

        step_path = self.root_dir / "steps" / f"{split}.jsonl"
        if not step_path.is_file():
            raise FileNotFoundError(f"Missing sm steps file: {step_path}")
        self.step_file_sha256 = sha256_file(step_path)

        all_rows = _load_jsonl(step_path)
        self.all_rows_by_id: dict[int, dict[str, Any]] = {int(r["row_id"]): r for r in all_rows}

        rows = all_rows
        if not include_alt_modes:
            rows = [r for r in rows if not r.get("is_alt_mode", False)]
        if source is not None:
            rows = [r for r in rows if r["source"] == source]
        if holdout_bucket is not None:
            rows = [r for r in rows if r["holdout_bucket"] == holdout_bucket]
        self.rows: list[dict[str, Any]] = rows

    def __len__(self) -> int:
        return len(self.rows)

    def resume_identity(self) -> dict[str, Any]:
        return {
            "dataset": "unjev-sm",
            "root_dir": str(self.root_dir),
            "split": self.split,
            "step_file_sha256": self.step_file_sha256,
            "source": self.source,
            "holdout_bucket": self.holdout_bucket,
            "include_alt_modes": self.include_alt_modes,
            "num_rows": len(self.rows),
        }

    def get_step_record(self, row_id: int) -> dict[str, Any]:
        return self.all_rows_by_id[int(row_id)]

    def get_pil_image(self, row_id: int) -> Image.Image:
        rec = self.all_rows_by_id[int(row_id)]
        return Image.open(self.root_dir / rec["image_path"]).convert("RGB")

    def get_valid_actions(self, row_id: int) -> list[SmValidAction]:
        rec = self.all_rows_by_id[int(row_id)]
        return [SmValidAction.from_dict(v) for v in rec["valid_actions"]]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return step tensors (`row_id` is split-local `0..N-1`; `global_row_id` encodes split for `JevVisual101MLookup(split='auto')`)."""
        rec = self.rows[idx]
        act_d = rec["action"]
        act = SmAction.from_dict(act_d)
        act_vec = encode_sm_action_vector(act)
        local_rid = int(rec["row_id"])
        global_rid = encode_sm_row_id(self.split, local_rid)

        item: dict[str, Any] = {
            "row_id": torch.tensor(local_rid, dtype=torch.long),
            "global_row_id": torch.tensor(global_rid, dtype=torch.long),
            "action_vec": torch.from_numpy(act_vec),
            "action_type_id": torch.tensor(int(act_d["type_id"]), dtype=torch.long),
            "click_xy": torch.tensor([float(act_d["x"]), float(act_d["y"])], dtype=torch.float32),
            "scroll_dy": torch.tensor(float(act_d["scroll_dy"]), dtype=torch.float32),
            "key_id": torch.tensor(int(act_d["key_id"]), dtype=torch.long),
            "span_start": torch.tensor(int(act_d["span_start"]), dtype=torch.long),
            "span_end": torch.tensor(int(act_d["span_end"]), dtype=torch.long),
            "is_multimodal_discrete": torch.tensor(bool(rec["is_multimodal_discrete"]), dtype=torch.bool),
        }

        if self.load_images:
            im = Image.open(self.root_dir / rec["image_path"]).convert("RGB")
            arr = np.asarray(im, dtype=np.float32)
            arr = (arr / 127.5 - 1.0) if self.image_range == "neg11" else (arr / 255.0)
            item["image"] = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
        return item


class SmBrowserEpisodeDataset:
    """Loader over episodes/browser_holdout.jsonl for live closed-loop Playwright Chromium evaluation."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "browser_holdout",
        holdout_bucket: str | None = None,
        task_family: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        ep_path = self.root_dir / "episodes" / f"{split}.jsonl"
        if not ep_path.is_file():
            raise FileNotFoundError(f"Missing sm episodes file: {ep_path}")
        self.episode_file_sha256 = sha256_file(ep_path)
        eps = [SmEpisodeSpec.from_dict(r) for r in _load_jsonl(ep_path)]
        if holdout_bucket is not None:
            eps = [e for e in eps if e.holdout_bucket == holdout_bucket]
        if task_family is not None:
            eps = [e for e in eps if e.task_family == task_family]
        self.episodes = eps

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> SmEpisodeSpec:
        return self.episodes[idx]

    def __iter__(self):
        return iter(self.episodes)
