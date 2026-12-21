"""PyTorch Dataset loaders for MineOS steps and episodes (compatible with HyperGAN cache lookup)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from unjev.data.integrity import sha256_file
from unjev.env.schema import (
    Action,
    EpisodeSpec,
    ValidAction,
    encode_action_vector,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class MineOSStepDataset(Dataset):
    """Flat (screenshot, instruction) -> interpretable action dataset for training & offline eval.

    Supports both:
    - Direct image loading (tensor_01, tensor_neg11, or PIL)
    - Image-free mode (`load_images=False`) when using precomputed Jev-Vision-0.8B caches keyed by `row_id`.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        text_head: str = "char",
        holdout_bucket: str | None = None,
        task_family: str | None = None,
        include_alt_modes: bool = True,
        load_images: bool = True,
        image_range: str = "neg11",  # "neg11" ([-1, 1]) | "01" ([0, 1])
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.text_head = text_head
        self.holdout_bucket = holdout_bucket
        self.task_family = task_family
        self.include_alt_modes = include_alt_modes
        self.load_images = load_images
        self.image_range = image_range

        step_path = self.root_dir / "steps" / f"{split}.jsonl"
        if not step_path.is_file():
            raise FileNotFoundError(f"Missing steps file: {step_path}")
        self.step_file_sha256 = sha256_file(step_path)

        all_rows = _load_jsonl(step_path)
        self.all_rows_by_id: dict[int, dict[str, Any]] = {int(r["row_id"]): r for r in all_rows}

        rows = all_rows
        if not include_alt_modes:
            rows = [r for r in rows if not r.get("is_alt_mode", False)]
        if holdout_bucket is not None:
            rows = [r for r in rows if r["holdout_bucket"] == holdout_bucket]
        if task_family is not None:
            rows = [r for r in rows if r["task_family"] == task_family]
        self.rows: list[dict[str, Any]] = rows

    def __len__(self) -> int:
        return len(self.rows)

    def resume_identity(self) -> dict[str, Any]:
        """Deterministic identity dict (required by HyperGAN evaluation workers)."""
        return {
            "dataset": "mineos-xs",
            "root_dir": str(self.root_dir),
            "split": self.split,
            "step_file_sha256": self.step_file_sha256,
            "text_head": self.text_head,
            "holdout_bucket": self.holdout_bucket,
            "task_family": self.task_family,
            "include_alt_modes": self.include_alt_modes,
            "num_rows": len(self.rows),
        }

    def get_step_record(self, row_id: int) -> dict[str, Any]:
        return self.all_rows_by_id[int(row_id)]

    def get_pil_image(self, row_id: int) -> Image.Image:
        rec = self.all_rows_by_id[int(row_id)]
        return Image.open(self.root_dir / rec["image_path"]).convert("RGB")

    def get_valid_actions(self, row_id: int) -> list[ValidAction]:
        rec = self.all_rows_by_id[int(row_id)]
        return [ValidAction.from_dict(v) for v in rec["valid_actions"]]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.rows[idx]
        act_d = rec["action"]
        act = Action.from_dict(act_d)
        act_vec = encode_action_vector(act, text_head=self.text_head)

        item: dict[str, Any] = {
            "row_id": torch.tensor(int(rec["row_id"]), dtype=torch.long),
            "action_vec": torch.from_numpy(act_vec),
            "action_type_id": torch.tensor(int(act_d["type_id"]), dtype=torch.long),
            "click_xy": torch.tensor([float(act_d["x"]), float(act_d["y"])], dtype=torch.float32),
            "xy_valid": torch.tensor(bool(act_d["xy_valid"]), dtype=torch.bool),
            "text_vocab_id": torch.tensor(int(act_d["text_vocab_id"]), dtype=torch.long),
            "text_char_ids": torch.tensor(act_d["text_char_ids"], dtype=torch.long),
            "text_instruction_span": torch.tensor(act_d["text_instruction_span"], dtype=torch.long),
            "is_multimodal_discrete": torch.tensor(bool(rec["is_multimodal_discrete"]), dtype=torch.bool),
        }

        if self.load_images:
            im = Image.open(self.root_dir / rec["image_path"]).convert("RGB")
            arr = np.asarray(im, dtype=np.float32)
            if self.image_range == "neg11":
                arr = arr / 127.5 - 1.0
            else:
                arr = arr / 255.0
            item["image"] = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())

        return item


class MineOSEpisodeDataset:
    """Loader over episodes/{split}.jsonl yielding full EpisodeSpec objects for interactive rollout."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "test_holdout",
        holdout_bucket: str | None = None,
        task_family: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        ep_path = self.root_dir / "episodes" / f"{split}.jsonl"
        if not ep_path.is_file():
            raise FileNotFoundError(f"Missing episodes file: {ep_path}")
        self.episode_file_sha256 = sha256_file(ep_path)

        raw = _load_jsonl(ep_path)
        eps = [EpisodeSpec.from_dict(r) for r in raw]
        if holdout_bucket is not None:
            eps = [e for e in eps if e.holdout_bucket == holdout_bucket]
        if task_family is not None:
            eps = [e for e in eps if e.task_family == task_family]
        self.episodes: list[EpisodeSpec] = eps

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> EpisodeSpec:
        return self.episodes[idx]

    def __iter__(self):
        return iter(self.episodes)
