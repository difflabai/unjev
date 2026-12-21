"""Strict SHA-256 + perceptual dHash & 16x16 L1 MAD (< 3.0) holdout-leakage blocker."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def compute_image_fingerprints(img: Image.Image) -> tuple[str, int, np.ndarray]:
    """Compute (sha256_24, dhash64, thumb16_flat_float32) for an RGB image."""
    rgb = img.convert("RGB")
    sha = hashlib.sha256(rgb.tobytes()).hexdigest()[:24]

    # 64-bit dHash (9x8 grayscale horizontal gradient)
    g98 = np.asarray(rgb.resize((9, 8), Image.Resampling.BILINEAR).convert("L"), dtype=np.int16)
    bits = (g98[:, 1:] > g98[:, :-1]).reshape(-1)
    dhash = 0
    for b in bits:
        dhash = (dhash << 1) | int(bool(b))

    # 16x16 grayscale thumbnail for fast L1 MAD perceptual collision check
    t16 = np.asarray(
        rgb.resize((16, 16), Image.Resampling.BILINEAR).convert("L"),
        dtype=np.float32,
    ).reshape(-1)
    return sha, dhash, t16


class HoldoutImageBlocklist:
    """Fast vectorized blocker catching exact SHA-256, dHash, AND 16x16 grayscale MAD < threshold."""

    def __init__(self, mad_threshold: float = 3.0) -> None:
        self.mad_threshold = float(mad_threshold)
        self.sha_set: set[str] = set()
        self.dhash_set: set[int] = set()
        self._thumbs_list: list[np.ndarray] = []
        self._thumbs_mat: np.ndarray | None = None  # [H, 256] float32

    def __len__(self) -> int:
        return len(self.sha_set)

    def add_image(self, img: Image.Image) -> str:
        sha, dh, t16 = compute_image_fingerprints(img)
        if sha not in self.sha_set:
            self.sha_set.add(sha)
            self.dhash_set.add(dh)
            self._thumbs_list.append(t16)
            self._thumbs_mat = None
        return sha

    def add_paths(self, paths: Iterable[Path]) -> int:
        added = 0
        for p in paths:
            if p.is_file():
                with Image.open(p) as im:
                    self.add_image(im)
                added += 1
        self.finalize()
        return added

    def finalize(self) -> None:
        if self._thumbs_list:
            self._thumbs_mat = np.stack(self._thumbs_list, axis=0).astype(np.float32, copy=False)
        else:
            self._thumbs_mat = np.zeros((0, 256), dtype=np.float32)

    def _ensure_mat(self) -> np.ndarray:
        if self._thumbs_mat is None:
            self.finalize()
        assert self._thumbs_mat is not None
        return self._thumbs_mat

    def check_fingerprints(self, sha: str, dhash: int, thumb16: np.ndarray) -> tuple[bool, str, float]:
        """Return (is_blocked, reason, min_mad)."""
        if sha in self.sha_set:
            return True, "sha256", 0.0
        if dhash in self.dhash_set:
            return True, "dhash", 0.0
        mat = self._ensure_mat()
        if mat.shape[0] == 0:
            return False, "", float("inf")
        mads = np.mean(np.abs(mat - thumb16[None, :]), axis=1)
        min_mad = float(np.min(mads))
        if min_mad < self.mad_threshold:
            return True, f"mad<{self.mad_threshold}", min_mad
        return False, "", min_mad

    def check_image(self, img: Image.Image) -> tuple[bool, str, str, float]:
        """Return (is_blocked, reason, sha256_24, min_mad)."""
        sha, dh, t16 = compute_image_fingerprints(img)
        blocked, reason, min_mad = self.check_fingerprints(sha, dh, t16)
        return blocked, reason, sha, min_mad


__all__ = [
    "HoldoutImageBlocklist",
    "compute_image_fingerprints",
]
