"""Zero-overhead HyperGAN [sampling] preview components for unjev/sm (320x192 16:10)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from unjev.sm_bridge.data import decode_sm_row_id, get_sm_metadata_store, render_sm_overlay_image
from unjev.sm_bridge.evaluation import score_sm_action
from unjev.sm_models.action_codec import decode_sm_action_objects


def _pil_to_hypergan_chw(img) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    return np.transpose(arr, (2, 0, 1)) / 127.5 - 1.0


class SmGtOverlayPreview(nn.Module):
    """Render ground-truth sm actions onto 320x192 Observatory previews (`[-1, 1]` `[B, 3, H, W]`).

    Runs PIL overlay rendering ONLY during `eval()` + `no_grad`/`inference_mode` preview sampling
    (e.g. HyperGAN's background preview worker), eliminating per-step training PIL/H2D overhead.
    """

    def __init__(
        self,
        root: str | Path = "data/unjev/sm",
        preview_width: int = 320,
        preview_height: int = 192,
    ) -> None:
        super().__init__()
        self.root = str(Path(root).expanduser().resolve())
        self.preview_width = int(preview_width)
        self.preview_height = int(preview_height)

    def __deepcopy__(self, memo: dict[int, Any]) -> "SmGtOverlayPreview":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.root = self.root
        result.preview_width = self.preview_width
        result.preview_height = self.preview_height
        return result

    def forward(self, row_id: torch.Tensor) -> torch.Tensor:
        flat_ids = row_id.reshape(-1)
        bsz = int(flat_ids.shape[0])
        if self.training or torch.is_grad_enabled():
            return torch.zeros(
                (bsz, 3, self.preview_height, self.preview_width),
                device=row_id.device,
                dtype=torch.float32,
            )
        rids = flat_ids.detach().cpu().tolist()
        store = get_sm_metadata_store(self.root)
        frames = np.empty((bsz, 3, self.preview_height, self.preview_width), dtype=np.uint8)
        for i, rid in enumerate(rids):
            split, local_idx = decode_sm_row_id(int(rid))
            frames[i] = store.get_gt_overlay_u8(split, local_idx, self.preview_width, self.preview_height)
        return torch.from_numpy(frames).to(device=row_id.device, dtype=torch.float32).div_(127.5).sub_(1.0)


class SmActionOverlayPreview(nn.Module):
    """Render predicted sm actions onto 320x192 Observatory previews (`[-1, 1]` `[B, 3, H, W]`)."""

    def __init__(
        self,
        root: str | Path = "data/unjev/sm",
        preview_width: int = 320,
        preview_height: int = 192,
        unscale_gated_xy: bool = True,
    ) -> None:
        super().__init__()
        self.root = str(Path(root).expanduser().resolve())
        self.preview_width = int(preview_width)
        self.preview_height = int(preview_height)
        self.unscale_gated_xy = bool(unscale_gated_xy)

    def __deepcopy__(self, memo: dict[int, Any]) -> "SmActionOverlayPreview":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.root = self.root
        result.preview_width = self.preview_width
        result.preview_height = self.preview_height
        result.unscale_gated_xy = self.unscale_gated_xy
        return result

    def forward(
        self,
        action: torch.Tensor,
        row_id: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            return torch.zeros(
                (action.shape[0], 3, self.preview_height, self.preview_width),
                device=action.device,
                dtype=torch.float32,
            )
        rids = row_id.detach().reshape(-1).cpu().tolist()
        store = get_sm_metadata_store(self.root)
        recs = [store.get_record_by_global_id(int(rid)) for rid in rids]
        instrs = [str(r.get("instruction", "")) for r in recs]
        preds = decode_sm_action_objects(
            action,
            instructions=instrs,
            txt_mask=txt_mask,
            unscale_gated_xy=self.unscale_gated_xy,
        )

        frames: list[np.ndarray] = []
        for pred, rid, rec in zip(preds, rids, recs):
            img = store.get_pil_image(int(rid))
            sc = score_sm_action(pred, rec)
            ov = render_sm_overlay_image(
                img,
                instruction=str(rec.get("instruction", "")),
                pred_action=pred,
                valid_actions=rec.get("valid_actions"),
                output_width=self.preview_width,
                output_height=self.preview_height,
                is_hit=bool(sc["exact_match"]),
            )
            frames.append(_pil_to_hypergan_chw(ov))
        return torch.from_numpy(np.stack(frames, axis=0)).to(device=action.device, dtype=torch.float32)


class SmParticleCloudPreview(nn.Module):
    """Render primary predicted action + K-particle cloud onto 320x192 Observatory previews."""

    def __init__(
        self,
        root: str | Path = "data/unjev/sm",
        preview_width: int = 320,
        preview_height: int = 192,
        unscale_gated_xy: bool = True,
    ) -> None:
        super().__init__()
        self.root = str(Path(root).expanduser().resolve())
        self.preview_width = int(preview_width)
        self.preview_height = int(preview_height)
        self.unscale_gated_xy = bool(unscale_gated_xy)

    def __deepcopy__(self, memo: dict[int, Any]) -> "SmParticleCloudPreview":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.root = self.root
        result.preview_width = self.preview_width
        result.preview_height = self.preview_height
        result.unscale_gated_xy = self.unscale_gated_xy
        return result

    def forward(
        self,
        action: torch.Tensor,
        cloud_actions: torch.Tensor,
        row_id: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            return torch.zeros(
                (action.shape[0], 3, self.preview_height, self.preview_width),
                device=action.device,
                dtype=torch.float32,
            )
        rids = row_id.detach().reshape(-1).cpu().tolist()
        store = get_sm_metadata_store(self.root)
        recs = [store.get_record_by_global_id(int(rid)) for rid in rids]
        instrs = [str(r.get("instruction", "")) for r in recs]
        preds = decode_sm_action_objects(
            action,
            instructions=instrs,
            txt_mask=txt_mask,
            unscale_gated_xy=self.unscale_gated_xy,
        )

        frames: list[np.ndarray] = []
        for idx, (pred, rid, rec) in enumerate(zip(preds, rids, recs)):
            mi = txt_mask[idx : idx + 1].expand(cloud_actions.shape[1], -1) if txt_mask is not None else None
            cloud = decode_sm_action_objects(
                cloud_actions[idx],
                instructions=[str(rec.get("instruction", ""))] * cloud_actions.shape[1],
                txt_mask=mi,
                unscale_gated_xy=self.unscale_gated_xy,
            )
            img = store.get_pil_image(int(rid))
            sc = score_sm_action(pred, rec)
            ov = render_sm_overlay_image(
                img,
                instruction=str(rec.get("instruction", "")),
                pred_action=pred,
                valid_actions=rec.get("valid_actions"),
                cloud_actions=cloud,
                output_width=self.preview_width,
                output_height=self.preview_height,
                is_hit=bool(sc["exact_match"]),
                title=f"K={len(cloud)} particles: {rec.get('instruction', '')}",
            )
            frames.append(_pil_to_hypergan_chw(ov))
        return torch.from_numpy(np.stack(frames, axis=0)).to(device=action.device, dtype=torch.float32)
