"""Zero-overhead HyperGAN [sampling] preview components for live Observatory visualization.

Produces crisp 3-column comparison strips in HyperGAN's Observatory viewer:
  Col 1: `GT Overlay` (`batch.real`) — screenshot + emerald valid bboxes + GT action
  Col 2: `Agent Pred` (`preview_pred`) — primary predicted action crosshair/badge + HIT/MISS
  Col 3: `16-Particle Cloud` (`preview_cloud`) — K=16 ParticleGAN samples overlaid live

All modules have `trainable = false` (0 parameters, 0 training-step overhead) and
keep dataset metadata outside `_modules`/`_buffers` so deepcopy & snapshots stay < 1 KB.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from unjev.env.renderer import pil_to_hypergan_tensor, render_action_overlay
from unjev.env.schema import ValidAction
from unjev.hypergan_bridge.data import get_step_metadata_store
from unjev.models.action_codec import decode_action_objects


class ActionOverlayPreview(nn.Module):
    """Render predicted actions onto their MineOS screenshots as `[-1, 1]` RGB `[B, 3, H, W]`."""

    def __init__(
        self,
        root: str | Path = "data/unjev/xs",
        text_head: str = "char",
        preview_size: int = 256,
        unscale_gated_xy: bool = True,
    ) -> None:
        super().__init__()
        self.root = str(Path(root).expanduser().resolve())
        self.text_head = str(text_head)
        self.preview_size = int(preview_size)
        self.unscale_gated_xy = bool(unscale_gated_xy)

    def __deepcopy__(self, memo: dict[int, Any]) -> "ActionOverlayPreview":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.root = self.root
        result.text_head = self.text_head
        result.preview_size = self.preview_size
        result.unscale_gated_xy = self.unscale_gated_xy
        return result

    def forward(self, action: torch.Tensor, row_id: torch.Tensor) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            # HyperGAN's _capture resolves sampling.output during train steps with grad enabled
            # even on trainable=false modules, whereas Observatory previews always run under
            # torch.no_grad() on ema_graph.eval(). Skip Pillow I/O completely during training.
            return torch.zeros(
                (action.shape[0], 3, self.preview_size, self.preview_size),
                device=action.device,
                dtype=torch.float32,
            )
        preds = decode_action_objects(
            action, text_head=self.text_head, unscale_gated_xy=self.unscale_gated_xy
        )
        rids = row_id.detach().reshape(-1).cpu().tolist()
        if len(preds) != len(rids):
            raise ValueError(f"action batch {len(preds)} != row_id batch {len(rids)}")

        store = get_step_metadata_store(self.root)
        frames: list[np.ndarray] = []
        for pred, rid in zip(preds, rids):
            rec = store.get_record_by_global_id(int(rid))
            img = store.get_pil_image(int(rid))
            valids = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
            ov = render_action_overlay(
                img,
                instruction=rec["instruction"],
                pred_action=pred,
                valid_actions=valids,
                output_size=self.preview_size,
            )
            frames.append(pil_to_hypergan_tensor(ov))
        stacked = np.stack(frames, axis=0)
        return torch.from_numpy(stacked).to(device=action.device, dtype=torch.float32)


class ParticleCloudLatents(nn.Module):
    """Expand preview latent `[B, Z]` into deterministic `[B, K, Z]` particle cloud draws.

    Slot 0 preserves the exact preview particle `latent[i]`; slots `1..K-1` draw
    diverse particles matched to the live preview cloud's empirical mean and RMS scale.
    """

    def __init__(self, num_particles: int = 16, seed: int = 10001) -> None:
        super().__init__()
        if num_particles < 2:
            raise ValueError(f"num_particles must be >= 2, got {num_particles}")
        self.num_particles = int(num_particles)
        self.seed = int(seed)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2:
            raise ValueError(f"Expected 2D latent [B, Z], got {tuple(latent.shape)}")
        bsz, z_dim = latent.shape
        device = latent.device
        dtype = latent.dtype

        # Deterministic CPU draw so CPU preview worker and GPU match identically
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        raw = torch.randn((bsz, self.num_particles, z_dim), generator=gen, dtype=torch.float32)
        raw = raw.to(device=device, dtype=dtype)

        # Match empirical particle cloud mean and scale from the preview draw
        mean = latent.mean(dim=0, keepdim=True).unsqueeze(1)
        rms = latent.sub(latent.mean(dim=0, keepdim=True)).pow(2).mean().sqrt().clamp(min=0.25)
        cloud = mean + raw * rms
        cloud[:, 0, :] = latent
        return cloud


class ParticleCloudPreview(nn.Module):
    """Render primary predicted action + K-particle cloud onto MineOS screenshots `[B, 3, H, W]`."""

    def __init__(
        self,
        root: str | Path = "data/unjev/xs",
        text_head: str = "char",
        preview_size: int = 256,
        unscale_gated_xy: bool = True,
    ) -> None:
        super().__init__()
        self.root = str(Path(root).expanduser().resolve())
        self.text_head = str(text_head)
        self.preview_size = int(preview_size)
        self.unscale_gated_xy = bool(unscale_gated_xy)

    def __deepcopy__(self, memo: dict[int, Any]) -> "ParticleCloudPreview":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.root = self.root
        result.text_head = self.text_head
        result.preview_size = self.preview_size
        result.unscale_gated_xy = self.unscale_gated_xy
        return result

    def forward(
        self,
        action: torch.Tensor,
        cloud_actions: torch.Tensor,
        row_id: torch.Tensor,
    ) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            return torch.zeros(
                (action.shape[0], 3, self.preview_size, self.preview_size),
                device=action.device,
                dtype=torch.float32,
            )
        if cloud_actions.ndim != 3:
            raise ValueError(f"Expected cloud_actions [B, K, D], got {tuple(cloud_actions.shape)}")
        bsz, num_k, _ = cloud_actions.shape
        preds = decode_action_objects(
            action, text_head=self.text_head, unscale_gated_xy=self.unscale_gated_xy
        )
        rids = row_id.detach().reshape(-1).cpu().tolist()
        if len(preds) != bsz or len(rids) != bsz:
            raise ValueError(f"Batch mismatch: action={len(preds)}, cloud={bsz}, row_id={len(rids)}")

        store = get_step_metadata_store(self.root)
        frames: list[np.ndarray] = []
        for i in range(bsz):
            rid = int(rids[i])
            rec = store.get_record_by_global_id(rid)
            img = store.get_pil_image(rid)
            valids = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
            cloud_objs = decode_action_objects(
                cloud_actions[i], text_head=self.text_head, unscale_gated_xy=self.unscale_gated_xy
            )
            ov = render_action_overlay(
                img,
                instruction=rec["instruction"],
                pred_action=preds[i],
                valid_actions=valids,
                extra_particles=cloud_objs,
                output_size=self.preview_size,
                title=f"K={num_k} particles: {rec['instruction']}",
            )
            frames.append(pil_to_hypergan_tensor(ov))
        stacked = np.stack(frames, axis=0)
        return torch.from_numpy(stacked).to(device=action.device, dtype=torch.float32)
