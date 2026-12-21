"""Locked schema, 640x384 letterboxing, and D_action=142 codec for unjev/sm."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image

SM_WIDTH = 640
SM_HEIGHT = 384
SM_SCHEMA_VERSION = "unjev-sm-v1"

# Legacy 5-class & extended 6-class (with WAIT) action grammar
SM_ACTION_TYPES: tuple[str, ...] = ("click", "type", "scroll", "key", "done")
SM_ALL_ACTION_TYPES: tuple[str, ...] = ("click", "type", "scroll", "key", "done", "wait")
SM_ACTION_TYPE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SM_ACTION_TYPES)}
SM_ID_TO_ACTION_TYPE: dict[int, str] = {i: name for i, name in enumerate(SM_ACTION_TYPES)}
SM_ALL_ACTION_TYPE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SM_ALL_ACTION_TYPES)}
SM_ID_TO_ALL_ACTION_TYPE: dict[int, str] = {i: name for i, name in enumerate(SM_ALL_ACTION_TYPES)}

# Locked 6-class key vocabulary (#84 / #85)
SM_KEY_VOCAB: tuple[str, ...] = ("<NONE>", "enter", "tab", "escape", "backspace", "back")
SM_KEY_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SM_KEY_VOCAB)}
SM_ID_TO_KEY: dict[int, str] = {i: name for i, name in enumerate(SM_KEY_VOCAB)}

# Instruction token span space (index 0 = <NONE>, 1..63 = inclusive instruction token indices)
SM_TXT_MAX_LEN = 64

# Differentiable action vector dimensions: 5+137=142 (legacy) or 6+137=143 (with WAIT)
SM_NON_TYPE_DIM = 2 + 1 + len(SM_KEY_VOCAB) + 2 * SM_TXT_MAX_LEN
SM_ACTION_DIM = len(SM_ACTION_TYPES) + SM_NON_TYPE_DIM
SM_ACTION_DIM_6 = len(SM_ALL_ACTION_TYPES) + SM_NON_TYPE_DIM
assert SM_ACTION_DIM == 142 and SM_ACTION_DIM_6 == 143

SM_SPLITS: tuple[str, ...] = (
    "train",
    "val",
    "guiact_test",
    "omniact_test",
    "screenspot_v2",
    "ui_vision",
    "browser_holdout",
    "train_v2",
    "val_v2",
    "train_v3",
    "val_v3",
    "train_v4",
    "val_v4",
)

SM_BROWSER_TRAIN_THEMES: tuple[str, ...] = ("light_tailwind", "classic_bootstrap", "material_blue")
SM_BROWSER_OOD_THEMES: tuple[str, ...] = ("dark_slate", "retro_terminal")
SM_BROWSER_ALL_THEMES: tuple[str, ...] = SM_BROWSER_TRAIN_THEMES + SM_BROWSER_OOD_THEMES

SM_BROWSER_FAMILIES: tuple[str, ...] = (
    "web_form_submit",
    "web_search_enter",
    "web_scroll_click",
    "web_modal_dialog",
    "web_settings_multi",
    "web_minesweeper",
)

BBox = tuple[float, float, float, float]  # normalized (x0, y0, x1, y1) in [0, 1]


# ---------------------------------------------------------------------------
# Aspect-Preserving 640x384 Letterboxing & Exact Coordinate Remapping
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LetterboxTransform:
    orig_w: int
    orig_h: int
    target_w: int
    target_h: int
    scale: float
    pad_x: float
    pad_y: float
    resized_w: int
    resized_h: int

    def map_point_px(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Map pixel coordinates in original image -> normalized [0, 1]^2 on target canvas."""
        nx = (x_px * self.scale + self.pad_x) / float(self.target_w)
        ny = (y_px * self.scale + self.pad_y) / float(self.target_h)
        return (float(max(0.0, min(1.0, nx))), float(max(0.0, min(1.0, ny))))

    def map_point_norm(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Map [0, 1] normalized coordinates in original image -> normalized [0, 1]^2 on target canvas."""
        return self.map_point_px(x_norm * self.orig_w, y_norm * self.orig_h)

    def unmap_point_px(
        self,
        canvas_x: float,
        canvas_y: float,
        clamp: bool = True,
    ) -> tuple[float, float]:
        """Map pixel coordinates on target canvas -> pixel coordinates in original image.

        Exact inverse of ``map_point_px`` (with canvas pixels ``canvas_x = nx * target_w``,
        ``canvas_y = ny * target_h``). When ``clamp=True``, points falling inside letterbox
        padding bars clamp to ``[0, orig_w] x [0, orig_h]``.
        """
        if self.scale <= 0.0:
            return (0.0, 0.0)
        ox = (float(canvas_x) - self.pad_x) / self.scale
        oy = (float(canvas_y) - self.pad_y) / self.scale
        if clamp:
            ox = max(0.0, min(float(self.orig_w), ox))
            oy = max(0.0, min(float(self.orig_h), oy))
        return (float(ox), float(oy))

    def unmap_point_norm(
        self,
        x_norm: float,
        y_norm: float,
        clamp: bool = True,
    ) -> tuple[float, float]:
        """Map [0, 1]^2 normalized coordinates on target canvas -> [0, 1]^2 in original image.

        Exact inverse of ``map_point_norm``. When ``clamp=True``, points inside letterbox
        padding bars clamp to ``[0, 1]^2``.
        """
        ox_px, oy_px = self.unmap_point_px(
            float(x_norm) * float(self.target_w),
            float(y_norm) * float(self.target_h),
            clamp=clamp,
        )
        ow = float(max(1, self.orig_w))
        oh = float(max(1, self.orig_h))
        ux = ox_px / ow
        uy = oy_px / oh
        if clamp:
            ux = max(0.0, min(1.0, ux))
            uy = max(0.0, min(1.0, uy))
        return (float(ux), float(uy))

    def map_bbox_px(self, x0: float, y0: float, x1: float, y1: float) -> BBox:
        lx0, ly0 = self.map_point_px(min(x0, x1), min(y0, y1))
        lx1, ly1 = self.map_point_px(max(x0, x1), max(y0, y1))
        return (lx0, ly0, lx1, ly1)

    def map_bbox_norm(self, x0: float, y0: float, x1: float, y1: float) -> BBox:
        return self.map_bbox_px(x0 * self.orig_w, y0 * self.orig_h, x1 * self.orig_w, y1 * self.orig_h)

    def to_dict(self) -> dict[str, Any]:
        return {
            "orig_w": self.orig_w,
            "orig_h": self.orig_h,
            "scale": round(self.scale, 6),
            "pad_x": round(self.pad_x, 2),
            "pad_y": round(self.pad_y, 2),
        }


def compute_letterbox_transform(
    orig_w: int,
    orig_h: int,
    target_w: int = SM_WIDTH,
    target_h: int = SM_HEIGHT,
) -> LetterboxTransform:
    scale = min(target_w / float(max(1, orig_w)), target_h / float(max(1, orig_h)))
    resized_w = max(1, min(target_w, int(round(orig_w * scale))))
    resized_h = max(1, min(target_h, int(round(orig_h * scale))))
    pad_x = 0.5 * (target_w - resized_w)
    pad_y = 0.5 * (target_h - resized_h)
    return LetterboxTransform(
        orig_w=int(orig_w),
        orig_h=int(orig_h),
        target_w=int(target_w),
        target_h=int(target_h),
        scale=float(scale),
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        resized_w=resized_w,
        resized_h=resized_h,
    )


def letterbox_image(
    img: Image.Image,
    target_w: int = SM_WIDTH,
    target_h: int = SM_HEIGHT,
    bg_color: tuple[int, int, int] = (15, 20, 30),
) -> tuple[Image.Image, LetterboxTransform]:
    """Aspect-preserving resize + center pad to (target_w, target_h) RGB."""
    rgb = img.convert("RGB")
    ow, oh = rgb.size
    tf = compute_letterbox_transform(ow, oh, target_w=target_w, target_h=target_h)
    if ow == target_w and oh == target_h:
        return rgb, tf
    resized = rgb.resize((tf.resized_w, tf.resized_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), bg_color)
    canvas.paste(resized, (int(round(tf.pad_x)), int(round(tf.pad_y))))
    return canvas, tf


# ---------------------------------------------------------------------------
# Geometry & Action Dataclasses
# ---------------------------------------------------------------------------
def point_in_bbox(x: float, y: float, bbox: BBox) -> bool:
    return (bbox[0] <= x <= bbox[2]) and (bbox[1] <= y <= bbox[3])


def bbox_center(bbox: BBox) -> tuple[float, float]:
    return (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))


def bbox_l2_center(x: float, y: float, bbox: BBox) -> float:
    cx, cy = bbox_center(bbox)
    return math.hypot(x - cx, y - cy)


def bbox_boundary_dist(x: float, y: float, bbox: BBox) -> float:
    dx = max(bbox[0] - x, 0.0, x - bbox[2])
    dy = max(bbox[1] - y, 0.0, y - bbox[3])
    return math.hypot(dx, dy)


@dataclass(frozen=True)
class SmAction:
    """Canonical interpretable computer-use action for unjev/sm."""

    type: str  # "click" | "type" | "scroll" | "key" | "done" | "wait"
    x: float = 0.0
    y: float = 0.0
    scroll_dy: float = 0.0  # [-1, 1]: negative=scroll up, positive=scroll down
    key: str = "<NONE>"
    text: str = ""
    span_start: int = 0  # 0=<NONE>, 1..63 inclusive instruction token index
    span_end: int = 0

    def __post_init__(self) -> None:
        if self.type not in SM_ALL_ACTION_TYPE_TO_ID:
            raise ValueError(f"Invalid sm action type: {self.type!r}")
        object.__setattr__(self, "x", float(max(0.0, min(1.0, self.x))))
        object.__setattr__(self, "y", float(max(0.0, min(1.0, self.y))))
        object.__setattr__(self, "scroll_dy", float(max(-1.0, min(1.0, self.scroll_dy))))
        k = self.key.lower() if self.key else "<NONE>"
        if k not in SM_KEY_TO_ID:
            k = "<NONE>"
        object.__setattr__(self, "key", k if self.type == "key" else "<NONE>")
        s0 = max(0, min(SM_TXT_MAX_LEN - 1, int(self.span_start)))
        s1 = max(0, min(SM_TXT_MAX_LEN - 1, int(self.span_end)))
        if self.type != "type":
            s0, s1 = 0, 0
            object.__setattr__(self, "text", "")
        object.__setattr__(self, "span_start", s0)
        object.__setattr__(self, "span_end", s1)

    @property
    def type_id(self) -> int:
        return SM_ALL_ACTION_TYPE_TO_ID[self.type]

    @property
    def key_id(self) -> int:
        return SM_KEY_TO_ID[self.key]

    def canonical_str(self) -> str:
        if self.type == "click":
            return f"CLICK(x={self.x:.3f}, y={self.y:.3f})"
        if self.type == "type":
            shown = self.text if len(self.text) <= 28 else self.text[:25] + "..."
            return f'TYPE("{shown}")'
        if self.type == "scroll":
            direction = "DOWN" if self.scroll_dy >= 0 else "UP"
            return f"SCROLL({direction}, dy={self.scroll_dy:+.2f})"
        if self.type == "key":
            return f"KEY({self.key.upper()})"
        if self.type == "wait":
            return "WAIT()"
        return "DONE()"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "type_id": self.type_id,
            "x": round(self.x, 5),
            "y": round(self.y, 5),
            "xy_valid": self.type == "click",
            "scroll_dy": round(self.scroll_dy, 4),
            "key": self.key,
            "key_id": self.key_id,
            "text": self.text,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "canonical_str": self.canonical_str(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SmAction":
        return cls(
            type=str(d["type"]),
            x=float(d.get("x", 0.0)),
            y=float(d.get("y", 0.0)),
            scroll_dy=float(d.get("scroll_dy", 0.0)),
            key=str(d.get("key", "<NONE>")),
            text=str(d.get("text", "")),
            span_start=int(d.get("span_start", 0)),
            span_end=int(d.get("span_end", 0)),
        )


@dataclass(frozen=True)
class SmValidAction:
    """Valid optimal target mode for a step (supports bbox, point-radius, span/text, scroll dir, key, done)."""

    type: str
    mode_id: str
    widget_id: str = ""
    widget_label: str = ""
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    point: tuple[float, float] | None = None
    scroll_dir: int = 0  # -1=up, +1=down
    key: str = "<NONE>"
    text: str = ""
    span_start: int = 0
    span_end: int = 0

    def has_bbox(self) -> bool:
        return (self.bbox[2] > self.bbox[0] + 1e-6) and (self.bbox[3] > self.bbox[1] + 1e-6)

    def matches(self, action: SmAction, point_radius: float = 0.06) -> bool:
        if action.type != self.type:
            return False
        if self.type == "click":
            if self.has_bbox():
                return point_in_bbox(action.x, action.y, self.bbox)
            if self.point is not None:
                return math.hypot(action.x - self.point[0], action.y - self.point[1]) <= point_radius
            return False
        if self.type == "type":
            if self.span_start > 0 and action.span_start > 0:
                if action.span_start == self.span_start and action.span_end == self.span_end:
                    return True
            if self.text and action.text:
                return action.text.strip().lower() == self.text.strip().lower()
            return False
        if self.type == "scroll":
            if self.scroll_dir == 0:
                return abs(action.scroll_dy) >= 0.05
            return (action.scroll_dy * self.scroll_dir) > 0.0
        if self.type == "key":
            return action.key.lower() == self.key.lower()
        return True  # done

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "mode_id": self.mode_id,
            "widget_id": self.widget_id,
            "widget_label": self.widget_label,
            "bbox": [round(float(v), 5) for v in self.bbox],
            "point": [round(float(self.point[0]), 5), round(float(self.point[1]), 5)] if self.point else None,
            "scroll_dir": int(self.scroll_dir),
            "key": self.key,
            "text": self.text,
            "span_start": int(self.span_start),
            "span_end": int(self.span_end),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SmValidAction":
        b = d.get("bbox", [0.0, 0.0, 0.0, 0.0])
        pt = d.get("point")
        return cls(
            type=str(d["type"]),
            mode_id=str(d.get("mode_id", "")),
            widget_id=str(d.get("widget_id", "")),
            widget_label=str(d.get("widget_label", "")),
            bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            point=(float(pt[0]), float(pt[1])) if pt is not None else None,
            scroll_dir=int(d.get("scroll_dir", 0)),
            key=str(d.get("key", "<NONE>")),
            text=str(d.get("text", "")),
            span_start=int(d.get("span_start", 0)),
            span_end=int(d.get("span_end", 0)),
        )


@dataclass
class SmEpisodeSpec:
    """Serializable Playwright Chromium episode spec stored in episodes/browser_holdout.jsonl."""

    episode_id: str
    split: str
    holdout_bucket: str  # "in_dist" | "ood_visual" | "ood_text" | "ood_both"
    seed: int
    task_family: str
    theme: str
    instruction: str
    optimal_steps: int
    is_multimodal_discrete: bool
    canonical_signature: str
    app_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "holdout_bucket": self.holdout_bucket,
            "seed": self.seed,
            "task_family": self.task_family,
            "theme": self.theme,
            "instruction": self.instruction,
            "optimal_steps": self.optimal_steps,
            "is_multimodal_discrete": self.is_multimodal_discrete,
            "canonical_signature": self.canonical_signature,
            "app_config": self.app_config,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SmEpisodeSpec":
        return cls(
            episode_id=str(d["episode_id"]),
            split=str(d["split"]),
            holdout_bucket=str(d["holdout_bucket"]),
            seed=int(d["seed"]),
            task_family=str(d["task_family"]),
            theme=str(d["theme"]),
            instruction=str(d["instruction"]),
            optimal_steps=int(d["optimal_steps"]),
            is_multimodal_discrete=bool(d["is_multimodal_discrete"]),
            canonical_signature=str(d["canonical_signature"]),
            app_config=dict(d.get("app_config", {})),
        )


# ---------------------------------------------------------------------------
# Differentiable D_action = 142 (5-class) or 143 (6-class w/ WAIT) Vector Codec
# ---------------------------------------------------------------------------
def encode_sm_action_vector(action: SmAction, num_action_types: int = 5) -> np.ndarray:
    """Encode SmAction -> float32 `[142]` (5-class) or `[143]` (6-class with WAIT)."""
    n_types = int(num_action_types)
    if n_types not in (5, 6):
        raise ValueError(f"num_action_types must be 5 or 6, got {num_action_types}")
    if action.type_id >= n_types:
        raise ValueError(f"Action type {action.type!r} requires num_action_types >= {action.type_id + 1}, got {n_types}")
    xy0 = n_types
    sc0 = xy0 + 2
    k0 = sc0 + 1
    s0_off = k0 + len(SM_KEY_VOCAB)
    e0_off = s0_off + SM_TXT_MAX_LEN

    vec = np.zeros(n_types + SM_NON_TYPE_DIM, dtype=np.float32)
    vec[action.type_id] = 1.0
    if action.type == "click":
        vec[xy0] = 2.0 * action.x - 1.0
        vec[xy0 + 1] = 2.0 * action.y - 1.0
    if action.type == "scroll":
        vec[sc0] = float(max(-1.0, min(1.0, action.scroll_dy)))
    vec[k0 + (action.key_id if action.type == "key" else 0)] = 1.0
    if action.type == "type":
        s0 = max(0, min(SM_TXT_MAX_LEN - 1, action.span_start))
        s1 = max(0, min(SM_TXT_MAX_LEN - 1, action.span_end))
        vec[s0_off + s0] = 1.0
        vec[e0_off + s1] = 1.0
    else:
        vec[s0_off] = 1.0  # <NONE>
        vec[e0_off] = 1.0  # <NONE>
    return vec


def decode_sm_action_vector(
    vec: np.ndarray,
    instruction: str = "",
    span_decoder: Callable[[str, int, int], str] | None = None,
    unscale_gated: bool = False,
) -> SmAction:
    """Decode float32 `[142|143]` ParticleGAN output vector back into an interpretable SmAction."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n_types = int(arr.shape[0]) - SM_NON_TYPE_DIM
    if n_types not in (5, 6):
        raise ValueError(f"Expected sm action dim in ({SM_ACTION_DIM}, {SM_ACTION_DIM_6}), got {arr.shape[0]}")
    xy0 = n_types
    sc0 = xy0 + 2
    k0 = sc0 + 1
    s0_off = k0 + len(SM_KEY_VOCAB)
    e0_off = s0_off + SM_TXT_MAX_LEN

    p_type = arr[0:n_types]
    type_id = int(np.argmax(p_type))
    atype = SM_ID_TO_ALL_ACTION_TYPE[type_id]

    if atype == "click":
        xy = arr[xy0 : xy0 + 2].copy()
        if unscale_gated and p_type[0] > 1e-3:
            xy = np.clip(xy / float(p_type[0]), -1.0, 1.0)
        x = float(np.clip(0.5 * (xy[0] + 1.0), 0.0, 1.0))
        y = float(np.clip(0.5 * (xy[1] + 1.0), 0.0, 1.0))
        return SmAction(type="click", x=x, y=y)

    if atype == "scroll":
        dy = float(arr[sc0])
        if unscale_gated and p_type[2] > 1e-3:
            dy = float(np.clip(dy / float(p_type[2]), -1.0, 1.0))
        return SmAction(type="scroll", scroll_dy=dy)

    if atype == "key":
        kid = int(np.argmax(arr[k0 : k0 + len(SM_KEY_VOCAB)]))
        return SmAction(type="key", key=SM_ID_TO_KEY[kid])

    if atype == "type":
        s0 = int(np.argmax(arr[s0_off:e0_off]))
        s1 = int(np.argmax(arr[e0_off : e0_off + SM_TXT_MAX_LEN]))
        if s0 > 0 and s1 > 0 and s1 < s0:
            s0, s1 = s1, s0
        txt = ""
        if span_decoder is not None and instruction and s0 > 0 and s1 >= s0:
            txt = span_decoder(instruction, s0, s1)
        return SmAction(type="type", text=txt, span_start=s0, span_end=s1)

    if atype == "wait":
        return SmAction(type="wait")

    return SmAction(type="done")
