"""Shared contracts and dataclasses for the unjev Generalization Arena & Video Harness.

All Arena environments render crisp 960x576 RGB frames (`uint8`, shape `(576, 960, 3)`)
and expose the uniform `ArenaEnv` protocol so any trained checkpoint (or oracle/dummy agent)
can be evaluated across Minesweeper, Solitaire, Dino Runner, Visual Chess Elo, and Unseen Web
with zero environment-specific glue in the agent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

ARENA_WIDTH: int = 960
ARENA_HEIGHT: int = 576
ARENA_SUITES: tuple[str, ...] = ("minesweeper", "solitaire", "dino", "chess", "unseen_web")

ARENA_ACTION_TYPES: tuple[str, ...] = ("click", "type", "scroll", "key", "done", "wait")


@dataclass
class ArenaAction:
    """Interpretable agent action in normalized [0, 1]^2 canvas coordinates."""

    type: str
    x: float = 0.0
    y: float = 0.0
    text: str = ""
    scroll_dy: float = 0.0
    key: str = ""
    span_start: int = 0
    span_end: int = 0
    confidence: float = 1.0
    particle_xy: list[tuple[float, float]] = field(default_factory=list)
    particle_scores: list[float] = field(default_factory=list)
    particle_types: list[str] = field(default_factory=list)
    selected_particle: int = 0
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        self.type = str(self.type).lower().strip()
        if self.type not in ARENA_ACTION_TYPES:
            raise ValueError(f"Unsupported arena action type: {self.type!r} (expected {ARENA_ACTION_TYPES})")
        self.x = float(np.clip(float(self.x), 0.0, 1.0)) if self.type == "click" else 0.0
        self.y = float(np.clip(float(self.y), 0.0, 1.0)) if self.type == "click" else 0.0
        self.scroll_dy = float(np.clip(float(self.scroll_dy), -1.0, 1.0)) if self.type == "scroll" else 0.0
        self.key = str(self.key).lower().strip() if self.type == "key" else ""
        self.text = str(self.text or "") if self.type == "type" else ""
        self.span_start = int(self.span_start) if self.type == "type" else 0
        self.span_end = int(self.span_end) if self.type == "type" else 0
        self.confidence = float(self.confidence)
        self.selected_particle = int(self.selected_particle)
        self.latency_ms = float(self.latency_ms)

    def pixel_xy(self, width: int = ARENA_WIDTH, height: int = ARENA_HEIGHT) -> tuple[float, float]:
        """Convert normalized (x, y) into pixel coordinates on `(width, height)`."""
        return (self.x * float(width), self.y * float(height))

    def canonical_str(self) -> str:
        if self.type == "click":
            return f"CLICK({self.x:.3f}, {self.y:.3f})"
        if self.type == "type":
            return f'TYPE("{self.text}")'
        if self.type == "scroll":
            direction = "DOWN" if self.scroll_dy >= 0.0 else "UP"
            return f"SCROLL({self.scroll_dy:+.2f} {direction})"
        if self.type == "key":
            return f"KEY({self.key or 'enter'})"
        if self.type == "wait":
            return "WAIT()"
        return "DONE()"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "x": round(self.x, 5),
            "y": round(self.y, 5),
            "text": self.text,
            "scroll_dy": round(self.scroll_dy, 4),
            "key": self.key,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "confidence": round(self.confidence, 4),
            "selected_particle": self.selected_particle,
            "num_particles": len(self.particle_xy) if self.particle_xy else 1,
            "latency_ms": round(self.latency_ms, 2),
            "canonical_str": self.canonical_str(),
        }

    @classmethod
    def from_sm_action(
        cls,
        sm_action: Any,
        *,
        confidence: float = 1.0,
        particle_xy: list[tuple[float, float]] | None = None,
        particle_scores: list[float] | None = None,
        particle_types: list[str] | None = None,
        selected_particle: int = 0,
        latency_ms: float = 0.0,
    ) -> "ArenaAction":
        return cls(
            type=str(getattr(sm_action, "type", "done")),
            x=float(getattr(sm_action, "x", 0.0)),
            y=float(getattr(sm_action, "y", 0.0)),
            text=str(getattr(sm_action, "text", "")),
            scroll_dy=float(getattr(sm_action, "scroll_dy", 0.0)),
            key=str(getattr(sm_action, "key", "")),
            span_start=int(getattr(sm_action, "span_start", 0)),
            span_end=int(getattr(sm_action, "span_end", 0)),
            confidence=confidence,
            particle_xy=list(particle_xy or []),
            particle_scores=list(particle_scores or []),
            particle_types=list(particle_types or []),
            selected_particle=selected_particle,
            latency_ms=latency_ms,
        )


@dataclass
class ArenaObs:
    """Single-step visual + instruction observation returned by an `ArenaEnv`."""

    image_rgb: np.ndarray  # uint8 [576, 960, 3] RGB
    instruction: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.image_rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"ArenaObs.image_rgb must have shape (H, W, 3), got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        self.image_rgb = np.ascontiguousarray(arr)
        self.instruction = str(self.instruction)


@dataclass
class ArenaStepRecord:
    """Complete trace of one closed-loop step (for metrics + MP4 video overlays)."""

    step_idx: int
    frame_rgb: np.ndarray  # pre-action frame [576, 960, 3] uint8
    action: ArenaAction
    instruction: str = ""
    legal: bool = True
    hit: bool = False
    badge: str = ""
    hud_stats: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    after_frame_rgb: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        clean_info = {
            k: v
            for k, v in self.info.items()
            if not isinstance(v, np.ndarray)
        }
        return {
            "step_idx": int(self.step_idx),
            "instruction": self.instruction,
            "action": self.action.to_dict(),
            "legal": bool(self.legal),
            "hit": bool(self.hit),
            "badge": str(self.badge),
            "hud_stats": dict(self.hud_stats),
            "done": bool(self.done),
            "info": clean_info,
        }


@dataclass
class ArenaEpisodeResult:
    """Full episode summary + optional step frames for video rendering."""

    suite: str
    episode_id: str
    seed: int
    success: bool
    num_steps: int
    duration_sec: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    termination_reason: str = ""
    steps: list[ArenaStepRecord] = field(default_factory=list)
    final_frame_rgb: np.ndarray | None = None
    video_path: str | None = None

    def to_dict(self, *, include_steps: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "suite": self.suite,
            "episode_id": self.episode_id,
            "seed": int(self.seed),
            "success": bool(self.success),
            "num_steps": int(self.num_steps),
            "duration_sec": round(float(self.duration_sec), 3),
            "termination_reason": str(self.termination_reason),
            "metrics": dict(self.metrics),
            "video_path": self.video_path,
        }
        if include_steps:
            out["steps"] = [s.to_dict() for s in self.steps]
        return out


@dataclass
class ArenaSuiteResult:
    """Suite-level aggregation across episodes."""

    suite: str
    num_episodes: int
    metrics: dict[str, Any] = field(default_factory=dict)
    episodes: list[ArenaEpisodeResult] = field(default_factory=list)
    video_paths: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self, *, include_steps: bool = False) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "num_episodes": int(self.num_episodes),
            "metrics": dict(self.metrics),
            "video_paths": list(self.video_paths),
            "notes": list(self.notes),
            "episodes": [ep.to_dict(include_steps=include_steps) for ep in self.episodes],
        }


@dataclass
class VideoRenderConfig:
    """Rendering configuration shared between `runner.py` and `video.py`."""

    width: int = 1280
    height: int = 720
    fps: int = 24
    step_duration_sec: float = 0.75
    title_sec: float = 1.5
    summary_sec: float = 2.0
    show_particles: bool = True
    model_label: str = ""
    subtitle: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class ArenaEnv(Protocol):
    """Uniform protocol implemented by every Generalization Arena environment.

    Standard `step(action)` `info` keys (all optional with sensible defaults):
      - `legal: bool`               whether the action was valid/recognized
      - `hit: bool`                 whether the action made positive progress / legal move
      - `badge: str`                short HUD status badge (e.g., "MOVE e2->e4", "ILLEGAL", "JUMP")
      - `hud_stats: dict[str, Any]` compact stats rendered on the video HUD
      - `termination_reason: str`   reason string when `done=True`
    """

    suite_name: str
    max_steps: int

    def reset(self, seed: int = 0) -> ArenaObs: ...

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]: ...

    def episode_metrics(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class ArenaAgentProtocol(Protocol):
    """Uniform policy interface consumed by `runner.py` (supports real checkpoints or oracle/dummy agents)."""

    name: str

    def reset_episode(self) -> None: ...

    def act(self, obs: ArenaObs) -> ArenaAction: ...
