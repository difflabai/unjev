"""``ArenaEnv`` adapter driving an NVIDIA NOCA standalone VM via ``NocaComputerClient``.

Bridges any trained ``unjev`` checkpoint (via ``ArenaAgent.from_run(...)``) and the
``unjev.arena.video`` MP4 renderer to a live NOCA VM desktop:
  - Aspect-preserving letterboxing of non-960x576 VM frames to ``960x576`` RGB
    matching training preprocessing (exact identity when VM runs natively at ``960x576``).
  - Exact inverse un-letterboxing of ``ArenaAction`` normalized click coordinates via
    ``LetterboxTransform.unmap_point_norm`` into NOCA half-open ``capture_px`` bounds.
  - Translation of all 6 ``ArenaAction`` types (``click``, ``type``, ``scroll``, ``key``,
    ``wait``, ``done``) into strict NOCA v0.0.1 ``POST /actions`` transactions using
    1-RTT ``final_successor`` frame reuse.
  - Automatic single refresh-and-retry on stale ``state_id`` / focus / geometry precondition
    errors, and graceful episode survival on rejected actions.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs
from unjev.sm_env.schema import LetterboxTransform, letterbox_image
from unjev.vm_env.noca_client import (
    NocaAPIError,
    NocaActionOutcome,
    NocaComputerClient,
    NocaScreenshot,
    NocaTerminalClient,
)

# Error codes that warrant one fresh screenshot + retry when no mutation has been dispatched yet.
REFRESHABLE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "state_stale",
        "state_expired",
        "state_not_found",
        "visual_target_stale",
        "visual_geometry_changed",
        "visual_focus_precondition_failed",
        "root_gone",
    }
)

_NOCA_KEY_MAP: dict[str, str] = {
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "escape": "escape",
    "esc": "escape",
    "backspace": "backspace",
    "space": "space",
    " ": "space",
    "arrowup": "up",
    "up": "up",
    "arrowdown": "down",
    "down": "down",
    "arrowleft": "left",
    "left": "left",
    "arrowright": "right",
    "right": "right",
    "delete": "delete",
    "del": "delete",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
}


@dataclass(frozen=True)
class NocaTaskSpec:
    """Declarative task specification for one NOCA VM episode."""

    instruction: str
    task_id: str = "noca_task"
    max_steps: int = 20
    reset_cmd: str | None = None
    check_cmd: str | None = None
    reset_fn: Callable[[int], None] | None = None
    check_fn: Callable[[], bool | Mapping[str, Any]] | None = None
    reset_settle_seconds: float = 0.25
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.instruction).strip():
            raise ValueError("NocaTaskSpec.instruction must be non-empty")
        if int(self.max_steps) < 1:
            raise ValueError(f"NocaTaskSpec.max_steps must be >= 1, got {self.max_steps}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_idx: int = 0) -> "NocaTaskSpec":
        instr = str(data.get("instruction") or "").strip()
        if not instr:
            raise ValueError(f"Task entry #{default_idx} is missing non-empty 'instruction'")
        tid = str(data.get("task_id") or data.get("id") or f"noca_task_{default_idx:03d}")
        return cls(
            instruction=instr,
            task_id=tid,
            max_steps=int(data.get("max_steps", 20)),
            reset_cmd=str(data["reset_cmd"]) if data.get("reset_cmd") else None,
            check_cmd=str(data["check_cmd"]) if data.get("check_cmd") else None,
            reset_settle_seconds=float(data.get("reset_settle_seconds", 0.25)),
            meta=dict(data.get("meta") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "max_steps": int(self.max_steps),
            "reset_cmd": self.reset_cmd,
            "check_cmd": self.check_cmd,
            "reset_settle_seconds": float(self.reset_settle_seconds),
            "meta": dict(self.meta),
        }


def load_noca_tasks(path: str | Path) -> list[NocaTaskSpec]:
    """Load tasks from a JSON object, JSON list, or JSONL file."""
    p = Path(path).expanduser().resolve()
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Task file is empty: {p}")

    if p.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                items = parsed
            elif isinstance(parsed, Mapping):
                items = list(parsed["tasks"]) if isinstance(parsed.get("tasks"), list) else [parsed]
            else:
                raise ValueError(f"Unsupported JSON root type in {p}: {type(parsed).__name__}")
        except json.JSONDecodeError:
            # Allow JSONL content even without .jsonl extension
            items = [json.loads(line) for line in text.splitlines() if line.strip()]

    return [NocaTaskSpec.from_dict(item, default_idx=i) for i, item in enumerate(items)]


class NocaVMEnv:
    """``ArenaEnv``-compatible wrapper driving a NOCA standalone VM desktop."""

    suite_name: str = "noca_vm"

    def __init__(
        self,
        client: NocaComputerClient,
        task: NocaTaskSpec | Sequence[NocaTaskSpec] | str,
        *,
        terminal_client: NocaTerminalClient | None = None,
        target_width: int = ARENA_WIDTH,
        target_height: int = ARENA_HEIGHT,
        letterbox_bg: tuple[int, int, int] = (15, 20, 30),
        wait_seconds: float = 0.75,
        post_action_delay: float = 0.0,
        scroll_amount: int = 5,
        clear_before_type: bool = False,
        media_type: str = "image/png",
        root_id: str | None = None,
        display_id: str | None = None,
        action_deadline_ms: int = 30_000,
        screenshot_deadline_ms: int = 10_000,
        max_stale_retries: int = 1,
        owns_clients: bool = False,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.terminal_client = terminal_client
        if isinstance(task, str):
            self._tasks: list[NocaTaskSpec] = [NocaTaskSpec(instruction=task)]
        elif isinstance(task, NocaTaskSpec):
            self._tasks = [task]
        else:
            task_list = list(task)
            if not task_list:
                raise ValueError("NocaVMEnv requires at least one NocaTaskSpec")
            self._tasks = task_list

        self._active_task: NocaTaskSpec = self._tasks[0]
        self.max_steps: int = int(self._active_task.max_steps)

        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.letterbox_bg = tuple(int(c) for c in letterbox_bg)
        self.wait_seconds = max(0.0, float(wait_seconds))
        self.post_action_delay = max(0.0, float(post_action_delay))
        self.scroll_amount = min(10_000, max(1, int(scroll_amount)))
        self.clear_before_type = bool(clear_before_type)
        self.media_type = str(media_type)
        self.root_id = root_id
        self.display_id = display_id
        self.action_deadline_ms = int(action_deadline_ms)
        self.screenshot_deadline_ms = int(screenshot_deadline_ms)
        self.max_stale_retries = max(0, int(max_stale_retries))
        self._owns_clients = bool(owns_clients)
        self._sleep_fn = sleep_fn

        # Per-episode mutable state
        self._seed: int = 0
        self._steps: int = 0
        self._terminated: bool = False
        self._termination_reason: str = ""
        self._done_called: bool = False
        self._current_shot: NocaScreenshot | None = None
        self._current_tf: LetterboxTransform | None = None
        self._last_obs: ArenaObs | None = None
        self._last_click_capture_px: tuple[float, float] | None = None
        self._rejected_actions: int = 0
        self._stale_retries: int = 0
        self._wait_steps: int = 0
        self._check_evaluated: bool = False
        self._check_passed: bool = False
        self._check_details: dict[str, Any] = {}

    def __enter__(self) -> "NocaVMEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_clients:
            self.client.close()
            if self.terminal_client is not None:
                self.terminal_client.close()

    @property
    def active_task(self) -> NocaTaskSpec:
        return self._active_task

    @property
    def current_state_id(self) -> str | None:
        return self._current_shot.state_id if self._current_shot is not None else None

    @property
    def current_transform(self) -> LetterboxTransform | None:
        return self._current_tf

    def _take_screenshot(self) -> NocaScreenshot:
        return self.client.screenshot(
            media_type=self.media_type,
            root_id=self.root_id,
            display_id=self.display_id,
            deadline_ms=self.screenshot_deadline_ms,
        )

    def _shot_to_obs(self, shot: NocaScreenshot) -> ArenaObs:
        lb_img, tf = letterbox_image(
            shot.image,
            target_w=self.target_width,
            target_h=self.target_height,
            bg_color=(self.letterbox_bg[0], self.letterbox_bg[1], self.letterbox_bg[2]),
        )
        arr = np.ascontiguousarray(np.asarray(lb_img, dtype=np.uint8))
        self._current_shot = shot
        self._current_tf = tf
        hud_stats = {
            "step": self._steps,
            "vm_res": f"{shot.width}x{shot.height}",
            "rejected": self._rejected_actions,
            "retries": self._stale_retries,
        }
        obs = ArenaObs(
            image_rgb=arr,
            instruction=self._active_task.instruction,
            meta={
                "task_id": self._active_task.task_id,
                "state_id": shot.state_id,
                "vm_width": shot.width,
                "vm_height": shot.height,
                "letterbox": tf.to_dict(),
                "hud_stats": hud_stats,
            },
        )
        self._last_obs = obs
        return obs

    def _unmap_norm_to_capture_px(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        assert self._current_shot is not None and self._current_tf is not None
        ux, uy = self._current_tf.unmap_point_norm(x_norm, y_norm, clamp=True)
        w = max(1, int(self._current_shot.width))
        h = max(1, int(self._current_shot.height))
        # Clamp strictly into NOCA's half-open [0, W) x [0, H) capture_px domain.
        cap_x = min(float(w - 1), max(0.0, ux * float(w)))
        cap_y = min(float(h - 1), max(0.0, uy * float(h)))
        return (round(cap_x, 2), round(cap_y, 2))

    def _default_scroll_capture_px(self) -> tuple[float, float]:
        assert self._current_shot is not None
        if self._last_click_capture_px is not None:
            w = max(1, int(self._current_shot.width))
            h = max(1, int(self._current_shot.height))
            return (
                min(float(w - 1), max(0.0, self._last_click_capture_px[0])),
                min(float(h - 1), max(0.0, self._last_click_capture_px[1])),
            )
        return (
            round(0.5 * float(max(1, self._current_shot.width - 1)), 2),
            round(0.5 * float(max(1, self._current_shot.height - 1)), 2),
        )

    def _build_actions_for(self, action: ArenaAction) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        """Translate one ``ArenaAction`` into strict NOCA ``POST /actions`` entries."""
        if action.type == "click":
            cx, cy = self._unmap_norm_to_capture_px(action.x, action.y)
            self._last_click_capture_px = (cx, cy)
            return (
                [
                    NocaComputerClient.build_click_action(
                        cx, cy, space="capture_px", button="left", count=1
                    )
                ],
                f"CLICK ({int(round(cx))},{int(round(cy))})",
                {"capture_px": [cx, cy]},
            )

        if action.type == "type":
            if not action.text:
                return (
                    [],
                    "EMPTY TYPE",
                    {"typed_text": "", "clear_before_type": self.clear_before_type},
                )
            acts: list[dict[str, Any]] = []
            if self.clear_before_type:
                acts.append(NocaComputerClient.build_hotkey_action(["control", "a"]))
                acts.append(NocaComputerClient.build_key_press_action("backspace"))
            acts.append(NocaComputerClient.build_type_text_action(action.text))
            shown = action.text if len(action.text) <= 20 else action.text[:17] + "..."
            return (
                acts,
                f'TYPE "{shown}"',
                {"typed_text": action.text, "clear_before_type": self.clear_before_type},
            )

        if action.type == "scroll":
            sx, sy = self._default_scroll_capture_px()
            direction = "down" if action.scroll_dy >= 0.0 else "up"
            mag = abs(float(action.scroll_dy))
            amount = (
                min(10_000, max(1, int(round(mag * self.scroll_amount))))
                if mag > 1e-6
                else self.scroll_amount
            )
            return (
                [
                    NocaComputerClient.build_scroll_action(
                        sx, sy, direction, amount, space="capture_px"
                    )
                ],
                f"SCROLL {direction.upper()} x{amount}",
                {"capture_px": [sx, sy], "direction": direction, "amount": amount},
            )

        if action.type == "key":
            raw_key = str(action.key or "").lower().strip()
            if raw_key in ("", "<none>"):
                return ([], "EMPTY KEY", {"key": raw_key})
            if raw_key == "back":
                return (
                    [NocaComputerClient.build_hotkey_action(["alt", "left"])],
                    "KEY BACK (Alt+Left)",
                    {"hotkey": ["alt", "left"]},
                )
            mapped = _NOCA_KEY_MAP.get(raw_key, raw_key)
            return (
                [NocaComputerClient.build_key_press_action(mapped)],
                f"KEY {mapped.upper()}",
                {"key": mapped},
            )

        raise ValueError(f"Unsupported action type for NOCA mutation dispatch: {action.type!r}")

    def _run_check_hook(self) -> None:
        if self._check_evaluated:
            return
        task = self._active_task
        if task.check_fn is not None:
            self._check_evaluated = True
            res = task.check_fn()
            if isinstance(res, Mapping):
                self._check_details = dict(res)
                self._check_passed = bool(res.get("success", res.get("passed", False)))
            else:
                self._check_passed = bool(res)
                self._check_details = {"passed": self._check_passed}
        elif task.check_cmd:
            self._check_evaluated = True
            if self.terminal_client is None:
                self._check_passed = False
                self._check_details = {"error": "check_cmd configured without terminal_client"}
            else:
                try:
                    tr = self.terminal_client.execute_command(task.check_cmd)
                    self._check_passed = bool(tr.success and tr.return_code == 0)
                    self._check_details = {
                        "return_code": tr.return_code,
                        "output": tr.output[:1000],
                        "error": tr.error,
                    }
                except NocaAPIError as exc:
                    self._check_passed = False
                    self._check_details = {
                        "error_code": exc.error_code,
                        "error": exc.message,
                    }

    def reset(self, seed: int = 0) -> ArenaObs:
        """Reset episode state, run optional task reset hook, and capture initial VM frame."""
        self._seed = int(seed)
        self._active_task = self._tasks[self._seed % len(self._tasks)]
        self.max_steps = int(self._active_task.max_steps)
        self._steps = 0
        self._terminated = False
        self._termination_reason = ""
        self._done_called = False
        self._last_click_capture_px = None
        self._rejected_actions = 0
        self._stale_retries = 0
        self._wait_steps = 0
        self._check_evaluated = False
        self._check_passed = False
        self._check_details = {}

        if self._active_task.reset_fn is not None:
            self._active_task.reset_fn(self._seed)
        elif self._active_task.reset_cmd:
            if self.terminal_client is None:
                raise RuntimeError(
                    f"Task {self._active_task.task_id!r} specifies reset_cmd but no terminal_client was provided"
                )
            self.terminal_client.execute_command(self._active_task.reset_cmd)
            if self._active_task.reset_settle_seconds > 0.0:
                self._sleep_fn(self._active_task.reset_settle_seconds)

        shot = self._take_screenshot()
        return self._shot_to_obs(shot)

    def _safe_refresh_obs(self, fallback_shot: NocaScreenshot | None = None) -> ArenaObs:
        if fallback_shot is not None:
            return self._shot_to_obs(fallback_shot)
        try:
            fresh = self._take_screenshot()
            return self._shot_to_obs(fresh)
        except NocaAPIError:
            assert self._last_obs is not None
            return self._last_obs

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        """Execute one ``ArenaAction`` on the NOCA VM and return ``(obs, done, info)``."""
        if self._current_shot is None or self._last_obs is None:
            raise RuntimeError("NocaVMEnv.step() called before reset()")

        if self._terminated:
            return (
                self._last_obs,
                True,
                {
                    "legal": False,
                    "hit": False,
                    "badge": "DONE",
                    "hud_stats": dict(self._last_obs.meta.get("hud_stats") or {}),
                    "termination_reason": self._termination_reason,
                },
            )

        self._steps += 1
        reached_cap = self._steps >= self.max_steps

        # 1. DONE action: terminate episode cleanly and evaluate optional check hook.
        if action.type == "done":
            self._done_called = True
            self._terminated = True
            self._termination_reason = "agent_done"
            self._run_check_hook()
            passed = self._check_passed if self._check_evaluated else True
            obs = self._last_obs
            return (
                obs,
                True,
                {
                    "legal": True,
                    "hit": bool(passed),
                    "badge": "DONE (PASS)" if (self._check_evaluated and self._check_passed) else "DONE",
                    "hud_stats": {
                        "step": self._steps,
                        "vm_res": f"{self._current_shot.width}x{self._current_shot.height}",
                        "rejected": self._rejected_actions,
                        "retries": self._stale_retries,
                    },
                    "termination_reason": self._termination_reason,
                    "check_evaluated": self._check_evaluated,
                    "check_passed": self._check_passed,
                },
            )

        # 2. WAIT action: sleep externally and capture fresh screenshot.
        if action.type == "wait":
            self._wait_steps += 1
            if self.wait_seconds > 0.0:
                self._sleep_fn(self.wait_seconds)
            obs = self._safe_refresh_obs()
            done = reached_cap
            if done:
                self._terminated = True
                self._termination_reason = "max_steps"
                self._run_check_hook()
            return (
                obs,
                done,
                {
                    "legal": True,
                    "hit": True,
                    "badge": f"WAIT {self.wait_seconds:.2f}s",
                    "hud_stats": dict(obs.meta.get("hud_stats") or {}),
                    "termination_reason": self._termination_reason,
                },
            )

        # 3. Mutating actions: click / type / scroll / key
        actions_payload, badge, extra_info = self._build_actions_for(action)
        if not actions_payload:
            self._rejected_actions += 1
            obs = self._last_obs
            done = reached_cap
            if done:
                self._terminated = True
                self._termination_reason = "max_steps"
                self._run_check_hook()
            return (
                obs,
                done,
                {
                    "legal": False,
                    "hit": False,
                    "badge": badge,
                    "hud_stats": dict(obs.meta.get("hud_stats") or {}),
                    "termination_reason": self._termination_reason,
                    **extra_info,
                },
            )

        outcome: NocaActionOutcome | None = None
        last_error_code: str | None = None
        last_error_msg: str | None = None
        retries_used = 0

        for attempt in range(self.max_stale_retries + 1):
            assert self._current_shot is not None
            idem_key = f"unjev-{uuid.uuid4().hex[:16]}"
            try:
                outcome = self.client.execute_actions(
                    self._current_shot.state_id,
                    actions_payload,
                    idempotency_key=idem_key,
                    deadline_ms=self.action_deadline_ms,
                )
            except NocaAPIError as exc:
                last_error_code = exc.error_code
                last_error_msg = exc.message
                if exc.error_code in REFRESHABLE_ERROR_CODES and attempt < self.max_stale_retries:
                    self._stale_retries += 1
                    retries_used += 1
                    try:
                        refreshed = self._take_screenshot()
                        self._shot_to_obs(refreshed)
                        actions_payload, badge, extra_info = self._build_actions_for(action)
                        continue
                    except NocaAPIError as refresh_exc:
                        last_error_code = refresh_exc.error_code
                        last_error_msg = refresh_exc.message
                outcome = None
                break

            # HTTP 200 ActionTransactionData — check per-action dispatch / preflight refusal!
            if outcome.all_dispatched:
                break

            err_code = outcome.first_error_code
            err_obj = outcome.first_error
            last_error_code = err_code or "action_refused"
            last_error_msg = str(err_obj.get("message")) if err_obj and err_obj.get("message") else "Action refused by controller"

            if (
                not outcome.any_dispatched
                and err_code in REFRESHABLE_ERROR_CODES
                and attempt < self.max_stale_retries
            ):
                self._stale_retries += 1
                retries_used += 1
                try:
                    refreshed = outcome.final_successor if outcome.final_successor is not None else self._take_screenshot()
                    self._shot_to_obs(refreshed)
                    actions_payload, badge, extra_info = self._build_actions_for(action)
                    continue
                except NocaAPIError as refresh_exc:
                    last_error_code = refresh_exc.error_code
                    last_error_msg = refresh_exc.message
            break

        if outcome is not None and outcome.all_dispatched:
            if self.post_action_delay > 0.0:
                self._sleep_fn(self.post_action_delay)
                try:
                    settled = self._take_screenshot()
                    obs = self._shot_to_obs(settled)
                    used_successor = False
                except NocaAPIError:
                    obs = self._safe_refresh_obs(fallback_shot=outcome.final_successor)
                    used_successor = outcome.final_successor is not None
            else:
                obs = self._safe_refresh_obs(fallback_shot=outcome.final_successor)
                used_successor = outcome.final_successor is not None
            legal = True
            hit = True
            info: dict[str, Any] = {
                "legal": legal,
                "hit": hit,
                "badge": badge,
                "hud_stats": dict(obs.meta.get("hud_stats") or {}),
                "transaction_id": outcome.transaction_id,
                "state_id": obs.meta.get("state_id"),
                "used_successor": used_successor,
                "stale_retries": retries_used,
                **extra_info,
            }
        else:
            self._rejected_actions += 1
            fallback = outcome.final_successor if outcome is not None else None
            obs = self._safe_refresh_obs(fallback_shot=fallback)
            info = {
                "legal": False,
                "hit": False,
                "badge": f"REJECTED:{last_error_code or 'error'}",
                "hud_stats": dict(obs.meta.get("hud_stats") or {}),
                "error_code": last_error_code,
                "error_message": last_error_msg,
                "stale_retries": retries_used,
                **extra_info,
            }

        done = reached_cap
        if done:
            self._terminated = True
            self._termination_reason = "max_steps"
            self._run_check_hook()
        info["termination_reason"] = self._termination_reason
        return obs, done, info

    def episode_metrics(self) -> dict[str, Any]:
        """Return suite-agnostic metrics compatible with ``unjev.arena.runner`` and ``video.py``."""
        if self._steps > 0 and not self._check_evaluated:
            self._run_check_hook()

        vm_w = self._current_shot.width if self._current_shot is not None else 0
        vm_h = self._current_shot.height if self._current_shot is not None else 0
        letterboxed = bool(vm_w and vm_h and (vm_w != self.target_width or vm_h != self.target_height))
        if self._check_evaluated:
            success = bool(self._check_passed)
        else:
            # Without an explicit check hook, mark success when the agent cleanly finished via DONE.
            success = bool(self._done_called)

        out: dict[str, Any] = {
            "success": success,
            "task_id": self._active_task.task_id,
            "instruction": self._active_task.instruction,
            "steps": self._steps,
            "done_called": self._done_called,
            "check_evaluated": self._check_evaluated,
            "check_passed": self._check_passed,
            "rejected_actions": self._rejected_actions,
            "stale_retries": self._stale_retries,
            "wait_steps": self._wait_steps,
            "vm_width": vm_w,
            "vm_height": vm_h,
            "letterboxed": letterboxed,
            "termination_reason": self._termination_reason,
        }
        if self._check_details:
            out["check_details"] = dict(self._check_details)
        return out
