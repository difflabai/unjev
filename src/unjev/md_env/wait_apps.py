"""Zero-shortcut, zero-leakage Playwright 960x576 WAIT environments for data/unjev/md (v2).

Three additive task families teaching native `WAIT` (6th action type, type_id=5) from pure visual
state — with ZERO prompt-keyword shortcuts and ZERO on-screen OCR cheat directives:
  1. `md_gate_reflex_wait` (Pillar 3): vertical descending-orb capture with NO `btn_hold` button;
     50% minimalist geometric band (no color flip / no text label inside tube), explicit completion
     banner ONLY on DONE, neutral telemetry (`ROUND`, `ALTITUDE`, `TICK`), balanced CLICK/Enter/Tab.
  2. `md_conveyor_gate` (Pillar 3): horizontal moving parcel/beacon across light & dark themes
     (both L->R and R->L directions, 50% minimalist geometric marker line with NO color flip and NO
     neon "Sensor Band" text, varied button positions, explicit completion banner ONLY on DONE,
     balanced CLICK/Enter, strictly ZERO Arena/dino vocabulary).
  3. `md_async_workflow` (Pillar 2): 3 realistic async web workflows (Deploy Release, Report Export,
     Settlement Verification) across all 5 `MD_WEB_THEMES` with natural goal-only prompts (zero
     "wait/pause/hold/cooldown" words), realistic loading spinner + progress bar + skeleton lines +
     disabled "Deploying.../Compiling.../Verifying..." button during WAIT, green enabled action on
     READY, and explicit completion badge on DONE.

Invariants enforced across all 3 families:
- 0 occurrences of shortcut words (`wait|hold|pause|idle|standby|noop|do nothing|trigger now|directive|recommended`)
  in ANY instruction OR rendered HTML!
- 100% of episodes share ONE identical goal-only instruction across WAIT, CLICK/KEY/TYPE, and DONE.
- Strictly disjoint from all 5 holdouts and all 5 Arena suites (`_FORBIDDEN_TASK_RE`).
- 100% click-before-type (`requires_focus_click=True`) with exact verbatim instruction spans on TYPE.
"""

from __future__ import annotations

import html as html_lib
import random
from dataclasses import dataclass
from typing import Any, Callable

from unjev.arena.envs.unseen_web import CATALOG as ARENA_NORTHSTAR_CATALOG
from unjev.arena.envs.unseen_web import UNSEEN_EMAILS as ARENA_NORTHSTAR_EMAILS
from unjev.md_env.schema import MD_HEIGHT, MD_WEB_THEMES, MD_WIDTH
from unjev.md_env.web_apps import _input_html, _wrap_html
from unjev.sm_env.schema import SM_KEY_TO_ID, BBox, bbox_center
from unjev.sm_env.web_apps import OOD_STRINGS as SM_OOD_STRINGS

SpanComputer = Callable[[str, str], tuple[int, int]]

WAIT_ACTION_TYPE_TO_ID: dict[str, int] = {
    "click": 0,
    "type": 1,
    "scroll": 2,
    "key": 3,
    "done": 4,
    "wait": 5,
}

MD_WAIT_FAMILIES: tuple[str, ...] = (
    "md_gate_reflex_wait",
    "md_conveyor_gate",
    "md_async_workflow",
)

# Disjoint seed namespaces (sm=100k/1.1M/2.1M, md_v1=3M/4M, wait_v1=5M/6M, wait_v2=5.1M/6.1M)
WAIT_SEED_BASES: dict[str, int] = {
    "train": 5_100_000,
    "val": 6_100_000,
}

# Strictly disjoint entity pools for md_async_workflow (verified at import time)
WAIT_DEPLOY_SERVICES: tuple[str, ...] = (
    "ledger-api-v7",
    "beacon-ingest",
    "metric-bridge",
    "quota-daemon",
    "vault-signer",
    "router-edge-4",
    "trace-packer",
    "cron-marshal",
    "cache-warmer",
    "auth-verifier",
    "media-transcode",
    "batch-indexer",
)

WAIT_RELEASE_TAGS: tuple[str, ...] = (
    "rel-2026-q4",
    "patch-8841",
    "canary-west-2",
    "stable-v14",
    "hotfix-309",
    "rollout-east-5",
    "build-7720",
    "stage-alpha-9",
    "prod-wave-3",
    "release-518",
)

WAIT_EXPORT_REPORTS: tuple[str, ...] = (
    "Q4 Ledger Audit",
    "Weekly Latency Digest",
    "Regional Usage Summary",
    "Service SLA Breakdown",
    "Cluster Capacity Rollup",
    "Access Review Bundle",
    "Quarterly Cost Ledger",
    "Pipeline Throughput Log",
)

WAIT_EXPORT_FORMATS: tuple[str, ...] = (
    "Parquet Snapshot",
    "Signed CSV Pack",
    "JSONL Archive",
    "Summary PDF Bundle",
)

WAIT_SETTLEMENT_REFS: tuple[str, ...] = (
    "INV-48291",
    "STL-70344",
    "TRF-91502",
    "PAY-63018",
    "REM-24975",
    "ACH-55180",
    "CLR-83629",
    "VCH-19406",
)

WAIT_ACCOUNTS: tuple[str, ...] = (
    "Nordic Freight Co",
    "Alder Logistics Ltd",
    "Boreal Components",
    "Crestline Utilities",
    "Harborview Supply",
    "Redwood Instruments",
    "Meridian Packaging",
    "Kestrel Materials",
)

WAIT_CONVEYOR_LABELS: tuple[str, ...] = (
    "PARCEL",
    "CRATE",
    "BEACON",
    "MODULE",
    "PACKET",
    "UNIT",
)


def _assert_wait_pools_disjoint() -> None:
    forbidden = {s.lower() for s in SM_OOD_STRINGS}
    forbidden.update(e.lower() for e in ARENA_NORTHSTAR_EMAILS)
    forbidden.update(p.name.lower() for p in ARENA_NORTHSTAR_CATALOG)
    forbidden.update(p.sku.lower() for p in ARENA_NORTHSTAR_CATALOG)
    all_strs = (
        WAIT_DEPLOY_SERVICES
        + WAIT_RELEASE_TAGS
        + WAIT_EXPORT_REPORTS
        + WAIT_EXPORT_FORMATS
        + WAIT_SETTLEMENT_REFS
        + WAIT_ACCOUNTS
        + WAIT_CONVEYOR_LABELS
    )
    overlap = {s.lower() for s in all_strs} & forbidden
    assert not overlap, f"WAIT entity pools overlap forbidden holdout/Arena strings: {overlap}"


_assert_wait_pools_disjoint()


# ---------------------------------------------------------------------------
# Action & Valid-Action Dict Builders (100% compatible with 5- & 6-class codecs)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WaitAction:
    """Canonical 6-class action supporting click, type, scroll, key, done, and wait."""

    type: str
    x: float = 0.0
    y: float = 0.0
    scroll_dy: float = 0.0
    key: str = "<NONE>"
    text: str = ""
    span_start: int = 0
    span_end: int = 0

    def __post_init__(self) -> None:
        if self.type not in WAIT_ACTION_TYPE_TO_ID:
            raise ValueError(f"Invalid wait_apps action type: {self.type!r}")
        object.__setattr__(self, "x", float(max(0.0, min(1.0, self.x))))
        object.__setattr__(self, "y", float(max(0.0, min(1.0, self.y))))
        object.__setattr__(self, "scroll_dy", float(max(-1.0, min(1.0, self.scroll_dy))))
        k = self.key.lower() if self.key else "<NONE>"
        if k not in SM_KEY_TO_ID:
            k = "<NONE>"
        object.__setattr__(self, "key", k if self.type == "key" else "<NONE>")
        s0 = max(0, min(63, int(self.span_start)))
        s1 = max(0, min(63, int(self.span_end)))
        if self.type != "type":
            s0, s1 = 0, 0
            object.__setattr__(self, "text", "")
        object.__setattr__(self, "span_start", s0)
        object.__setattr__(self, "span_end", s1)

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
            "type_id": WAIT_ACTION_TYPE_TO_ID[self.type],
            "x": round(self.x, 5),
            "y": round(self.y, 5),
            "xy_valid": self.type == "click",
            "scroll_dy": round(self.scroll_dy, 4),
            "key": self.key,
            "key_id": SM_KEY_TO_ID[self.key],
            "text": self.text,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "canonical_str": self.canonical_str(),
        }


def _valid_dict(
    *,
    atype: str,
    mode_id: str,
    bbox: BBox = (0.0, 0.0, 0.0, 0.0),
    point: tuple[float, float] | None = None,
    scroll_dir: int = 0,
    key: str = "<NONE>",
    text: str = "",
    span_start: int = 0,
    span_end: int = 0,
) -> dict[str, Any]:
    return {
        "type": atype,
        "mode_id": mode_id,
        "widget_id": "",
        "widget_label": "",
        "bbox": [round(float(v), 5) for v in bbox],
        "point": [round(float(point[0]), 5), round(float(point[1]), 5)] if point is not None else None,
        "scroll_dir": int(scroll_dir),
        "key": key,
        "text": text,
        "span_start": int(span_start),
        "span_end": int(span_end),
    }


def _sample_click(
    rng: random.Random,
    uid: str,
    dom_boxes: dict[str, BBox],
    mode_id: str | None = None,
    inset: float = 0.14,
) -> tuple[WaitAction, dict[str, Any]]:
    box = dom_boxes[uid]
    x0, y0, x1, y1 = box
    ix = (x1 - x0) * inset
    iy = (y1 - y0) * inset
    px = rng.uniform(x0 + ix, x1 - ix)
    py = rng.uniform(y0 + iy, y1 - iy)
    cx, cy = bbox_center(box)
    return (
        WaitAction(type="click", x=px, y=py),
        _valid_dict(atype="click", mode_id=mode_id or uid, bbox=box, point=(cx, cy)),
    )


def _make_type(
    instruction: str,
    text: str,
    span_computer: SpanComputer,
    mode_id: str = "type_target",
) -> tuple[WaitAction, dict[str, Any]]:
    s0, s1 = span_computer(instruction, text)
    if s0 <= 0 or s1 < s0:
        raise ValueError(f"Non-extractable TYPE text {text!r} in instruction {instruction!r} -> ({s0}, {s1})")
    return (
        WaitAction(type="type", text=text, span_start=s0, span_end=s1),
        _valid_dict(atype="type", mode_id=mode_id, text=text, span_start=s0, span_end=s1),
    )


def _wait_step(subtype: str) -> tuple[WaitAction, list[dict[str, Any]], bool, str]:
    return (
        WaitAction(type="wait"),
        [_valid_dict(atype="wait", mode_id="wait")],
        False,
        subtype,
    )


def _done_step() -> tuple[WaitAction, list[dict[str, Any]], bool, str]:
    return (
        WaitAction(type="done"),
        [_valid_dict(atype="done", mode_id="done")],
        False,
        "done",
    )


class BaseWaitApp:
    """Base deterministic state machine for zero-shortcut WAIT Playwright 960x576 environments."""

    family: str = ""
    pillar: str = "pillar3_game"

    def __init__(self, seed: int, theme: str) -> None:
        self.seed = int(seed)
        self.theme = theme
        self.rng = random.Random(seed * 31337 + 131)
        self.instruction: str = ""
        self.done: bool = False

    def render_html(self) -> str:
        raise NotImplementedError

    def oracle_step(
        self, dom_boxes: dict[str, BBox], span_computer: SpanComputer
    ) -> tuple[WaitAction, list[dict[str, Any]], bool, str]:
        raise NotImplementedError

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        raise NotImplementedError


# ===========================================================================
# Family 1: MdGateReflexWaitGame (Pillar 3 — Vertical Orb Timing, Zero Shortcuts)
# ===========================================================================
_ORB_PALETTES: dict[str, dict[str, str]] = {
    "midnight_indigo": {
        "bg": "radial-gradient(circle at 50% 20%, #1e1b4b 0%, #09090b 100%)",
        "fg": "#f8fafc",
        "border": "#312e81",
        "tube_bg": "#0f172a",
        "tube_border": "#4338ca",
        "track": "#1e293b",
        "card_bg": "rgba(255,255,255,0.07)",
        "muted": "#94a3b8",
        "orb_base": "#38bdf8",
        "orb_hot": "#facc15",
        "zone_fill": "rgba(250,204,21,0.16)",
        "zone_hot": "rgba(250,204,21,0.34)",
        "zone_stroke": "#eab308",
        "btn_bg": "#eab308",
        "btn_fg": "#09090b",
        "ok_bg": "#16a34a",
    },
    "slate_amber": {
        "bg": "linear-gradient(160deg, #111827 0%, #1f2937 100%)",
        "fg": "#f9fafb",
        "border": "#374151",
        "tube_bg": "#0b1120",
        "tube_border": "#4b5563",
        "track": "#1f2937",
        "card_bg": "rgba(255,255,255,0.06)",
        "muted": "#9ca3af",
        "orb_base": "#60a5fa",
        "orb_hot": "#f59e0b",
        "zone_fill": "rgba(245,158,11,0.16)",
        "zone_hot": "rgba(245,158,11,0.34)",
        "zone_stroke": "#f59e0b",
        "btn_bg": "#f59e0b",
        "btn_fg": "#111827",
        "ok_bg": "#16a34a",
    },
    "paper_lab": {
        "bg": "linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%)",
        "fg": "#0f172a",
        "border": "#cbd5e1",
        "tube_bg": "#ffffff",
        "tube_border": "#64748b",
        "track": "#e2e8f0",
        "card_bg": "#ffffff",
        "muted": "#475569",
        "orb_base": "#2563eb",
        "orb_hot": "#d97706",
        "zone_fill": "rgba(245,158,11,0.14)",
        "zone_hot": "rgba(245,158,11,0.32)",
        "zone_stroke": "#d97706",
        "btn_bg": "#d97706",
        "btn_fg": "#ffffff",
        "ok_bg": "#15803d",
    },
    "cobalt_grid": {
        "bg": "radial-gradient(circle at 20% 80%, #172554 0%, #020617 100%)",
        "fg": "#e2e8f0",
        "border": "#1e3a8a",
        "tube_bg": "#0a1628",
        "tube_border": "#2563eb",
        "track": "#1e3a8a",
        "card_bg": "rgba(30,58,138,0.22)",
        "muted": "#93c5fd",
        "orb_base": "#2dd4bf",
        "orb_hot": "#fde047",
        "zone_fill": "rgba(250,204,21,0.14)",
        "zone_hot": "rgba(250,204,21,0.32)",
        "zone_stroke": "#facc15",
        "btn_bg": "#22c55e",
        "btn_fg": "#052e16",
        "ok_bg": "#16a34a",
    },
}

# Pure natural goal-only instructions (ZERO wait/hold/pause/idle/standby/noop/do nothing!)
_ORB_INSTRUCTIONS: tuple[str, ...] = (
    "Lock the descending orb inside the target band and finish all rounds.",
    "Play the orbital timing challenge and capture every target.",
    "Capture each falling orb inside the marked band using Pulse, Enter, or Tab.",
    "Score all incoming orbs inside the target band to complete the session.",
)


class MdGateReflexWaitGame(BaseWaitApp):
    """Vertical descending-orb capture with pure visual timing (zero text/OCR shortcuts)."""

    family = "md_gate_reflex_wait"
    pillar = "pillar3_game"

    def __init__(self, seed: int, theme: str = "midnight_indigo") -> None:
        pal_key = theme if theme in _ORB_PALETTES else list(_ORB_PALETTES.keys())[seed % len(_ORB_PALETTES)]
        super().__init__(seed, pal_key)
        self.pal = _ORB_PALETTES[pal_key]
        self.gate_top = self.rng.choice([235, 255, 275, 295])
        self.gate_h = self.rng.choice([76, 84, 90])
        self.gate_bot = self.gate_top + self.gate_h
        self.speed = self.rng.choice([38, 42, 46, 50])
        self.orb_y = self._spawn_y()
        self.captured = 0
        self.target_captures = self.rng.choice([2, 3])
        self.steps = 0
        self.max_steps = 18
        self.side_left = bool(self.rng.random() < 0.35)
        # 50% minimalist geometric mode: NO color flip when entering band & NO text inside tube!
        self.minimal_geom = bool(self.rng.random() < 0.50)
        self.prefer_mode = self.rng.choice(["click", "click", "enter", "tab"])
        self.instruction = self.rng.choice(_ORB_INSTRUCTIONS)

    def _spawn_y(self) -> int:
        ticks = self.rng.choice([2, 3, 4])
        target_mid = self.gate_top + self.gate_h // 2 + self.rng.randint(-12, 12)
        y0 = max(34, target_mid - ticks * self.speed)
        if self.gate_top <= y0 <= self.gate_bot:
            y0 = max(34, self.gate_top - 2 * self.speed)
        return int(y0)

    def _in_gate(self) -> bool:
        return self.gate_top <= self.orb_y <= self.gate_bot

    def _is_finished(self) -> bool:
        return self.captured >= self.target_captures or self.steps >= self.max_steps

    def render_html(self) -> str:
        p = self.pal
        ep_tag = f"ORB-{(self.seed * 7919) % 99991:05d}"

        # Explicit visual completion overlay ONLY when DONE is valid (never confused with active WAIT!)
        if self._is_finished():
            return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: {p["bg"]}; color: {p["fg"]}; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 16px 32px; gap: 12px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding-bottom: 10px;
  border-bottom: 1.5px solid {p["border"]}; font-weight: 800; font-size: 17px; }}
.done-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; }}
.done-card {{ width: 540px; padding: 34px; text-align: center; background: {p["card_bg"]};
  border: 2px solid {p["ok_bg"]}; border-radius: 16px; display: flex; flex-direction: column; align-items: center; gap: 14px; }}
.done-pill {{ background: {p["ok_bg"]}; color: #ffffff; font-weight: 900; font-size: 18px;
  padding: 8px 26px; border-radius: 999px; letter-spacing: 0.04em; }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>ORBITAL CAPTURE CHAMBER &middot; {ep_tag}</span>
    <span>CAPTURED {self.captured}/{self.target_captures} &nbsp;|&nbsp; COMPLETE</span>
  </div>
  <div class="done-wrap"><div class="done-card">
    <div class="done-pill">ALL ROUNDS COMPLETE</div>
    <div style="font-size: 20px; font-weight: 900;">{self.captured} / {self.target_captures} Targets Captured</div>
    <div style="font-size: 14px; color: {p["muted"]};">Session {ep_tag} finished in {self.steps} ticks.</div>
  </div></div>
</div></body></html>"""

        in_z = self._in_gate()
        # In minimal_geom mode, orb & band keep constant visual styling -> pure spatial geometry!
        orb_col = p["orb_base"] if self.minimal_geom else (p["orb_hot"] if in_z else p["orb_base"])
        gate_fill = p["zone_fill"] if self.minimal_geom else (p["zone_hot"] if in_z else p["zone_fill"])
        band_mid = self.gate_top + self.gate_h // 2
        direction_css = "row-reverse" if self.side_left else "row"

        if self.minimal_geom:
            band_svg = (
                f'<rect x="18" y="{self.gate_top}" width="234" height="{self.gate_h}" rx="8" '
                f'fill="{gate_fill}" stroke="{p["zone_stroke"]}" stroke-width="2.5" stroke-dasharray="10 6"/>'
                f'<line x1="18" y1="{band_mid}" x2="252" y2="{band_mid}" stroke="{p["zone_stroke"]}" stroke-width="2" opacity="0.7"/>'
            )
        else:
            band_svg = (
                f'<rect x="14" y="{self.gate_top}" width="242" height="{self.gate_h}" rx="10" '
                f'fill="{gate_fill}" stroke="{p["zone_stroke"]}" stroke-width="3"/>'
                f'<line x1="18" y1="{band_mid}" x2="252" y2="{band_mid}" stroke="{p["zone_stroke"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
            )

        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: {p["bg"]}; color: {p["fg"]}; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 16px 32px; gap: 12px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding-bottom: 10px;
  border-bottom: 1.5px solid {p["border"]}; font-weight: 800; font-size: 17px; }}
.main {{ flex: 1; display: flex; flex-direction: {direction_css}; align-items: center; justify-content: center; gap: 52px; }}
.tube {{ width: 270px; height: 424px; background: {p["tube_bg"]}; border: 2px solid {p["tube_border"]}; border-radius: 18px;
  overflow: hidden; box-shadow: 0 10px 28px rgba(0,0,0,0.22); }}
.side {{ width: 300px; display: flex; flex-direction: column; gap: 16px; }}
.stat {{ background: {p["card_bg"]}; border: 1.5px solid {p["border"]}; border-radius: 12px; padding: 14px 18px; }}
.stat-lbl {{ font-size: 12px; color: {p["muted"]}; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; }}
.stat-val {{ font-size: 22px; font-weight: 900; margin-top: 4px; color: {p["fg"]}; }}
.hint {{ font-size: 13px; color: {p["muted"]}; font-weight: 700; margin-top: 4px; }}
.btn-pulse {{ height: 60px; border: none; border-radius: 12px; background: {p["btn_bg"]}; color: {p["btn_fg"]};
  font-size: 20px; font-weight: 900; cursor: pointer; letter-spacing: 0.05em; box-shadow: 0 4px 14px rgba(0,0,0,0.20); }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>ORBITAL CAPTURE CHAMBER &middot; {ep_tag}</span>
    <span>CAPTURED {self.captured}/{self.target_captures} &nbsp;|&nbsp; TICK {self.steps}/{self.max_steps}</span>
  </div>
  <div class="main">
    <div class="tube">
      <svg width="270" height="424" viewBox="0 0 270 424">
        <line x1="135" y1="0" x2="135" y2="424" stroke="{p["track"]}" stroke-width="4" stroke-dasharray="8 8"/>
        {band_svg}
        <circle cx="135" cy="{self.orb_y}" r="26" fill="{orb_col}" opacity="0.24"/>
        <circle cx="135" cy="{self.orb_y}" r="16" fill="{orb_col}" stroke="#ffffff" stroke-width="3"/>
      </svg>
    </div>
    <div class="side">
      <div class="stat">
        <div class="stat-lbl">Round Progress</div>
        <div class="stat-val">{self.captured} / {self.target_captures} Orbs</div>
        <div class="hint">Velocity {self.speed} px/tick &middot; Active</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Chamber Telemetry</div>
        <div class="stat-val">y = {self.orb_y}px</div>
        <div class="hint">Band [{self.gate_top}..{self.gate_bot}] &middot; Tick {self.steps}</div>
      </div>
      <button class="btn-pulse" data-uid="btn_pulse">PULSE (Enter / Tab)</button>
    </div>
  </div>
</div></body></html>"""

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self._is_finished():
            return _done_step()
        if self._in_gate():
            k_ent = WaitAction(type="key", key="enter")
            v_ent = _valid_dict(atype="key", mode_id="key_enter", key="enter")
            k_tab = WaitAction(type="key", key="tab")
            v_tab = _valid_dict(atype="key", mode_id="key_tab", key="tab")
            c_act, v_clk = _sample_click(self.rng, "btn_pulse", dom_boxes)
            valids = [v_clk, v_ent, v_tab]
            if self.prefer_mode == "enter":
                return k_ent, valids, False, "capture_enter"
            if self.prefer_mode == "tab":
                return k_tab, valids, False, "capture_tab"
            return c_act, valids, False, "capture_click"
        return _wait_step("wait_orb_approach")

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        self.steps += 1
        fired = (action.type == "key" and action.key in ("enter", "tab")) or (
            action.type == "click" and hit_uid == "btn_pulse"
        )
        if fired and self._in_gate():
            self.captured += 1
            self.orb_y = self._spawn_y()
        else:
            self.orb_y += self.speed
            if self.orb_y > 400:
                self.orb_y = self._spawn_y()


# ===========================================================================
# Family 2: MdConveyorGateGame (Pillar 3 — Horizontal Belt Timing, Zero Shortcuts)
#   ZERO dino / cactus / runner / jump / obstacle words AND ZERO OCR cheat text!
# ===========================================================================
_CONVEYOR_THEMES: dict[str, dict[str, str]] = {
    "factory_day": {
        "bg": "#f8fafc",
        "panel": "#ffffff",
        "border": "#cbd5e1",
        "fg": "#0f172a",
        "muted": "#475569",
        "belt_bg": "#f1f5f9",
        "belt_rail": "#94a3b8",
        "sensor_fill": "rgba(14,165,233,0.14)",
        "sensor_hot": "rgba(22,163,74,0.28)",
        "sensor_stroke": "#0284c7",
        "sensor_stroke_hot": "#16a34a",
        "item_base": "#2563eb",
        "item_hot": "#16a34a",
        "btn_bg": "#0f766e",
        "btn_fg": "#ffffff",
        "ok_bg": "#15803d",
    },
    "blueprint_light": {
        "bg": "#eff6ff",
        "panel": "#ffffff",
        "border": "#bfdbfe",
        "fg": "#1e3a8a",
        "muted": "#3b82f6",
        "belt_bg": "#dbeafe",
        "belt_rail": "#60a5fa",
        "sensor_fill": "rgba(99,102,241,0.14)",
        "sensor_hot": "rgba(234,88,12,0.26)",
        "sensor_stroke": "#4f46e5",
        "sensor_stroke_hot": "#ea580c",
        "item_base": "#4338ca",
        "item_hot": "#ea580c",
        "btn_bg": "#ea580c",
        "btn_fg": "#ffffff",
        "ok_bg": "#15803d",
    },
    "obsidian_line": {
        "bg": "#0f172a",
        "panel": "#1e293b",
        "border": "#334155",
        "fg": "#f1f5f9",
        "muted": "#94a3b8",
        "belt_bg": "#0b1120",
        "belt_rail": "#475569",
        "sensor_fill": "rgba(56,189,248,0.14)",
        "sensor_hot": "rgba(34,197,94,0.32)",
        "sensor_stroke": "#38bdf8",
        "sensor_stroke_hot": "#22c55e",
        "item_base": "#38bdf8",
        "item_hot": "#22c55e",
        "btn_bg": "#22c55e",
        "btn_fg": "#052e16",
        "ok_bg": "#16a34a",
    },
    "copper_deck": {
        "bg": "#18181b",
        "panel": "#27272a",
        "border": "#3f3f46",
        "fg": "#fafafa",
        "muted": "#a1a1aa",
        "belt_bg": "#09090b",
        "belt_rail": "#52525b",
        "sensor_fill": "rgba(251,146,60,0.14)",
        "sensor_hot": "rgba(250,204,21,0.32)",
        "sensor_stroke": "#fb923c",
        "sensor_stroke_hot": "#facc15",
        "item_base": "#f97316",
        "item_hot": "#facc15",
        "btn_bg": "#f59e0b",
        "btn_fg": "#18181b",
        "ok_bg": "#16a34a",
    },
}

# Pure natural goal-only instructions (ZERO wait/hold/pause/idle/standby/noop AND ZERO dino/runner/jump!)
_CONVEYOR_INSTRUCTIONS: tuple[str, ...] = (
    "Trigger the gate each time the parcel reaches the marker.",
    "Play the conveyor timing challenge and score all incoming beacons.",
    "Sort each moving unit across the target marker by clicking the gate button or pressing Enter.",
    "Activate the diverter whenever the moving unit enters the target zone.",
)


class MdConveyorGateGame(BaseWaitApp):
    """Horizontal moving-unit belt diverter teaching pure visual spatial timing across light & dark themes."""

    family = "md_conveyor_gate"
    pillar = "pillar3_game"

    def __init__(self, seed: int, theme: str = "factory_day") -> None:
        t_keys = list(_CONVEYOR_THEMES.keys())
        t_key = theme if theme in _CONVEYOR_THEMES else t_keys[seed % len(t_keys)]
        super().__init__(seed, t_key)
        self.pal = _CONVEYOR_THEMES[t_key]
        self.track_w = 840
        self.track_h = 210
        self.direction = self.rng.choice([-1, 1])
        self.band_w = self.rng.choice([120, 132, 144])
        if self.direction == -1:
            self.band_x0 = self.rng.choice([105, 135, 165])
        else:
            self.band_x0 = self.rng.choice([555, 585, 615])
        self.band_x1 = self.band_x0 + self.band_w
        self.speed = self.rng.choice([66, 76, 86, 94])
        self.shape = self.rng.choice(["crate", "diamond", "capsule"])
        self.unit_label = self.rng.choice(WAIT_CONVEYOR_LABELS)
        self.btn_label = self.rng.choice(["LATCH (Enter)", "TRIGGER SORT", "ACTIVATE GATE"])
        self.btn_align = self.rng.choice(["flex-end", "center", "flex-start"])
        # 50% clean minimalist marker line (no neon "Sensor Band" text, no color flip!)
        self.marker_style = self.rng.choice(["marker_line", "shaded_band"])
        self.item_x = self._spawn_x()
        self.sorted_count = 0
        self.target_sorted = self.rng.choice([2, 3, 4])
        self.steps = 0
        self.max_steps = 20
        # Balanced CLICK vs KEY(enter) mix!
        self.prefer_mode = self.rng.choice(["click", "click", "enter", "enter"])
        self.instruction = self.rng.choice(_CONVEYOR_INSTRUCTIONS)

    def _spawn_x(self) -> int:
        ticks = self.rng.choice([2, 3, 4])
        band_mid = (self.band_x0 + self.band_x1) // 2 + self.rng.randint(-18, 18)
        if self.direction == -1:
            x0 = min(self.track_w - 44, band_mid + ticks * self.speed)
            if self.band_x0 <= x0 <= self.band_x1:
                x0 = min(self.track_w - 44, self.band_x1 + 2 * self.speed)
        else:
            x0 = max(44, band_mid - ticks * self.speed)
            if self.band_x0 <= x0 <= self.band_x1:
                x0 = max(44, self.band_x0 - 2 * self.speed)
        return int(x0)

    def _in_band(self) -> bool:
        return self.band_x0 <= self.item_x <= self.band_x1

    def _is_finished(self) -> bool:
        return self.sorted_count >= self.target_sorted or self.steps >= self.max_steps

    def _render_unit_svg(self, col: str) -> str:
        cx = self.item_x
        cy = 108
        if self.shape == "diamond":
            pts = f"{cx},{cy - 28} {cx + 28},{cy} {cx},{cy + 28} {cx - 28},{cy}"
            return (
                f'<polygon points="{pts}" fill="{col}" stroke="#ffffff" stroke-width="3"/>'
                f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="#ffffff" font-size="10" font-weight="900">{self.unit_label[:3]}</text>'
            )
        if self.shape == "capsule":
            return (
                f'<rect x="{cx - 32}" y="{cy - 20}" width="64" height="40" rx="20" fill="{col}" stroke="#ffffff" stroke-width="3"/>'
                f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="#ffffff" font-size="10" font-weight="900">{self.unit_label[:4]}</text>'
            )
        return (
            f'<rect x="{cx - 26}" y="{cy - 24}" width="52" height="48" rx="8" fill="{col}" stroke="#ffffff" stroke-width="3"/>'
            f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" fill="#ffffff" font-size="10" font-weight="900">{self.unit_label[:4]}</text>'
        )

    def render_html(self) -> str:
        p = self.pal
        ep_tag = f"LINE-{(self.seed * 6151) % 99991:05d}"

        # Explicit completion overlay ONLY when DONE is valid
        if self._is_finished():
            return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: {p["bg"]}; color: {p["fg"]}; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 18px 36px; gap: 16px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding: 10px 16px;
  background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 10px; font-weight: 800; font-size: 16px; }}
.done-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; }}
.done-card {{ width: 540px; padding: 34px; text-align: center; background: {p["panel"]};
  border: 2px solid {p["ok_bg"]}; border-radius: 16px; display: flex; flex-direction: column; align-items: center; gap: 14px; }}
.done-pill {{ background: {p["ok_bg"]}; color: #ffffff; font-weight: 900; font-size: 18px;
  padding: 8px 26px; border-radius: 999px; letter-spacing: 0.04em; }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>CONVEYOR TIMING LINE &middot; {ep_tag}</span>
    <span>SCORED {self.sorted_count}/{self.target_sorted} &nbsp;|&nbsp; COMPLETE</span>
  </div>
  <div class="done-wrap"><div class="done-card">
    <div class="done-pill">CHALLENGE COMPLETE</div>
    <div style="font-size: 20px; font-weight: 900;">{self.sorted_count} / {self.target_sorted} Units Sorted</div>
    <div style="font-size: 14px; color: {p["muted"]};">Line {ep_tag} finished in {self.steps} ticks.</div>
  </div></div>
</div></body></html>"""

        in_b = self._in_band()
        band_mid = (self.band_x0 + self.band_x1) // 2
        if self.marker_style == "marker_line":
            # Clean geometric marker post & brackets — NO neon label, NO color flip!
            col = p["item_base"]
            marker_svg = (
                f'<line x1="{band_mid}" y1="18" x2="{band_mid}" y2="{self.track_h - 22}" '
                f'stroke="{p["sensor_stroke"]}" stroke-width="3.5" stroke-dasharray="10 5"/>'
                f'<line x1="{self.band_x0}" y1="24" x2="{self.band_x0}" y2="140" stroke="{p["sensor_stroke"]}" stroke-width="2" opacity="0.45"/>'
                f'<line x1="{self.band_x1}" y1="24" x2="{self.band_x1}" y2="140" stroke="{p["sensor_stroke"]}" stroke-width="2" opacity="0.45"/>'
                f'<polygon points="{band_mid - 10},18 {band_mid + 10},18 {band_mid},34" fill="{p["sensor_stroke"]}"/>'
            )
        else:
            col = p["item_hot"] if in_b else p["item_base"]
            s_fill = p["sensor_hot"] if in_b else p["sensor_fill"]
            s_stroke = p["sensor_stroke_hot"] if in_b else p["sensor_stroke"]
            marker_svg = (
                f'<rect x="{self.band_x0}" y="16" width="{self.band_w}" height="{self.track_h - 32}" rx="8" '
                f'fill="{s_fill}" stroke="{s_stroke}" stroke-width="3" stroke-dasharray="8 4"/>'
                f'<line x1="{band_mid}" y1="16" x2="{band_mid}" y2="{self.track_h - 16}" stroke="{s_stroke}" stroke-width="1.5" opacity="0.5"/>'
            )

        arrow = "&larr; LEFTWARD" if self.direction == -1 else "RIGHTWARD &rarr;"
        unit_svg = self._render_unit_svg(col)
        rollers = "".join(
            f'<circle cx="{rx}" cy="156" r="8" fill="none" stroke="{p["belt_rail"]}" stroke-width="2.5"/>'
            for rx in range(40, self.track_w - 20, 64)
        )

        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: {p["bg"]}; color: {p["fg"]}; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 18px 36px; gap: 16px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding: 10px 16px;
  background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 10px; font-weight: 800; font-size: 16px; }}
.track-card {{ background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 14px; padding: 16px 20px;
  display: flex; flex-direction: column; gap: 10px; }}
.track-top {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 800; color: {p["muted"]}; }}
.telemetry {{ display: flex; gap: 14px; }}
.stat {{ flex: 1; background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 10px; padding: 12px 16px; }}
.stat-lbl {{ font-size: 11px; color: {p["muted"]}; font-weight: 800; text-transform: uppercase; }}
.stat-val {{ font-size: 20px; font-weight: 900; margin-top: 4px; color: {p["fg"]}; }}
.btn-row {{ display: flex; justify-content: {self.btn_align}; padding-top: 4px; }}
.btn-trig {{ min-width: 240px; height: 58px; padding: 0 28px; border: none; border-radius: 12px;
  background: {p["btn_bg"]}; color: {p["btn_fg"]}; font-size: 18px; font-weight: 900;
  cursor: pointer; letter-spacing: 0.04em; box-shadow: 0 4px 12px rgba(0,0,0,0.18); }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>CONVEYOR TIMING LINE &middot; {ep_tag}</span>
    <span>SCORED {self.sorted_count}/{self.target_sorted} &nbsp;|&nbsp; TICK {self.steps}/{self.max_steps}</span>
  </div>
  <div class="track-card">
    <div class="track-top">
      <span>{arrow} &middot; {self.unit_label} TRACK</span>
      <span>MARKER x={band_mid}px &middot; BELT ACTIVE</span>
    </div>
    <svg width="{self.track_w}" height="{self.track_h}" viewBox="0 0 {self.track_w} {self.track_h}">
      <rect x="0" y="10" width="{self.track_w}" height="{self.track_h - 20}" rx="12" fill="{p["belt_bg"]}" stroke="{p["border"]}" stroke-width="2"/>
      {marker_svg}
      <line x1="20" y1="142" x2="{self.track_w - 20}" y2="142" stroke="{p["belt_rail"]}" stroke-width="5"/>
      <line x1="20" y1="170" x2="{self.track_w - 20}" y2="170" stroke="{p["belt_rail"]}" stroke-width="3"/>
      {rollers}
      {unit_svg}
    </svg>
  </div>
  <div class="telemetry">
    <div class="stat"><div class="stat-lbl">Belt Status</div><div class="stat-val">RUNNING ({self.speed} px/t)</div></div>
    <div class="stat"><div class="stat-lbl">Sorted Units</div><div class="stat-val">{self.sorted_count} / {self.target_sorted}</div></div>
    <div class="stat"><div class="stat-lbl">Unit Position</div><div class="stat-val">x = {self.item_x}px</div></div>
  </div>
  <div class="btn-row">
    <button class="btn-trig" data-uid="btn_trigger">{html_lib.escape(self.btn_label)}</button>
  </div>
</div></body></html>"""

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self._is_finished():
            return _done_step()
        if self._in_band():
            c_act, v_clk = _sample_click(self.rng, "btn_trigger", dom_boxes)
            k_ent = WaitAction(type="key", key="enter")
            v_ent = _valid_dict(atype="key", mode_id="key_enter", key="enter")
            valids = [v_clk, v_ent]
            if self.prefer_mode == "enter":
                return k_ent, valids, False, "conveyor_enter"
            return c_act, valids, False, "conveyor_click"
        return _wait_step("wait_conveyor_approach")

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        self.steps += 1
        fired = (action.type == "key" and action.key == "enter") or (
            action.type == "click" and hit_uid == "btn_trigger"
        )
        if fired and self._in_band():
            self.sorted_count += 1
            self.item_x = self._spawn_x()
        else:
            self.item_x += self.direction * self.speed
            if self.item_x < 30 or self.item_x > self.track_w - 30:
                self.item_x = self._spawn_x()


# ===========================================================================
# Family 3: MdAsyncWorkflowApp (Pillar 2 — Natural Async Web Workflows, Zero Shortcuts)
# ===========================================================================
_ASYNC_EXTRA_CSS = """
.spinner-ring {
  width: 34px; height: 34px; border-radius: 50%;
  border: 4px solid var(--border); border-top-color: var(--accent);
  flex-shrink: 0;
}
.prog-track {
  width: 100%; height: 14px; border-radius: 999px;
  background: var(--surface-alt); border: 1px solid var(--border); overflow: hidden;
}
.prog-fill {
  height: 100%; border-radius: 999px; background: var(--accent);
}
.skel-line {
  height: 14px; border-radius: 6px; background: var(--surface-alt);
  border: 1px solid var(--border);
}
.btn-disabled {
  height: 40px; padding: 0 20px; border: 1.5px solid var(--border); border-radius: var(--radius);
  background: var(--surface-alt); color: var(--muted); font-weight: 800; font-size: 14px;
  display: inline-flex; align-items: center; justify-content: center; opacity: 0.68;
}
.log-box {
  background: var(--surface-alt); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 10px 14px; font-family: 'Liberation Mono', 'DejaVu Sans Mono', monospace;
  font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 5px;
}
.status-busy {
  display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px;
  background: var(--surface-alt); border: 1.5px solid var(--accent); color: var(--accent);
  font-weight: 800; font-size: 13px;
}
"""


class MdAsyncWorkflowApp(BaseWaitApp):
    """Pillar-2 async web workflows with goal-only prompts and realistic busy/loading states."""

    family = "md_async_workflow"
    pillar = "pillar2_web"

    def __init__(self, seed: int, theme: str = "nord_frost") -> None:
        t_key = theme if theme in MD_WEB_THEMES else MD_WEB_THEMES[seed % len(MD_WEB_THEMES)]
        super().__init__(seed, t_key)
        self.archetype = self.rng.choice(["deploy_release", "report_export", "payment_verify"])
        self.wait_total = self.rng.choice([2, 2, 3, 3, 4])
        self.wait_elapsed = 0
        self.stage = "init"  # "init" -> "loading" -> "ready" -> "completed"
        self.include_type = bool(self.rng.random() < 0.55)
        self.focused = False
        self.typed_val = ""
        self.job_code = f"JOB-{(self.seed * 4999) % 99991:05d}"

        # Strictly natural goal-only prompts (ZERO wait/pause/hold/idle/standby/cooldown words!)
        if self.archetype == "deploy_release":
            self.service = self.rng.choice(WAIT_DEPLOY_SERVICES)
            self.tag = self.rng.choice(WAIT_RELEASE_TAGS)
            if self.include_type:
                self.instruction = (
                    f"Enter release tag '{self.tag}' for service '{self.service}', start the deployment, "
                    f"and confirm live status."
                )
            else:
                self.instruction = (
                    f"Deploy service '{self.service}' ({self.tag}) and confirm completion."
                )
        elif self.archetype == "report_export":
            self.include_type = False
            self.report_name = self.rng.choice(WAIT_EXPORT_REPORTS)
            self.fmt = self.rng.choice(WAIT_EXPORT_FORMATS)
            self.other_fmts = [f for f in WAIT_EXPORT_FORMATS if f != self.fmt]
            self.rng.shuffle(self.other_fmts)
            self.options = [self.fmt, self.other_fmts[0], self.other_fmts[1]]
            self.rng.shuffle(self.options)
            self.selected_opt: str | None = None
            self.instruction = (
                f"Select '{self.fmt}' for '{self.report_name}', generate the export, "
                f"and open Download Archive."
            )
        else:  # payment_verify
            self.ref_code = self.rng.choice(WAIT_SETTLEMENT_REFS)
            self.account = self.rng.choice(WAIT_ACCOUNTS)
            if self.include_type:
                self.instruction = (
                    f"Enter settlement reference '{self.ref_code}' for '{self.account}', "
                    f"submit the verification request, and approve settlement."
                )
            else:
                self.instruction = (
                    f"Submit the verification request for '{self.account}' ({self.ref_code}) "
                    f"and finalize settlement."
                )

    def _wrap_async(self, title: str, badge: str, body_html: str) -> str:
        base = _wrap_html(self.theme, title, badge, body_html)
        return base.replace("</style>", f"{_ASYNC_EXTRA_CSS}</style>", 1)

    def _render_loading_panel(self, headline: str, pill_txt: str, btn_txt: str, logs: list[str]) -> str:
        esc = html_lib.escape
        pct = int(round(100.0 * (self.wait_elapsed + 1) / float(self.wait_total + 1)))
        rot = (self.wait_elapsed * 90 + (self.seed % 4) * 35) % 360
        log_html = "".join(f"<div>&gt; {esc(ln)}</div>" for ln in logs[: self.wait_elapsed + 1])
        skel_w = [86, 68, 78][self.wait_elapsed % 3]
        return f"""
        <div class="card col" style="gap: 14px;">
          <div class="row" style="justify-content: space-between;">
            <div class="row">
              <div class="spinner-ring" style="transform: rotate({rot}deg);"></div>
              <div class="col" style="gap: 3px;">
                <div style="font-size: 17px; font-weight: 900;">{esc(headline)}</div>
                <div style="font-size: 13px; color: var(--muted);">Task active &middot; {pct}% complete &middot; Step {self.wait_elapsed + 1} of {self.wait_total}</div>
              </div>
            </div>
            <span class="status-busy">{esc(pill_txt)}</span>
          </div>
          <div class="prog-track"><div class="prog-fill" style="width: {pct}%;"></div></div>
          <div class="col" style="gap: 8px;">
            <div class="skel-line" style="width: 92%;"></div>
            <div class="skel-line" style="width: {skel_w}%;"></div>
            <div class="skel-line" style="width: 54%;"></div>
          </div>
          <div class="log-box">{log_html}</div>
          <div class="row" style="justify-content: flex-end;">
            <div class="btn-disabled">{esc(btn_txt)} ({pct}%)</div>
          </div>
        </div>
        """

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.archetype == "deploy_release":
            title = f"Release Console · {self.job_code}"
            badge = f"Service: {self.service}"
            if self.stage == "init":
                if self.include_type:
                    inp_block = (
                        "<div class='col'><div style='font-weight:800;'>Release Tag</div>"
                        + _input_html("input_tag", self.typed_val, "Click to enter release tag...", self.focused)
                        + "</div>"
                    )
                else:
                    inp_block = (
                        f"<div class='row'><span class='pill'>Target Tag: {esc(self.tag)}</span>"
                        f"<span class='pill'>Cluster: eu-central-2</span></div>"
                    )
                body = f"""
                <div class="card col" style="gap: 16px;">
                  <div style="font-size: 19px; font-weight: 900;">Deploy {esc(self.service)}</div>
                  <div style="color: var(--muted);">Prepare rollout artifacts and run automated health checks before marking live.</div>
                  {inp_block}
                  <div class="row" style="justify-content: flex-end;">
                    <button class="btn" data-uid="btn_start">Start Deployment</button>
                  </div>
                </div>
                """
            elif self.stage == "loading":
                logs = [
                    f"[{self.job_code}] Packaging {self.service}@{self.tag}...",
                    f"[{self.job_code}] Rolling out canary pods (2/4 healthy)...",
                    f"[{self.job_code}] Running readiness probes on edge nodes...",
                    f"[{self.job_code}] Finalizing traffic switchover...",
                ]
                body = self._render_loading_panel(
                    f"Deploying {self.service} ({self.tag})...", "PROCESSING", "Deploying...", logs
                )
            elif self.stage == "ready":
                body = f"""
                <div class="card col" style="gap: 16px;">
                  <div class="row" style="justify-content: space-between;">
                    <div style="font-size: 19px; font-weight: 900;">Rollout Healthy: {esc(self.service)}</div>
                    <span class="pill" style="background: var(--success); color: #fff; border-color: var(--success);">CHECKS PASSED</span>
                  </div>
                  <div class="log-box">
                    <div>&gt; Artifact {esc(self.tag)} verified across 4/4 replicas (0 errors)</div>
                    <div>&gt; Latency p99: 18ms &middot; Ready for final live confirmation</div>
                  </div>
                  <div class="row" style="justify-content: flex-end;">
                    <button class="btn btn-ok" data-uid="btn_confirm">Confirm Live Status</button>
                  </div>
                </div>
                """
            else:
                body = f"""
                <div class="done-box">
                  <div class="done-badge">DEPLOYMENT LIVE</div>
                  <div style="font-size: 17px; font-weight: 800;">{esc(self.service)} ({esc(self.tag)}) confirmed live.</div>
                  <div style="color: var(--muted);">Reference {esc(self.job_code)} &middot; All steps finished.</div>
                </div>
                """
            return self._wrap_async(title, badge, body)

        if self.archetype == "report_export":
            title = f"Analytics Exporter · {self.job_code}"
            badge = self.report_name
            if self.stage == "init":
                opts_html = "".join(
                    f"<div class='list-item {'selected' if self.selected_opt == opt else ''}' data-uid='opt_{idx}'>"
                    f"<span style='font-weight:800;'>{esc(opt)}</span>"
                    f"<span class='pill'>{'SELECTED' if self.selected_opt == opt else 'FORMAT'}</span></div>"
                    for idx, opt in enumerate(self.options)
                )
                body = f"""
                <div class="card col" style="gap: 14px;">
                  <div style="font-size: 19px; font-weight: 900;">Export {esc(self.report_name)}</div>
                  <div style="color: var(--muted);">Choose an archive format, then compile the snapshot.</div>
                  <div class="col">{opts_html}</div>
                  <div class="row" style="justify-content: flex-end;">
                    <button class="btn" data-uid="btn_start">Generate Export</button>
                  </div>
                </div>
                """
            elif self.stage == "loading":
                logs = [
                    f"[{self.job_code}] Querying warehouse partitions for {self.report_name}...",
                    f"[{self.job_code}] Formatting rows into {self.fmt}...",
                    f"[{self.job_code}] Computing SHA-256 manifest checksum...",
                    f"[{self.job_code}] Signing download link...",
                ]
                body = self._render_loading_panel(
                    f"Compiling {self.report_name} ({self.fmt})...", "COMPILING", "Compiling...", logs
                )
            elif self.stage == "ready":
                body = f"""
                <div class="card col" style="gap: 16px;">
                  <div class="row" style="justify-content: space-between;">
                    <div style="font-size: 19px; font-weight: 900;">Export Ready: {esc(self.report_name)}</div>
                    <span class="pill" style="background: var(--success); color: #fff; border-color: var(--success);">READY</span>
                  </div>
                  <div class="list-item selected">
                    <span style="font-weight:800;">{esc(self.fmt)} &middot; 14.2 MB &middot; Verified</span>
                    <span class="pill">{esc(self.job_code)}</span>
                  </div>
                  <div class="row" style="justify-content: flex-end;">
                    <button class="btn btn-ok" data-uid="btn_confirm">Download Archive</button>
                  </div>
                </div>
                """
            else:
                body = f"""
                <div class="done-box">
                  <div class="done-badge">ARCHIVE DOWNLOADED</div>
                  <div style="font-size: 17px; font-weight: 800;">{esc(self.report_name)} ({esc(self.fmt)}) saved.</div>
                  <div style="color: var(--muted);">Job {esc(self.job_code)} complete.</div>
                </div>
                """
            return self._wrap_async(title, badge, body)

        # payment_verify
        title = f"Treasury Verification · {self.job_code}"
        badge = self.account
        if self.stage == "init":
            if self.include_type:
                inp_block = (
                    "<div class='col'><div style='font-weight:800;'>Settlement Reference</div>"
                    + _input_html("input_ref", self.typed_val, "Click to enter reference code...", self.focused)
                    + "</div>"
                )
            else:
                inp_block = (
                    f"<div class='row'><span class='pill'>Ref: {esc(self.ref_code)}</span>"
                    f"<span class='pill'>Account: {esc(self.account)}</span></div>"
                )
            body = f"""
            <div class="card col" style="gap: 16px;">
              <div style="font-size: 19px; font-weight: 900;">Verify Settlement for {esc(self.account)}</div>
              <div style="color: var(--muted);">Run automated clearing-house check before releasing funds.</div>
              {inp_block}
              <div class="row" style="justify-content: flex-end;">
                <button class="btn" data-uid="btn_start">Run Verification</button>
              </div>
            </div>
            """
        elif self.stage == "loading":
            logs = [
                f"[{self.job_code}] Contacting clearing gateway for {self.ref_code}...",
                f"[{self.job_code}] Verifying account routing for {self.account}...",
                f"[{self.job_code}] Clearing-house check running — syncing bank ledger...",
                f"[{self.job_code}] Finalizing compliance signature...",
            ]
            body = self._render_loading_panel(
                f"Verifying {self.ref_code} ({self.account})...", "VERIFYING", "Verifying...", logs
            )
        elif self.stage == "ready":
            body = f"""
            <div class="card col" style="gap: 16px;">
              <div class="row" style="justify-content: space-between;">
                <div style="font-size: 19px; font-weight: 900;">Verification Cleared: {esc(self.ref_code)}</div>
                <span class="pill" style="background: var(--success); color: #fff; border-color: var(--success);">CLEARED</span>
              </div>
              <div class="log-box">
                <div>&gt; Counterparty: {esc(self.account)} &middot; Routing verified</div>
                <div>&gt; Clearing checks passed &middot; Ready to approve settlement</div>
              </div>
              <div class="row" style="justify-content: flex-end;">
                <button class="btn btn-ok" data-uid="btn_confirm">Approve Settlement</button>
              </div>
            </div>
            """
        else:
            body = f"""
            <div class="done-box">
              <div class="done-badge">SETTLEMENT APPROVED</div>
              <div style="font-size: 17px; font-weight: 800;">{esc(self.account)} ({esc(self.ref_code)}) settled.</div>
              <div style="color: var(--muted);">Batch {esc(self.job_code)} closed.</div>
            </div>
            """
        return self._wrap_async(title, badge, body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.stage == "completed":
            return _done_step()
        if self.stage == "loading":
            return _wait_step(f"wait_async_{self.archetype}")
        if self.stage == "ready":
            act, val = _sample_click(self.rng, "btn_confirm", dom_boxes)
            return act, [val], False, f"confirm_{self.archetype}"

        if self.archetype == "report_export":
            if self.selected_opt != self.fmt:
                idx = self.options.index(self.fmt)
                act, val = _sample_click(self.rng, f"opt_{idx}", dom_boxes)
                return act, [val], False, "select_export_format"
            act, val = _sample_click(self.rng, "btn_start", dom_boxes)
            return act, [val], False, "start_export"

        if self.include_type:
            uid = "input_tag" if self.archetype == "deploy_release" else "input_ref"
            target_str = self.tag if self.archetype == "deploy_release" else self.ref_code
            if self.typed_val != target_str:
                if not self.focused:
                    act, val = _sample_click(self.rng, uid, dom_boxes)
                    return act, [val], True, f"focus_{uid}"
                act, val = _make_type(self.instruction, target_str, span_computer, mode_id=f"type_{uid}")
                return act, [val], False, f"type_{uid}"

        act, val = _sample_click(self.rng, "btn_start", dom_boxes)
        return act, [val], False, f"start_{self.archetype}"

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        if self.stage == "loading":
            self.wait_elapsed += 1
            if self.wait_elapsed >= self.wait_total:
                self.stage = "ready"
            return
        if self.stage == "ready":
            if action.type == "click" and hit_uid == "btn_confirm":
                self.stage = "completed"
            return
        if self.stage == "init":
            if self.archetype == "report_export":
                if action.type == "click" and hit_uid.startswith("opt_"):
                    idx = int(hit_uid[4:])
                    if 0 <= idx < len(self.options):
                        self.selected_opt = self.options[idx]
                elif action.type == "click" and hit_uid == "btn_start" and self.selected_opt == self.fmt:
                    self.stage = "loading"
                    self.wait_elapsed = 0
                return
            if self.include_type:
                uid = "input_tag" if self.archetype == "deploy_release" else "input_ref"
                target_str = self.tag if self.archetype == "deploy_release" else self.ref_code
                if action.type == "click" and hit_uid == uid:
                    self.focused = True
                    return
                if action.type == "type" and self.focused:
                    self.typed_val = action.text or target_str
                    self.focused = False
                    return
                if action.type == "click" and hit_uid == "btn_start" and self.typed_val == target_str:
                    self.stage = "loading"
                    self.wait_elapsed = 0
                return
            if action.type == "click" and hit_uid == "btn_start":
                self.stage = "loading"
                self.wait_elapsed = 0


_WAIT_APP_CLASSES: dict[str, type[BaseWaitApp]] = {
    "md_gate_reflex_wait": MdGateReflexWaitGame,
    "md_conveyor_gate": MdConveyorGateGame,
    "md_async_workflow": MdAsyncWorkflowApp,
}


def make_md_wait_app(family: str, *, seed: int, theme: str | None = None) -> BaseWaitApp:
    if family not in _WAIT_APP_CLASSES:
        raise ValueError(f"Unknown WAIT family {family!r}; expected one of {MD_WAIT_FAMILIES}")
    cls = _WAIT_APP_CLASSES[family]
    if theme is None:
        if family == "md_async_workflow":
            theme = MD_WEB_THEMES[seed % len(MD_WEB_THEMES)]
        elif family == "md_conveyor_gate":
            keys = list(_CONVEYOR_THEMES.keys())
            theme = keys[seed % len(keys)]
        else:
            keys = list(_ORB_PALETTES.keys())
            theme = keys[seed % len(keys)]
    return cls(seed=seed, theme=theme)


__all__ = [
    "MD_WAIT_FAMILIES",
    "WAIT_ACTION_TYPE_TO_ID",
    "WAIT_SEED_BASES",
    "BaseWaitApp",
    "MdAsyncWorkflowApp",
    "MdConveyorGateGame",
    "MdGateReflexWaitGame",
    "WaitAction",
    "make_md_wait_app",
]
