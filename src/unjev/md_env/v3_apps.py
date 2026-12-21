"""Zero-shortcut, zero-leakage Playwright 960x576 additive environments for train_v3 / val_v3.

Three strictly disjoint task families targeting the concrete failure modes identified on
`browser_holdout`, `unseen_web`, and `dino_runner` while enforcing zero prompt/HTML shortcuts
and zero holdout/Arena leakage:

  1. `md_proximity_dodge` (Pillar 3 — `pillar3_game`):
     Moving craft (rover / drone / sub / shuttle / glider; ZERO dino/cactus/runner/jump copy)
     at varied horizontal anchor positions facing approaching hazards across light & dark themes.
     NO static marker line, NO shaded capture zone, NO color flip, NO numeric distance readout.
     Triggers ONLY when `d_min <= relative_gap <= d_max` AND ready; MUST emit `WAIT` while far
     AND during active elevation/shield cooldown ticks (kills blind pogo-sticking).
     Split 50% strictly `KEY`-only (NO clickable button on screen; `enter`/`tab`) and
     50% button `CLICK`-only so `CLICK` cannot steal `KEY`.

  2. `md_keyboard_workflows` (Pillar 2 — `pillar2_web`):
     Strictly `KEY`-only keyboard steps (`valid_actions=[KEY(...)]`, ZERO clickable submit,
     dismiss, or next button on screen) across 4 workflows using only codec-supported keys
     (`enter`, `escape`, `tab`, `backspace`):
       - `command_filter`: native `<input>` command palette / filter bar -> `KEY(enter)`
       - `buttonless_popover`: modal / sheet with NO close buttons -> `KEY(escape)`
       - `tab_traversal`: multi-field native `<input>` form -> `KEY(tab)` -> `KEY(enter)`
       - `typo_backspace`: native `<input>` with 1-2 stray trailing chars -> `KEY(backspace)` -> `KEY(enter)`

  3. `md_inline_status_web` (Pillar 2 — `pillar2_web`):
     Strictly disjoint domains, layouts, palettes, and entity pools from `browser_holdout`
     and Arena `unseen_web`, directly addressing OOD browser transfer gaps:
       - ~60-65% inline-banner `DONE` keeping forms/toggles/buttons visible on screen across
         `len(prev_actions) in {1, 2, 3}`
       - Non-DONE centered single-card detail views with active required CTA buttons
         (kills `.done-box` premature-DONE shortcut)
       - Native `<input type="text">` focus rings + retained placeholders + ZERO fake `.caret`
         spans, PLUS distractor-focused inputs (another input pre-focused at step 0, forcing
         `CLICK` onto target input before `TYPE`)
       - Real CSS `overflow-y: auto` native-scroll lists with clickable row buttons and ZERO
         fake `.scroll-track` / `"Rows 1-6/24"` cues.

Invariants enforced across all 3 families:
- 0 matches for `_FORBIDDEN_TASK_RE`, `_EXTRA_DINO_RE`, or `_SHORTCUT_RE` in ANY instruction OR HTML.
- 100% verbatim extractable `TYPE` spans via `compute_instruction_span`.
- Only valid codec keys (`SM_KEY_TO_ID`: `enter`, `tab`, `escape`, `backspace`, `back`).
- Disjoint seed bases: `train = 5_200_000`, `val = 6_200_000`.
"""

from __future__ import annotations

import html as html_lib
import random
import re
from dataclasses import dataclass
from typing import Any, Callable

from unjev.arena.envs.unseen_web import CATALOG as ARENA_NORTHSTAR_CATALOG
from unjev.arena.envs.unseen_web import UNSEEN_EMAILS as ARENA_NORTHSTAR_EMAILS
from unjev.md_data.integrity import _FORBIDDEN_TASK_RE
from unjev.md_env.schema import MD_HEIGHT, MD_WIDTH
from unjev.md_env.wait_apps import (
    BaseWaitApp,
    WaitAction,
    _done_step,
    _make_type,
    _sample_click,
    _valid_dict,
    _wait_step,
)
from unjev.sm_env.schema import SM_KEY_TO_ID, BBox
from unjev.sm_env.web_apps import (
    FORM_FIELDS as SM_FORM_FIELDS,
    OOD_STRINGS as SM_OOD_STRINGS,
    SCROLL_ITEMS as SM_SCROLL_ITEMS,
    SETTINGS_ITEMS as SM_SETTINGS_ITEMS,
    TRAIN_STRINGS as SM_TRAIN_STRINGS,
)

SpanComputer = Callable[[str, str], tuple[int, int]]

# Strict anti-leakage & anti-shortcut regexes shared across v3 envs, generator, and tests
_EXTRA_DINO_RE = re.compile(
    r"(?<![a-z])(dino|cactus|cacti|t-rex|trex|runner|jump)(?![a-z])",
    re.IGNORECASE,
)

_SHORTCUT_RE = re.compile(
    r"(?<![a-z])(wait|waiting|awaiting|hold\s+off|hold|pause|paused|idle|standby|noop|no-op|do\s+nothing|trigger\s+now|please\s+wait|directive|recommended)(?![a-z])",
    re.IGNORECASE,
)

MD_V3_FAMILIES: tuple[str, ...] = (
    "md_proximity_dodge",
    "md_keyboard_workflows",
    "md_inline_status_web",
)

# Disjoint seed namespaces (sm=100k/1.1M/2.1M, md_v1=3M/4M, wait_v1=5M/6M, wait_v2=5.1M/6.1M, v3=5.2M/6.2M)
V3_SEED_BASES: dict[str, int] = {
    "train": 5_200_000,
    "val": 6_200_000,
}

# ===========================================================================
# Fresh Disjoint V3 Entity Pools & CSS Themes (verified at import time!)
# ===========================================================================
V3_TYPING_CODES: tuple[str, ...] = (
    "beryl-402",
    "garnet-718",
    "jasper-159",
    "peridot-64",
    "citrine-205",
    "zircon-319",
    "agate-540",
    "spinel-77",
    "calcite-604",
    "mica-813",
    "pyrite-365",
    "galena-119",
    "gypsum-442",
    "basalt-951",
    "pumice-38",
    "schist-66",
    "gneiss-220",
    "dolomite-509",
    "shale-184",
    "chalk-390",
    "flint-824",
    "larch-512",
    "spruce-741",
    "topaz-458",
    "balsa-883",
    "zinc-214",
    "kilo-906",
    "velvet-347",
)

V3_OPERATOR_EMAILS: tuple[str, ...] = (
    "nora@civicgrid.org",
    "felix@clinicdesk.net",
    "arjun@depotops.io",
    "camille@archivelab.edu",
    "henrik@fleetcore.co",
    "zara@fieldkit.org",
    "mateo@labtrack.net",
    "keiko@sensorhub.io",
    "nadia@transitdesk.co",
    "gideon@portlog.org",
)

V3_FILTER_QUERIES: tuple[str, ...] = (
    "valve-sync",
    "intake-north",
    "cryo-rack",
    "dock-south",
    "meter-grid",
    "pump-east",
    "optic-bench",
    "rotor-check",
    "wing-delta",
    "solar-array",
    "vault-audit",
    "shift-night",
    "laser-align",
    "bay-thermal",
    "sensor-loop",
    "relay-west",
)

V3_FORM_LABELS: tuple[str, ...] = (
    "Badge Number",
    "Station Code",
    "Department",
    "Asset Serial",
    "Operator Contact",
    "Facility Wing",
    "Manifest Ref",
    "Shift Slot",
    "Calibration ID",
    "Dock Assignment",
)

V3_LAB_ASSETS: tuple[str, ...] = (
    "Centrifuge Unit B4",
    "Spectrometer Rig 12",
    "Thermal Cycler 08",
    "Cryo Rack 03",
    "Autoclave Chamber 07",
    "Microscope Bench 19",
    "Pipette Calibrator 05",
    "Incubator Drawer 11",
    "Oscilloscope Deck 02",
    "Voltmeter Kit 14",
    "Airflow Hood 09",
    "Distillation Tank 06",
    "Laser Aligner 16",
    "Vacuum Pump 22",
    "Humidity Probe 04",
    "Barcode Reader 18",
)

V3_FLEET_UNITS: tuple[str, ...] = (
    "Shuttle Van 204",
    "Cargo Forklift 11",
    "Utility Cart 37",
    "Solar Generator 05",
    "Mobile Crane 09",
    "Inspection Trailer 14",
    "Battery Bank 28",
    "Telemetry Mast 03",
    "Coldbox Carrier 16",
    "Tow Tractor 42",
    "Pallet Jack 19",
    "Field Compressor 07",
    "Harbor Skiff 12",
    "Maintenance Lift 21",
)

V3_TOGGLE_CONTROLS: tuple[str, ...] = (
    "Thermal Logging",
    "Door Interlock",
    "Ventilation Boost",
    "Backup Telemetry",
    "Badge Audit Trail",
    "Night Curfew Lock",
    "Overflow Alarm",
    "Remote Calibration",
    "Power Saver Mode",
    "Motion Gate Sensor",
)

V3_TYPO_SUFFIXES: tuple[str, ...] = (
    "x",
    "z",
    "q",
    "k",
    "m",
    "w",
    "xz",
    "qk",
    "jm",
    "pv",
)

V3_WEB_THEMES: tuple[str, ...] = (
    "sage_desk",
    "rose_editorial",
    "petrol_paper",
    "ochre_studio",
    "charcoal_mint",
    "dusk_violet",
)

V3_WEB_THEME_CSS: dict[str, str] = {
    "sage_desk": """
        :root {
            --bg: #eef4f0; --surface: #ffffff; --surface-alt: #e3ede6; --border: #bdd2c4;
            --text: #162a24; --muted: #49665c; --nav: #1b3b36; --nav-fg: #eef4f0;
            --accent: #0f766e; --accent-fg: #ffffff; --accent-soft: #ccfbf1;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --danger: #b91c1c; --focus: #0f766e; --focus-ring: rgba(15,118,110,0.28);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 9px;
        }
    """,
    "rose_editorial": """
        :root {
            --bg: #fbf2f6; --surface: #ffffff; --surface-alt: #f5e4ec; --border: #e2bfd0;
            --text: #2c1320; --muted: #6e455a; --nav: #4c1d3d; --nav-fg: #fdf2f8;
            --accent: #be185d; --accent-fg: #ffffff; --accent-soft: #fce7f3;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --danger: #dc2626; --focus: #be185d; --focus-ring: rgba(190,24,93,0.26);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 8px;
        }
    """,
    "petrol_paper": """
        :root {
            --bg: #edf6f9; --surface: #ffffff; --surface-alt: #e0eff4; --border: #b6d4df;
            --text: #122a36; --muted: #426373; --nav: #163a4a; --nav-fg: #edf6f9;
            --accent: #0e7490; --accent-fg: #ffffff; --accent-soft: #cffafe;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --danger: #be123c; --focus: #0e7490; --focus-ring: rgba(14,116,144,0.28);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 7px;
        }
    """,
    "ochre_studio": """
        :root {
            --bg: #f6f2e8; --surface: #ffffff; --surface-alt: #ede5d4; --border: #d6c7a9;
            --text: #2b2112; --muted: #69573b; --nav: #3d2e17; --nav-fg: #f8f5ee;
            --accent: #b45309; --accent-fg: #ffffff; --accent-soft: #fef3c7;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --danger: #b91c1c; --focus: #b45309; --focus-ring: rgba(180,83,9,0.28);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 10px;
        }
    """,
    "charcoal_mint": """
        :root {
            --bg: #14181c; --surface: #1e242b; --surface-alt: #181d23; --border: #333e4a;
            --text: #eef3f7; --muted: #98a6b5; --nav: #0c0f13; --nav-fg: #eef3f7;
            --accent: #34d399; --accent-fg: #052e1e; --accent-soft: rgba(52,211,153,0.16);
            --success: #22c55e; --success-soft: rgba(34,197,94,0.18); --success-ink: #86efac;
            --danger: #f87171; --focus: #34d399; --focus-ring: rgba(52,211,153,0.34);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 8px;
        }
    """,
    "dusk_violet": """
        :root {
            --bg: #151321; --surface: #211e33; --surface-alt: #1a1729; --border: #3a3456;
            --text: #f2f0fa; --muted: #a69ec4; --nav: #0e0c18; --nav-fg: #f2f0fa;
            --accent: #a78bfa; --accent-fg: #1b1038; --accent-soft: rgba(167,139,250,0.18);
            --success: #22c55e; --success-soft: rgba(34,197,94,0.18); --success-ink: #86efac;
            --danger: #fb7185; --focus: #a78bfa; --focus-ring: rgba(167,139,250,0.36);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 9px;
        }
    """,
}

_V3_WEB_SHARED_CSS = f"""
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: var(--bg); color: var(--text); font-family: var(--font); font-size: 14px;
}}
.v3-shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; }}
.v3-topbar {{
  height: 50px; background: var(--nav); color: var(--nav-fg);
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 24px; font-weight: 800; font-size: 16px; flex-shrink: 0;
}}
.v3-badge {{
  font-size: 12px; font-weight: 700; padding: 4px 12px; border-radius: 999px;
  background: rgba(255,255,255,0.14); color: var(--nav-fg);
}}
.v3-workspace {{ flex: 1; display: flex; overflow: hidden; position: relative; }}
.v3-sidebar {{
  width: 196px; background: var(--surface-alt); border-right: 1.5px solid var(--border);
  padding: 16px 14px; display: flex; flex-direction: column; gap: 8px; flex-shrink: 0;
}}
.v3-nav-item {{
  padding: 8px 12px; border-radius: var(--radius); font-size: 13px; font-weight: 700;
  color: var(--muted);
}}
.v3-nav-item.active {{
  background: var(--accent-soft); color: var(--text); border: 1px solid var(--border);
}}
.v3-main {{
  flex: 1; padding: 18px 24px; display: flex; flex-direction: column; gap: 14px;
  position: relative; overflow: hidden;
}}
.v3-card {{
  background: var(--surface); border: 1.5px solid var(--border);
  border-radius: var(--radius); padding: 18px 22px;
  box-shadow: 0 3px 12px rgba(0,0,0,0.08);
}}
.v3-row {{ display: flex; align-items: center; gap: 12px; }}
.v3-col {{ display: flex; flex-direction: column; gap: 10px; }}
.v3-field {{ display: flex; flex-direction: column; gap: 5px; }}
.v3-field label {{ font-size: 13px; font-weight: 800; color: var(--text); }}
.v3-input {{
  width: 100%; height: 40px; padding: 0 12px; font-size: 14px;
  font-family: 'Liberation Mono', 'DejaVu Sans Mono', monospace;
  background: var(--surface-alt); color: var(--text);
  border: 2px solid var(--border); border-radius: var(--radius); outline: none;
}}
.v3-input::placeholder {{ color: var(--muted); opacity: 0.78; font-family: var(--font); }}
.v3-input:focus {{
  border-color: var(--focus);
  box-shadow: 0 0 0 3px var(--focus-ring);
  background: var(--surface);
}}
.v3-btn {{
  height: 38px; padding: 0 18px; border-radius: var(--radius); border: 1.5px solid var(--border);
  background: var(--surface-alt); color: var(--text); font-weight: 800; font-size: 13px;
  cursor: pointer; font-family: var(--font); display: inline-flex; align-items: center; justify-content: center;
}}
.v3-btn.primary {{
  background: var(--accent); color: var(--accent-fg); border-color: var(--accent);
}}
.v3-btn.ok {{
  background: var(--success); color: #ffffff; border-color: var(--success);
}}
.v3-btn-lg {{
  height: 44px; padding: 0 24px; border-radius: var(--radius); border: none;
  background: var(--accent); color: var(--accent-fg); font-weight: 800; font-size: 15px;
  cursor: pointer; font-family: var(--font);
}}
.v3-pill {{
  display: inline-flex; align-items: center; padding: 4px 11px; border-radius: 999px;
  font-size: 12px; font-weight: 800; background: var(--surface-alt);
  color: var(--muted); border: 1px solid var(--border);
}}
.v3-pill.stage-ok {{
  background: var(--success-soft); color: var(--success-ink); border-color: var(--success);
}}
.v3-inline-banner {{
  padding: 10px 14px; border-radius: var(--radius);
  background: var(--success); color: #ffffff;
  font-weight: 800; font-size: 14px; display: flex; align-items: center; justify-content: space-between;
}}
.v3-inline-banner .sub {{ font-size: 12px; font-weight: 700; opacity: 0.92; }}
.v3-kbd {{
  display: inline-block; padding: 2px 8px; border-radius: 5px;
  background: var(--surface-alt); border: 1.5px solid var(--border);
  font-family: 'Liberation Mono', monospace; font-size: 12px; font-weight: 800; color: var(--text);
}}
.v3-overlay {{
  position: absolute; inset: 0; background: rgba(8,12,20,0.56);
  display: flex; align-items: center; justify-content: center; padding: 20px;
}}
.v3-popover {{
  width: 480px; background: var(--surface); border: 2px solid var(--accent);
  border-radius: 12px; padding: 22px 24px; display: flex; flex-direction: column; gap: 12px;
  box-shadow: 0 14px 36px rgba(0,0,0,0.34);
}}
.v3-scroll-pane {{
  flex: 1; overflow-y: auto; padding: 10px 14px; border: 1.5px solid var(--border);
  border-radius: var(--radius); background: var(--surface-alt);
}}
.v3-scroll-row {{
  height: 60px; margin-bottom: 10px; padding: 0 16px;
  display: flex; align-items: center; justify-content: space-between;
  background: var(--surface); border: 1.5px solid var(--border); border-radius: var(--radius);
}}
.v3-scroll-row.done-row {{
  border-color: var(--success); background: var(--success-soft);
}}
.v3-toggle-row {{
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 11px 14px; background: var(--surface-alt); border: 1.5px solid var(--border);
  border-radius: var(--radius); cursor: pointer;
}}
.v3-toggle-row.on {{ border-color: var(--success); background: var(--surface); }}
.v3-switch {{
  width: 42px; height: 24px; border-radius: 999px; background: var(--border);
  position: relative; flex-shrink: 0;
}}
.v3-switch.on {{ background: var(--success); }}
.v3-switch-knob {{
  width: 18px; height: 18px; border-radius: 50%; background: #ffffff;
  position: absolute; top: 3px; left: 3px;
}}
.v3-switch.on .v3-switch-knob {{ left: 21px; }}
.v3-detail-wrap {{
  flex: 1; display: flex; align-items: center; justify-content: center;
}}
.v3-detail-card {{
  width: 640px; background: var(--surface); border: 1.5px solid var(--border);
  border-radius: 14px; padding: 24px 28px; display: flex; flex-direction: column; gap: 14px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.10);
}}
"""


def _assert_v3_pools_clean() -> None:
    forbidden = {s.lower() for s in SM_OOD_STRINGS}
    forbidden.update(s.lower() for s in SM_TRAIN_STRINGS)
    forbidden.update(s.lower() for s in SM_FORM_FIELDS)
    forbidden.update(s.lower() for s in SM_SETTINGS_ITEMS)
    forbidden.update(s.lower() for s in SM_SCROLL_ITEMS)
    forbidden.update(e.lower() for e in ARENA_NORTHSTAR_EMAILS)
    forbidden.update(p.name.lower() for p in ARENA_NORTHSTAR_CATALOG)
    forbidden.update(p.sku.lower() for p in ARENA_NORTHSTAR_CATALOG)

    all_v3 = (
        V3_TYPING_CODES
        + V3_OPERATOR_EMAILS
        + V3_FILTER_QUERIES
        + V3_FORM_LABELS
        + V3_LAB_ASSETS
        + V3_FLEET_UNITS
        + V3_TOGGLE_CONTROLS
    )
    overlap = {s.lower() for s in all_v3} & forbidden
    assert not overlap, f"V3 entity pools overlap forbidden holdout/Arena strings: {overlap}"
    for s in all_v3:
        assert not _FORBIDDEN_TASK_RE.search(s), f"Forbidden term in V3 pool: {s!r}"
        assert not _EXTRA_DINO_RE.search(s), f"Dino term in V3 pool: {s!r}"
        assert not _SHORTCUT_RE.search(s), f"Shortcut term in V3 pool: {s!r}"


_assert_v3_pools_clean()


def _wrap_v3_web(
    theme: str,
    title: str,
    badge: str,
    body_html: str,
    *,
    sidebar_items: tuple[str, ...] | None = None,
    active_nav: int = 0,
    script_js: str = "",
) -> str:
    esc = html_lib.escape
    tcss = V3_WEB_THEME_CSS[theme]
    side_html = ""
    if sidebar_items:
        nav_divs = "".join(
            f"<div class='v3-nav-item{' active' if i == active_nav else ''}'>{esc(lbl)}</div>"
            for i, lbl in enumerate(sidebar_items)
        )
        side_html = f"<div class='v3-sidebar'>{nav_divs}</div>"
    js_tag = f"<script>(function(){{{script_js}}})();</script>" if script_js else ""
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{tcss}{_V3_WEB_SHARED_CSS}</style></head>"
        f"<body><div class='v3-shell'>"
        f"<div class='v3-topbar'><span>{esc(title)}</span><span class='v3-badge'>{esc(badge)}</span></div>"
        f"<div class='v3-workspace'>{side_html}<div class='v3-main'>{body_html}</div></div>"
        f"</div>{js_tag}</body></html>"
    )


def _key_step(key: str, subtype: str) -> tuple[WaitAction, list[dict[str, Any]], bool, str]:
    k = key.lower().strip()
    if k not in SM_KEY_TO_ID or k == "<none>":
        raise ValueError(f"Unsupported codec key {key!r}")
    return (
        WaitAction(type="key", key=k),
        [_valid_dict(atype="key", mode_id=f"key_{k}", key=k)],
        False,
        subtype,
    )


# ===========================================================================
# Family 1: MdProximityDodgeGame (Pillar 3 — Relative Proximity Timing, Zero Shortcuts)
# ===========================================================================
_DODGE_THEMES: dict[str, dict[str, str]] = {
    "arctic_corridor": {
        "bg": "#e9f2f7",
        "panel": "#ffffff",
        "canvas_bg": "#f4f9fc",
        "border": "#b8d0de",
        "fg": "#102836",
        "muted": "#4b697a",
        "lane": "#648394",
        "craft": "#0369a1",
        "craft_acc": "#38bdf8",
        "hazard": "#c2410c",
        "hazard_acc": "#fb923c",
        "shield": "rgba(14,165,233,0.34)",
        "shield_stroke": "#0284c7",
        "btn_bg": "#0369a1",
        "btn_fg": "#ffffff",
        "ok_bg": "#15803d",
    },
    "dune_outpost": {
        "bg": "#f5efe6",
        "panel": "#ffffff",
        "canvas_bg": "#faf6f0",
        "border": "#d6c5ad",
        "fg": "#2c2217",
        "muted": "#6e5c47",
        "lane": "#967d62",
        "craft": "#374151",
        "craft_acc": "#9ca3af",
        "hazard": "#b91c1c",
        "hazard_acc": "#ef4444",
        "shield": "rgba(217,119,6,0.30)",
        "shield_stroke": "#d97706",
        "btn_bg": "#b45309",
        "btn_fg": "#ffffff",
        "ok_bg": "#15803d",
    },
    "glacier_deck": {
        "bg": "#eef5f1",
        "panel": "#ffffff",
        "canvas_bg": "#f6fbf8",
        "border": "#bcd4c6",
        "fg": "#132a21",
        "muted": "#4a6b5c",
        "lane": "#6d8c7c",
        "craft": "#0f766e",
        "craft_acc": "#2dd4bf",
        "hazard": "#7e22ce",
        "hazard_acc": "#a855f7",
        "shield": "rgba(20,184,166,0.32)",
        "shield_stroke": "#0d9488",
        "btn_bg": "#0f766e",
        "btn_fg": "#ffffff",
        "ok_bg": "#15803d",
    },
    "trench_sonar": {
        "bg": "#0b1622",
        "panel": "#132334",
        "canvas_bg": "#08111b",
        "border": "#264059",
        "fg": "#e6f1fa",
        "muted": "#89a5bf",
        "lane": "#335473",
        "craft": "#38bdf8",
        "craft_acc": "#bae6fd",
        "hazard": "#f97316",
        "hazard_acc": "#fdba74",
        "shield": "rgba(56,189,248,0.32)",
        "shield_stroke": "#7dd3fc",
        "btn_bg": "#0284c7",
        "btn_fg": "#ffffff",
        "ok_bg": "#16a34a",
    },
    "orbital_bay": {
        "bg": "#141321",
        "panel": "#1f1d33",
        "canvas_bg": "#0d0c17",
        "border": "#393559",
        "fg": "#f3f1fc",
        "muted": "#a19bc2",
        "lane": "#4c4673",
        "craft": "#a78bfa",
        "craft_acc": "#ddd6fe",
        "hazard": "#fb7185",
        "hazard_acc": "#fda4af",
        "shield": "rgba(167,139,250,0.34)",
        "shield_stroke": "#c4b5fd",
        "btn_bg": "#7c3aed",
        "btn_fg": "#ffffff",
        "ok_bg": "#16a34a",
    },
    "copper_hangar": {
        "bg": "#181615",
        "panel": "#262321",
        "canvas_bg": "#110f0e",
        "border": "#453e3a",
        "fg": "#f7f3f0",
        "muted": "#b0a39a",
        "lane": "#5e534d",
        "craft": "#f59e0b",
        "craft_acc": "#fde68a",
        "hazard": "#ef4444",
        "hazard_acc": "#fca5a5",
        "shield": "rgba(245,158,11,0.32)",
        "shield_stroke": "#fbbf24",
        "btn_bg": "#d97706",
        "btn_fg": "#181615",
        "ok_bg": "#16a34a",
    },
}

_CRAFT_SPECS: tuple[tuple[str, str], ...] = (
    ("rover", "ROVER"),
    ("drone", "DRONE"),
    ("sub", "SUBMARINE"),
    ("shuttle", "SHUTTLE"),
    ("glider", "GLIDER"),
)

_HAZARD_SPECS: tuple[tuple[str, str], ...] = (
    ("pylon", "pylons"),
    ("buoy", "buoys"),
    ("spire", "spires"),
    ("barrier", "barriers"),
    ("gate", "gates"),
)


@dataclass
class _Hazard:
    x: float
    w: float
    h: float
    cleared: bool = False


class MdProximityDodgeGame(BaseWaitApp):
    """Relative-proximity evasion game with ZERO static markers, active-arc cooldown WAIT, and 50% KEY-only."""

    family = "md_proximity_dodge"
    pillar = "pillar3_game"

    def __init__(self, seed: int, theme: str = "arctic_corridor") -> None:
        t_keys = list(_DODGE_THEMES.keys())
        t_key = theme if theme in _DODGE_THEMES else t_keys[seed % len(t_keys)]
        super().__init__(seed, t_key)
        self.pal = _DODGE_THEMES[t_key]

        self.track_w = 856.0
        self.track_h = 310.0
        self.ground_y = 246.0
        self.craft_w = 48.0
        self.craft_h = 36.0

        self.craft_kind, self.craft_label = self.rng.choice(_CRAFT_SPECS)
        self.hazard_kind, self.hazard_plural = self.rng.choice(_HAZARD_SPECS)
        self.maneuver = self.rng.choice(["elevate", "shield"])

        # Right-to-left (~65%) AND left-to-right (~35%) with varied craft anchor positions
        self.direction = -1 if self.rng.random() < 0.65 else 1
        if self.direction == -1:
            self.craft_x = float(self.rng.choice([96, 138, 182, 228]))
        else:
            self.craft_x = float(self.rng.choice([584, 628, 672, 716]))

        # Exact 50% KEY-only (ZERO button on screen!) / 50% CLICK-only
        self.input_mode = "key_only" if (seed % 2 == 0) else "click_only"
        self.trigger_key = "enter" if ((seed // 2) % 2 == 0) else "tab"
        self.btn_label = self.rng.choice(["BOOST", "EVADE", "SHIELD", "LIFT", "DODGE"])
        self.btn_align = self.rng.choice(["flex-start", "center", "flex-end"])

        # Step-synced motion parameters guaranteeing every hazard enters [d_min, d_max]
        # and passes cleanly during the 3-tick elevated/shielded arc!
        self.speed = float(self.rng.choice([58, 62, 66, 70]))
        self.d_min = 16.0
        self.d_max = 104.0  # width = 88 > max speed (70) -> cannot skip trigger window
        self.active_total = 3  # 3 ticks active arc/shield -> forces cooldown WAIT!
        self.active_ticks = 0  # 0 = ready; 3..1 = elevated / shielded cooldown

        self.target_clears = self.rng.choice([2, 3])
        self.cleared = 0
        self.steps = 0
        self.max_steps = 24

        # Spawn hazard stream spaced >= 385px apart so craft always finishes active arc cleanly
        self.hazards: list[_Hazard] = []
        gap0 = float(self.rng.randint(155, 245))
        self._spawn_at_gap(gap0)
        spacing = float(self.rng.randint(385, 445))
        self._spawn_at_gap(gap0 + spacing)
        if self.target_clears >= 3:
            spacing2 = float(self.rng.randint(385, 445))
            self._spawn_at_gap(gap0 + spacing + spacing2)

        # Pure natural goal-only instruction (ZERO wait/hold/pause/dino/cactus/runner/jump!)
        verb = "elevate" if self.maneuver == "elevate" else "shield"
        if self.input_mode == "key_only":
            k_disp = "Enter" if self.trigger_key == "enter" else "Tab"
            self.instruction = self.rng.choice(
                [
                    f"Press {k_disp} to {verb} the {self.craft_kind} clear of approaching {self.hazard_plural}.",
                    f"Use the {k_disp} key to steer the {self.craft_kind} past each incoming {self.hazard_kind} across the sector.",
                    f"Clear all incoming {self.hazard_plural} with {k_disp} to finish the {self.craft_kind} transit.",
                ]
            )
        else:
            self.instruction = self.rng.choice(
                [
                    f"Click {self.btn_label} to {verb} the {self.craft_kind} clear of approaching {self.hazard_plural}.",
                    f"Use the {self.btn_label} button to steer the {self.craft_kind} past each incoming {self.hazard_kind}.",
                    f"Clear all incoming {self.hazard_plural} with {self.btn_label} to complete the {self.craft_kind} patrol.",
                ]
            )

    def _spawn_at_gap(self, gap: float) -> None:
        w = float(self.rng.choice([24, 28, 32]))
        h = float(self.rng.choice([40, 46, 52]))
        if self.direction == -1:
            hx = self.craft_x + self.craft_w + gap
        else:
            hx = self.craft_x - gap - w
        self.hazards.append(_Hazard(x=hx, w=w, h=h))

    def _relative_gap(self, hz: _Hazard) -> float:
        if self.direction == -1:
            return hz.x - (self.craft_x + self.craft_w)
        return self.craft_x - (hz.x + hz.w)

    def _in_trigger_window(self) -> bool:
        if self.active_ticks > 0:
            return False
        for hz in self.hazards:
            if hz.cleared:
                continue
            g = self._relative_gap(hz)
            if self.d_min <= g <= self.d_max:
                return True
        return False

    def _is_finished(self) -> bool:
        return (self.cleared >= self.target_clears and self.active_ticks == 0) or self.steps >= self.max_steps

    def has_collision(self) -> bool:
        """True iff an uncleared hazard overlaps the craft while craft is not elevated/shielded."""
        if self.active_ticks > 0:
            return False
        cx0 = self.craft_x + 4.0
        cx1 = self.craft_x + self.craft_w - 4.0
        for hz in self.hazards:
            hx0 = hz.x + 2.0
            hx1 = hz.x + hz.w - 2.0
            if cx1 > hx0 and cx0 < hx1:
                return True
        return False

    def _craft_altitude(self) -> float:
        if self.active_ticks <= 0:
            return 0.0
        if self.maneuver == "elevate":
            # Smooth 3-tick parabolic lift (3 -> 64px, 2 -> 86px, 1 -> 58px)
            return {3: 64.0, 2: 86.0, 1: 58.0}.get(self.active_ticks, 0.0)
        # Shield / bypass-lane shift
        return {3: 24.0, 2: 30.0, 1: 20.0}.get(self.active_ticks, 0.0)

    def _render_craft_svg(self, top_y: float) -> str:
        p = self.pal
        x = self.craft_x
        w = self.craft_w
        h = self.craft_h
        c = p["craft"]
        a = p["craft_acc"]
        flip = self.direction == 1  # craft faces incoming hazards

        parts: list[str] = []
        # Ground shadow when elevated
        alt = self._craft_altitude()
        if alt > 2.0:
            sw = max(14.0, w * (1.0 - alt / 160.0))
            parts.append(
                f'<ellipse cx="{x + w / 2:.1f}" cy="{self.ground_y + 4:.1f}" rx="{sw / 2:.1f}" ry="4" '
                f'fill="{p["lane"]}" opacity="0.38"/>'
            )

        # Craft silhouette (never a dinosaur!)
        gx = f"translate({x:.1f},{top_y:.1f})"
        if self.craft_kind == "rover":
            parts.append(
                f'<g transform="{gx}">'
                f'<rect x="4" y="8" width="{w - 8:.1f}" height="18" rx="6" fill="{c}"/>'
                f'<rect x="{10 if flip else 22}" y="2" width="16" height="10" rx="3" fill="{a}"/>'
                f'<circle cx="13" cy="30" r="6" fill="{p["fg"]}"/>'
                f'<circle cx="{w - 13:.1f}" cy="30" r="6" fill="{p["fg"]}"/>'
                f"</g>"
            )
        elif self.craft_kind == "drone":
            parts.append(
                f'<g transform="{gx}">'
                f'<rect x="6" y="12" width="{w - 12:.1f}" height="14" rx="7" fill="{c}"/>'
                f'<line x1="2" y1="6" x2="20" y2="6" stroke="{a}" stroke-width="3.5" stroke-linecap="round"/>'
                f'<line x1="{w - 20:.1f}" y1="6" x2="{w - 2:.1f}" y2="6" stroke="{a}" stroke-width="3.5" stroke-linecap="round"/>'
                f'<circle cx="{w / 2:.1f}" cy="19" r="4.5" fill="{a}"/>'
                f"</g>"
            )
        elif self.craft_kind == "sub":
            parts.append(
                f'<g transform="{gx}">'
                f'<rect x="2" y="10" width="{w - 4:.1f}" height="20" rx="10" fill="{c}"/>'
                f'<rect x="{w / 2 - 7:.1f}" y="2" width="14" height="10" rx="3" fill="{c}"/>'
                f'<circle cx="{15 if flip else w - 15:.1f}" cy="20" r="4.5" fill="{a}"/>'
                f'<circle cx="{w / 2:.1f}" cy="20" r="3.5" fill="{a}"/>'
                f"</g>"
            )
        elif self.craft_kind == "shuttle":
            nose_x = 0.0 if flip else w
            back_x = w if flip else 0.0
            parts.append(
                f'<g transform="{gx}">'
                f'<polygon points="{nose_x:.1f},{h / 2:.1f} {back_x:.1f},4 {back_x:.1f},{h - 4:.1f}" fill="{c}"/>'
                f'<circle cx="{w * (0.35 if flip else 0.65):.1f}" cy="{h / 2:.1f}" r="5" fill="{a}"/>'
                f"</g>"
            )
        else:  # glider
            parts.append(
                f'<g transform="{gx}">'
                f'<polygon points="{w / 2:.1f},2 {w - 2:.1f},{h - 8:.1f} {w / 2:.1f},{h - 14:.1f} 2,{h - 8:.1f}" fill="{c}"/>'
                f'<rect x="{w / 2 - 5:.1f}" y="12" width="10" height="8" rx="3" fill="{a}"/>'
                f"</g>"
            )

        # Active maneuver visuals (thruster plume for elevate; translucent bubble for shield)
        if self.active_ticks > 0:
            if self.maneuver == "elevate":
                cx = x + w / 2.0
                parts.append(
                    f'<polygon points="{cx - 9:.1f},{top_y + h:.1f} {cx + 9:.1f},{top_y + h:.1f} '
                    f'{cx:.1f},{top_y + h + 18:.1f}" fill="{p["shield_stroke"]}" opacity="0.85"/>'
                )
            else:
                parts.append(
                    f'<ellipse cx="{x + w / 2:.1f}" cy="{top_y + h / 2:.1f}" rx="{w * 0.72:.1f}" ry="{h * 0.78:.1f}" '
                    f'fill="{p["shield"]}" stroke="{p["shield_stroke"]}" stroke-width="3" stroke-dasharray="7 4"/>'
                )
        return "".join(parts)

    def _render_hazard_svg(self, hz: _Hazard) -> str:
        if hz.x + hz.w < -20 or hz.x > self.track_w + 20:
            return ""
        p = self.pal
        oy = self.ground_y - hz.h
        # Constant hazard styling regardless of distance -> ZERO color-flip shortcut!
        c = p["hazard"]
        a = p["hazard_acc"]
        if self.hazard_kind == "pylon":
            pts = f"{hz.x + hz.w / 2:.1f},{oy:.1f} {hz.x + hz.w:.1f},{self.ground_y:.1f} {hz.x:.1f},{self.ground_y:.1f}"
            return (
                f'<polygon points="{pts}" fill="{c}"/>'
                f'<rect x="{hz.x + hz.w * 0.25:.1f}" y="{oy + hz.h * 0.45:.1f}" width="{hz.w * 0.5:.1f}" height="6" rx="2" fill="{a}"/>'
            )
        if self.hazard_kind == "buoy":
            return (
                f'<rect x="{hz.x + 2:.1f}" y="{oy + 10:.1f}" width="{hz.w - 4:.1f}" height="{hz.h - 10:.1f}" rx="8" fill="{c}"/>'
                f'<circle cx="{hz.x + hz.w / 2:.1f}" cy="{oy + 10:.1f}" r="7" fill="{a}"/>'
            )
        if self.hazard_kind == "spire":
            pts = (
                f"{hz.x + hz.w / 2:.1f},{oy:.1f} {hz.x + hz.w - 2:.1f},{oy + hz.h * 0.65:.1f} "
                f"{hz.x + hz.w:.1f},{self.ground_y:.1f} {hz.x:.1f},{self.ground_y:.1f} "
                f"{hz.x + 2:.1f},{oy + hz.h * 0.65:.1f}"
            )
            return f'<polygon points="{pts}" fill="{c}" stroke="{a}" stroke-width="2"/>'
        if self.hazard_kind == "barrier":
            return (
                f'<rect x="{hz.x:.1f}" y="{oy:.1f}" width="{hz.w:.1f}" height="{hz.h:.1f}" rx="4" fill="{c}"/>'
                f'<rect x="{hz.x + 3:.1f}" y="{oy + 8:.1f}" width="{hz.w - 6:.1f}" height="7" fill="{a}"/>'
                f'<rect x="{hz.x + 3:.1f}" y="{oy + 22:.1f}" width="{hz.w - 6:.1f}" height="7" fill="{a}"/>'
            )
        # gate
        return (
            f'<rect x="{hz.x:.1f}" y="{oy:.1f}" width="7" height="{hz.h:.1f}" rx="2" fill="{c}"/>'
            f'<rect x="{hz.x + hz.w - 7:.1f}" y="{oy:.1f}" width="7" height="{hz.h:.1f}" rx="2" fill="{c}"/>'
            f'<rect x="{hz.x:.1f}" y="{oy:.1f}" width="{hz.w:.1f}" height="10" rx="3" fill="{a}"/>'
        )

    def render_html(self) -> str:
        p = self.pal
        ep_tag = f"SEC-{(self.seed * 8191) % 99991:05d}"

        if self._is_finished():
            return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: {p["bg"]}; color: {p["fg"]}; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 18px 36px; gap: 14px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding: 10px 18px;
  background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 10px; font-weight: 800; font-size: 16px; }}
.done-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; }}
.done-card {{ width: 560px; padding: 36px; text-align: center; background: {p["panel"]};
  border: 2px solid {p["ok_bg"]}; border-radius: 16px; display: flex; flex-direction: column; align-items: center; gap: 14px; }}
.done-pill {{ background: {p["ok_bg"]}; color: #ffffff; font-weight: 900; font-size: 18px;
  padding: 8px 26px; border-radius: 999px; letter-spacing: 0.04em; }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>{self.craft_label} TRANSIT CORRIDOR &middot; {ep_tag}</span>
    <span>CLEARED {self.cleared}/{self.target_clears} &nbsp;|&nbsp; COMPLETE</span>
  </div>
  <div class="done-wrap"><div class="done-card">
    <div class="done-pill">COURSE COMPLETE</div>
    <div style="font-size: 20px; font-weight: 900;">{self.cleared} / {self.target_clears} Hazards Cleared</div>
    <div style="font-size: 14px; color: {p["muted"]};">Sector {ep_tag} finished in {self.steps} ticks.</div>
  </div></div>
</div></body></html>"""

        alt = self._craft_altitude()
        craft_top = self.ground_y - self.craft_h - alt
        craft_svg = self._render_craft_svg(craft_top)
        hazards_svg = "".join(self._render_hazard_svg(hz) for hz in self.hazards)

        # Parallax background markers (purely decorative, NO fixed capture marker!)
        shift = self.steps * 22 * self.direction
        dashes = "".join(
            f'<rect x="{((i * 64 + shift) % int(self.track_w)):.1f}" y="{self.ground_y + 12:.1f}" '
            f'width="{16 + (i % 3) * 8}" height="3" fill="{p["lane"]}" opacity="0.55"/>'
            for i in range(14)
        )
        grid_dots = "".join(
            f'<circle cx="{((i * 110 + (shift // 2)) % int(self.track_w)):.1f}" cy="{56 + (i % 3) * 34}" '
            f'r="3" fill="{p["lane"]}" opacity="0.25"/>'
            for i in range(8)
        )

        # Strictly ZERO button in key_only mode so CLICK cannot steal KEY!
        if self.input_mode == "key_only":
            k_disp = "Enter" if self.trigger_key == "enter" else "Tab"
            footer_html = (
                f'<div class="ctrl-bar">'
                f'<span class="ctrl-note">Keyboard Transit Mode &middot; {self.craft_label}</span>'
                f'<span class="key-chip">Control Key: {k_disp}</span>'
                f"</div>"
            )
        else:
            footer_html = (
                f'<div class="btn-row" style="justify-content: {self.btn_align};">'
                f'<button class="evade-btn" data-uid="btn_evade">{html_lib.escape(self.btn_label)}</button>'
                f"</div>"
            )

        state_txt = "ENGAGED" if self.active_ticks > 0 else "NOMINAL"
        dir_arrow = "&larr; INCOMING" if self.direction == -1 else "INCOMING &rarr;"

        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: {p["bg"]}; color: {p["fg"]}; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 18px 36px; gap: 14px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding: 10px 18px;
  background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 10px; font-weight: 800; font-size: 16px; }}
.canvas-card {{ background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 14px; padding: 12px 14px;
  display: flex; flex-direction: column; gap: 8px; }}
.canvas-meta {{ display: flex; justify-content: space-between; font-size: 12px; font-weight: 800; color: {p["muted"]}; padding: 0 4px; }}
.ctrl-bar {{ display: flex; align-items: center; justify-content: space-between; padding: 14px 20px;
  background: {p["panel"]}; border: 1.5px solid {p["border"]}; border-radius: 12px; }}
.ctrl-note {{ font-size: 14px; font-weight: 700; color: {p["muted"]}; }}
.key-chip {{ padding: 8px 18px; border-radius: 8px; background: {p["bg"]}; border: 2px solid {p["border"]};
  font-family: 'Liberation Mono', monospace; font-size: 15px; font-weight: 900; color: {p["fg"]}; }}
.btn-row {{ display: flex; align-items: center; padding-top: 2px; }}
.evade-btn {{ min-width: 220px; height: 56px; padding: 0 28px; border: none; border-radius: 12px;
  background: {p["btn_bg"]}; color: {p["btn_fg"]}; font-size: 19px; font-weight: 900;
  cursor: pointer; letter-spacing: 0.05em; box-shadow: 0 4px 12px rgba(0,0,0,0.18); }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>{self.craft_label} CORRIDOR &middot; {ep_tag}</span>
    <span>CLEARED {self.cleared}/{self.target_clears} &nbsp;|&nbsp; TICK {self.steps:02d}/{self.max_steps:02d}</span>
  </div>
  <div class="canvas-card">
    <div class="canvas-meta">
      <span>{dir_arrow} &middot; {self.craft_label}</span>
      <span>SYSTEM {state_txt}</span>
    </div>
    <svg style="width:100%;display:block;" width="{int(self.track_w)}" height="{int(self.track_h)}" viewBox="0 0 {int(self.track_w)} {int(self.track_h)}">
      <rect x="0" y="0" width="{int(self.track_w)}" height="{int(self.track_h)}" rx="10" fill="{p["canvas_bg"]}" stroke="{p["border"]}" stroke-width="1.5"/>
      {grid_dots}
      <line x1="0" y1="{self.ground_y}" x2="{int(self.track_w)}" y2="{self.ground_y}" stroke="{p["lane"]}" stroke-width="3.5"/>
      {dashes}
      {hazards_svg}
      {craft_svg}
    </svg>
  </div>
  {footer_html}
</div></body></html>"""

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self._is_finished():
            return _done_step()
        if self._in_trigger_window():
            if self.input_mode == "key_only":
                return _key_step(self.trigger_key, f"dodge_key_{self.trigger_key}")
            act, val = _sample_click(self.rng, "btn_evade", dom_boxes)
            return act, [val], False, "dodge_click"
        if self.active_ticks > 0:
            return _wait_step(f"wait_cooldown_{self.maneuver}")
        return _wait_step("wait_proximity_far")

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        self.steps += 1

        fired = False
        if self.input_mode == "key_only":
            fired = action.type == "key" and action.key == self.trigger_key
        else:
            fired = action.type == "click" and hit_uid == "btn_evade"

        if self.active_ticks > 0:
            self.active_ticks -= 1
        elif fired:
            self.active_ticks = self.active_total

        for hz in self.hazards:
            hz.x += self.direction * self.speed
            if not hz.cleared:
                passed = (hz.x + hz.w) < self.craft_x if self.direction == -1 else hz.x > (self.craft_x + self.craft_w)
                if passed:
                    hz.cleared = True
                    self.cleared += 1


# ===========================================================================
# Family 2: MdKeyboardWorkflowApp (Pillar 2 — Strictly KEY-Only Workflows)
# ===========================================================================
class MdKeyboardWorkflowApp(BaseWaitApp):
    """Pillar-2 pure keyboard workflows (`enter`, `escape`, `tab`, `backspace`) with NO clickable submit/dismiss buttons."""

    family = "md_keyboard_workflows"
    pillar = "pillar2_web"

    def __init__(self, seed: int, theme: str = "sage_desk") -> None:
        t_key = theme if theme in V3_WEB_THEMES else V3_WEB_THEMES[seed % len(V3_WEB_THEMES)]
        super().__init__(seed, t_key)

        self.sub_kind = self.rng.choices(
            ["command_filter", "buttonless_popover", "tab_traversal", "typo_backspace"],
            weights=[0.30, 0.25, 0.25, 0.20],
            k=1,
        )[0]
        self.ep_code = f"KBD-{(self.seed * 7331) % 99991:05d}"
        self.completed = False
        self.inline_done = bool(self.rng.random() < 0.65)
        self.show_sidebar = bool(self.rng.random() < 0.50)

        if self.sub_kind == "command_filter":
            self.query = self.rng.choice(V3_FILTER_QUERIES)
            self.pre_focused = bool(self.rng.random() < 0.40)
            self.focused = self.pre_focused
            self.typed_val = ""
            self.palette_title = self.rng.choice(
                ["Telemetry Filter", "Command Palette", "Asset Lookup", "Dispatch Filter"]
            )
            self.field_label = self.rng.choice(["Filter Query", "Command Input", "Lookup Bar"])
            self.placeholder = self.rng.choice(
                ["Enter filter keyword...", "Type command token...", "Locate station or asset..."]
            )
            self.sample_items = self.rng.sample(list(V3_LAB_ASSETS), 4)
            if self.pre_focused:
                self.instruction = (
                    f"Enter '{self.query}' into the active {self.field_label} and press Enter."
                )
            else:
                self.instruction = (
                    f"Focus {self.field_label}, enter '{self.query}', and press Enter."
                )

        elif self.sub_kind == "buttonless_popover":
            # 3 variants: direct_dismiss (2 steps), dismiss_then_click (3 steps), open_then_dismiss (3 steps)
            self.pop_variant = self.rng.choices(
                ["direct_dismiss", "dismiss_then_click", "open_then_dismiss"],
                weights=[0.50, 0.25, 0.25],
                k=1,
            )[0]
            self.asset = self.rng.choice(V3_LAB_ASSETS)
            self.overlay_open = self.pop_variant != "open_then_dismiss"
            self.overlay_dismissed = False
            self.pop_title = self.rng.choice(
                ["Calibration Notice", "Shift Bulletin", "Quick Reference Sheet", "Inspection Preview"]
            )
            self.cta_label = self.rng.choice(["Acknowledge Log", "Confirm Bench", "Open Checklist"])
            if self.pop_variant == "direct_dismiss":
                self.instruction = f"Dismiss the {self.pop_title} popover for '{self.asset}' with Escape."
            elif self.pop_variant == "dismiss_then_click":
                self.instruction = (
                    f"Press Escape to dismiss {self.pop_title}, then click '{self.cta_label}'."
                )
            else:
                self.instruction = (
                    f"Open the preview sheet for '{self.asset}' and dismiss it with Escape."
                )

        elif self.sub_kind == "tab_traversal":
            # 2-field (65%) or 3-field with prefilled middle field (35%) — ZERO submit button!
            self.three_field = bool(self.rng.random() < 0.35)
            n_fields = 3 if self.three_field else 2
            self.field_labels = self.rng.sample(list(V3_FORM_LABELS), n_fields)
            vals = self.rng.sample(list(V3_TYPING_CODES), 2)
            self.val_first = vals[0]
            self.val_last = vals[1]
            self.pre_focused = bool(self.rng.random() < 0.40)
            self.focus_idx = 0 if self.pre_focused else -1
            if self.three_field:
                self.field_values = ["", f"AUTO-{self.seed % 899 + 100}", ""]
                self.instruction = (
                    f"Enter '{self.val_first}' in {self.field_labels[0]}, use Tab to reach "
                    f"{self.field_labels[2]}, enter '{self.val_last}', and press Enter."
                )
            else:
                self.field_values = ["", ""]
                self.instruction = (
                    f"Enter '{self.val_first}' in {self.field_labels[0]}, press Tab to move to "
                    f"{self.field_labels[1]}, enter '{self.val_last}', and press Enter."
                )

        else:  # typo_backspace
            self.target_code = self.rng.choice(V3_TYPING_CODES)
            self.typo_suffix = self.rng.choice(V3_TYPO_SUFFIXES)
            self.current_text = self.target_code + self.typo_suffix
            self.field_label = self.rng.choice(V3_FORM_LABELS[:6])
            self.pre_focused = bool(self.rng.random() < 0.50)
            self.focused = self.pre_focused
            self.instruction = (
                f"Fix the trailing typo in {self.field_label} to '{self.target_code}' "
                f"with Backspace and press Enter."
            )

    def render_html(self) -> str:
        esc = html_lib.escape
        sidebar = ("Overview", "Workspaces", "Schedules", "Logs") if self.show_sidebar else None
        script_js = ""

        if self.sub_kind == "command_filter":
            if self.focused and not self.completed:
                script_js = "const el = document.getElementById('kbd_filter'); if (el) el.focus();"
            banner = ""
            if self.completed:
                banner = (
                    f"<div class='v3-inline-banner'>"
                    f"<span>FILTER APPLIED: {esc(self.query.upper())}</span>"
                    f"<span class='sub'>3 matching records loaded</span></div>"
                )
            rows = "".join(
                f"<div class='v3-row' style='justify-content:space-between;padding:8px 12px;"
                f"background:var(--surface-alt);border:1px solid var(--border);border-radius:var(--radius);'>"
                f"<span style='font-weight:700;'>{esc(it)}</span>"
                f"<span class='v3-pill'>{'MATCH' if self.completed else 'INDEXED'}</span></div>"
                for it in self.sample_items[: (3 if self.completed else 4)]
            )
            # STRICTLY ZERO submit/search button!
            body = f"""
            <div class="v3-card v3-col" style="gap: 14px;">
              <div class="v3-row" style="justify-content:space-between;">
                <h2 style="font-size:19px;font-weight:900;">{esc(self.palette_title)}</h2>
                <span class="v3-kbd">Enter &crarr;</span>
              </div>
              <div class="v3-field">
                <label for="kbd_filter">{esc(self.field_label)}</label>
                <input id="kbd_filter" data-uid="kbd_filter" class="v3-input" type="text"
                       value="{esc(self.typed_val)}" placeholder="{esc(self.placeholder)}" autocomplete="off" />
              </div>
              {banner}
              <div class="v3-col" style="gap:7px;">{rows}</div>
            </div>
            """
            return _wrap_v3_web(
                self.theme,
                f"Station Console · {self.ep_code}",
                "Keyboard Filter",
                body,
                sidebar_items=sidebar,
                active_nav=1,
                script_js=script_js,
            )

        if self.sub_kind == "buttonless_popover":
            banner = ""
            if self.completed:
                banner = (
                    f"<div class='v3-inline-banner'>"
                    f"<span>ACTION COMPLETE</span>"
                    f"<span class='sub'>{esc(self.asset)} updated</span></div>"
                )
            cta_block = ""
            if self.pop_variant == "dismiss_then_click":
                cta_block = (
                    f"<div class='v3-row' style='justify-content:flex-end;'>"
                    f"<button class='v3-btn primary' data-uid='btn_continue'>{esc(self.cta_label)}</button>"
                    f"</div>"
                )
            elif self.pop_variant == "open_then_dismiss":
                cta_block = (
                    f"<div class='v3-row' style='justify-content:flex-end;'>"
                    f"<button class='v3-btn primary' data-uid='btn_preview'>Open Preview</button>"
                    f"</div>"
                )

            overlay_html = ""
            if self.overlay_open:
                # STRICTLY ZERO close / cancel / X buttons on the popover!
                overlay_html = f"""
                <div class="v3-overlay">
                  <div class="v3-popover">
                    <div class="v3-row" style="justify-content:space-between;">
                      <h3 style="font-size:18px;font-weight:900;">{esc(self.pop_title)}</h3>
                      <span class="v3-kbd">Esc</span>
                    </div>
                    <p style="color:var(--muted);line-height:1.45;">
                      Inspection summary for <b>{esc(self.asset)}</b> (Batch {self.ep_code}).
                      Calibration readings verified within nominal tolerance across all channels.
                    </p>
                    <div class="v3-row" style="justify-content:space-between;padding-top:6px;border-top:1px solid var(--border);">
                      <span class="v3-pill">Read-Only Sheet</span>
                      <span style="font-size:12px;color:var(--muted);font-weight:700;">Press Esc to close sheet</span>
                    </div>
                  </div>
                </div>
                """

            body = f"""
            <div class="v3-card v3-col" style="gap: 14px;">
              <div class="v3-row" style="justify-content:space-between;">
                <h2 style="font-size:19px;font-weight:900;">{esc(self.asset)}</h2>
                <span class="v3-pill">{'SHEET CLOSED' if self.overlay_dismissed else 'ACTIVE UNIT'}</span>
              </div>
              <p style="color:var(--muted);">Equipment dossier and inspection logs for sector {self.ep_code}.</p>
              {banner}
              {cta_block}
            </div>
            {overlay_html}
            """
            return _wrap_v3_web(
                self.theme,
                f"Equipment Hub · {self.ep_code}",
                "Sheet View",
                body,
                sidebar_items=sidebar,
                active_nav=0,
            )

        if self.sub_kind == "tab_traversal":
            if 0 <= self.focus_idx < len(self.field_labels) and not self.completed:
                script_js = f"const el = document.getElementById('tab_f_{self.focus_idx}'); if (el) el.focus();"
            fields_html: list[str] = []
            for idx, lbl in enumerate(self.field_labels):
                # Only first field carries data-uid for initial focus click; subsequent traversal is strictly KEY(tab)!
                uid_attr = f" data-uid='tab_f_{idx}'" if idx == 0 else ""
                fields_html.append(
                    f"<div class='v3-field'>"
                    f"<label for='tab_f_{idx}'>{esc(lbl)}</label>"
                    f"<input id='tab_f_{idx}'{uid_attr} class='v3-input' type='text' "
                    f"value='{esc(self.field_values[idx])}' placeholder='Enter {esc(lbl.lower())}...' autocomplete='off' />"
                    f"</div>"
                )
            banner = ""
            if self.completed:
                banner = (
                    f"<div class='v3-inline-banner'>"
                    f"<span>RECORD SUBMITTED</span>"
                    f"<span class='sub'>{esc(self.val_first)} &rarr; {esc(self.val_last)}</span></div>"
                )
            # STRICTLY ZERO submit button on screen!
            body = f"""
            <div class="v3-card v3-col" style="gap: 14px; max-width: 640px;">
              <div class="v3-row" style="justify-content:space-between;">
                <h2 style="font-size:19px;font-weight:900;">Keyboard Entry Sheet</h2>
                <div class="v3-row" style="gap:6px;"><span class="v3-kbd">Tab</span><span class="v3-kbd">Enter &crarr;</span></div>
              </div>
              {''.join(fields_html)}
              {banner}
            </div>
            """
            return _wrap_v3_web(
                self.theme,
                f"Entry Terminal · {self.ep_code}",
                "Tab Form",
                body,
                sidebar_items=sidebar,
                active_nav=2,
                script_js=script_js,
            )

        # typo_backspace
        if self.focused and not self.completed:
            script_js = (
                "const el = document.getElementById('typo_inp');"
                "if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }"
            )
        banner = ""
        if self.completed:
            banner = (
                f"<div class='v3-inline-banner'>"
                f"<span>ENTRY VERIFIED</span>"
                f"<span class='sub'>{esc(self.field_label)}: {esc(self.current_text)}</span></div>"
            )
        # STRICTLY ZERO Clear/Reset/Submit button on screen!
        body = f"""
        <div class="v3-card v3-col" style="gap: 14px; max-width: 620px;">
          <div class="v3-row" style="justify-content:space-between;">
            <h2 style="font-size:19px;font-weight:900;">Code Verification</h2>
            <div class="v3-row" style="gap:6px;"><span class="v3-kbd">Backspace</span><span class="v3-kbd">Enter &crarr;</span></div>
          </div>
          <div class="v3-field">
            <label for="typo_inp">{esc(self.field_label)}</label>
            <input id="typo_inp" data-uid="typo_inp" class="v3-input" type="text"
                   value="{esc(self.current_text)}" placeholder="Enter code..." autocomplete="off" />
          </div>
          <div style="font-size:12px;color:var(--muted);">Verify code characters before pressing Enter.</div>
          {banner}
        </div>
        """
        return _wrap_v3_web(
            self.theme,
            f"Verification Desk · {self.ep_code}",
            "Code Check",
            body,
            sidebar_items=sidebar,
            active_nav=3,
            script_js=script_js,
        )

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.completed:
            return _done_step()

        if self.sub_kind == "command_filter":
            if self.typed_val != self.query:
                if not self.focused:
                    act, val = _sample_click(self.rng, "kbd_filter", dom_boxes)
                    return act, [val], True, "kbd_focus_filter"
                act, val = _make_type(self.instruction, self.query, span_computer, mode_id="type_filter")
                return act, [val], False, "kbd_type_filter"
            return _key_step("enter", "kbd_submit_enter")

        if self.sub_kind == "buttonless_popover":
            if self.pop_variant == "open_then_dismiss" and not self.overlay_open and not self.overlay_dismissed:
                act, val = _sample_click(self.rng, "btn_preview", dom_boxes)
                return act, [val], False, "kbd_open_popover"
            if self.overlay_open:
                return _key_step("escape", "kbd_dismiss_escape")
            # dismiss_then_click remaining CTA
            act, val = _sample_click(self.rng, "btn_continue", dom_boxes)
            return act, [val], False, "kbd_post_escape_click"

        if self.sub_kind == "tab_traversal":
            last_idx = len(self.field_labels) - 1
            if self.field_values[0] != self.val_first:
                if self.focus_idx != 0:
                    act, val = _sample_click(self.rng, "tab_f_0", dom_boxes)
                    return act, [val], True, "kbd_focus_first_field"
                act, val = _make_type(self.instruction, self.val_first, span_computer, mode_id="type_tab_first")
                return act, [val], False, "kbd_type_first_field"
            if self.focus_idx < last_idx:
                return _key_step("tab", "kbd_tab_next_field")
            if self.field_values[last_idx] != self.val_last:
                act, val = _make_type(self.instruction, self.val_last, span_computer, mode_id="type_tab_last")
                return act, [val], False, "kbd_type_last_field"
            return _key_step("enter", "kbd_tab_submit_enter")

        # typo_backspace
        if not self.focused:
            act, val = _sample_click(self.rng, "typo_inp", dom_boxes)
            return act, [val], True, "kbd_focus_typo"
        if len(self.current_text) > len(self.target_code):
            return _key_step("backspace", "kbd_typo_backspace")
        return _key_step("enter", "kbd_typo_submit_enter")

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return

        if self.sub_kind == "command_filter":
            if action.type == "click" and hit_uid == "kbd_filter":
                self.focused = True
            elif action.type == "type" and self.focused:
                self.typed_val = action.text or self.query
            elif action.type == "key" and action.key == "enter" and self.typed_val == self.query:
                self.completed = True
            return

        if self.sub_kind == "buttonless_popover":
            if action.type == "click" and hit_uid == "btn_preview" and self.pop_variant == "open_then_dismiss":
                self.overlay_open = True
            elif action.type == "key" and action.key == "escape" and self.overlay_open:
                self.overlay_open = False
                self.overlay_dismissed = True
                if self.pop_variant in ("direct_dismiss", "open_then_dismiss"):
                    self.completed = True
            elif action.type == "click" and hit_uid == "btn_continue" and self.overlay_dismissed:
                self.completed = True
            return

        if self.sub_kind == "tab_traversal":
            last_idx = len(self.field_labels) - 1
            if action.type == "click" and hit_uid == "tab_f_0":
                self.focus_idx = 0
            elif action.type == "type" and self.focus_idx == 0:
                self.field_values[0] = action.text or self.val_first
            elif action.type == "key" and action.key == "tab" and 0 <= self.focus_idx < last_idx:
                self.focus_idx += 1
            elif action.type == "type" and self.focus_idx == last_idx:
                self.field_values[last_idx] = action.text or self.val_last
            elif (
                action.type == "key"
                and action.key == "enter"
                and self.field_values[0] == self.val_first
                and self.field_values[last_idx] == self.val_last
            ):
                self.completed = True
            return

        # typo_backspace
        if action.type == "click" and hit_uid == "typo_inp":
            self.focused = True
        elif action.type == "key" and action.key == "backspace" and self.focused and self.current_text:
            self.current_text = self.current_text[:-1]
        elif action.type == "key" and action.key == "enter" and self.current_text == self.target_code:
            self.completed = True


# ===========================================================================
# Family 3: MdInlineStatusWebApp (Pillar 2 — Inline-Banner DONE, Native Inputs,
#           Distractor Focus, Single-Card Non-DONE CTAs, Native Scroll Lists)
# ===========================================================================
class MdInlineStatusWebApp(BaseWaitApp):
    """Disjoint Pillar-2 web workflows targeting OOD browser_holdout & unseen_web failure modes."""

    family = "md_inline_status_web"
    pillar = "pillar2_web"

    def __init__(self, seed: int, theme: str = "sage_desk") -> None:
        t_key = theme if theme in V3_WEB_THEMES else V3_WEB_THEMES[seed % len(V3_WEB_THEMES)]
        super().__init__(seed, t_key)

        self.sub_kind = self.rng.choices(
            ["native_form_distractor", "detail_card_cta", "native_scroll_list", "inline_toggle_panel"],
            weights=[0.32, 0.25, 0.23, 0.20],
            k=1,
        )[0]
        self.ep_code = f"OPS-{(self.seed * 6997) % 99991:05d}"
        self.completed = False
        # ~55% keep ALL forms / toggles / buttons visible on DONE with green inline status banner!
        self.inline_banner_done = bool(self.rng.random() < 0.55)
        self.show_sidebar = bool(self.rng.random() < 0.45)

        if self.sub_kind == "native_form_distractor":
            n_fields = self.rng.choice([2, 3])
            self.fields = self.rng.sample(list(V3_FORM_LABELS), n_fields)
            self.target_idx = self.rng.randrange(n_fields)
            self.target_field = self.fields[self.target_idx]
            use_email = self.target_field == "Operator Contact"
            self.target_text = self.rng.choice(V3_OPERATOR_EMAILS if use_email else V3_TYPING_CODES)
            self.values = [""] * n_fields

            # Focus regime: 45% distractor-focused (kills "any focused input => TYPE"),
            # 25% target pre-focused (teaches native focus ring + retained placeholder => TYPE),
            # 30% unfocused (click -> type)
            self.focus_regime = self.rng.choices(
                ["distractor_focused", "target_prefocused", "unfocused"],
                weights=[0.45, 0.25, 0.30],
                k=1,
            )[0]
            if self.focus_regime == "distractor_focused":
                distractors = [i for i in range(n_fields) if i != self.target_idx]
                self.focused_idx = self.rng.choice(distractors)
            elif self.focus_regime == "target_prefocused":
                self.focused_idx = self.target_idx
            else:
                self.focused_idx = -1

            self.submit_label = self.rng.choice(
                ["Record Entry", "Save Profile", "Register Pass", "Update Roster", "Commit Log"]
            )
            others = self.rng.sample(["Discard", "Revert", "Clear Draft"], self.rng.choice([1, 2]))
            self.buttons = [self.submit_label] + others
            self.rng.shuffle(self.buttons)
            self.form_title = self.rng.choice(
                ["Clinic Intake Desk", "Depot Dispatch Sheet", "Lab Calibration Form", "Campus Pass Desk"]
            )
            self.card_align = self.rng.choice(["flex-start", "center", "flex-end"])
            self.instruction = self.rng.choice(
                [
                    f"Enter '{self.target_text}' in {self.target_field} and click {self.submit_label}.",
                    f"Type '{self.target_text}' into the {self.target_field} field, then click {self.submit_label}.",
                ]
            )

        elif self.sub_kind == "detail_card_cta":
            # Kills premature DONE on centered single-card detail views!
            self.card_flow = self.rng.choices(
                ["single_cta", "two_stage_cta", "grid_to_detail"],
                weights=[0.35, 0.35, 0.30],
                k=1,
            )[0]
            pool = list(V3_LAB_ASSETS if (seed % 2 == 0) else V3_FLEET_UNITS)
            self.rng.shuffle(pool)
            self.grid_items = pool[:3]
            self.target_item = self.grid_items[self.rng.randrange(3)]
            self.stage = "grid" if self.card_flow == "grid_to_detail" else "card_stage1"
            self.cta1_label = self.rng.choice(["Reserve Asset", "Assign Unit", "Claim Permit", "Queue Transfer"])
            self.cta2_label = self.rng.choice(["Authorize Dispatch", "Finalize Transfer", "Confirm Allocation"])
            self.badge_tag = self.rng.choice(["ASSET DOSSIER", "UNIT RECORD", "PERMIT FILE", "BENCH PROFILE"])
            self.swatch = self.rng.choice(["#0f766e", "#be185d", "#0e7490", "#b45309", "#4f46e5", "#047857"])
            if self.card_flow == "single_cta":
                self.instruction = f"Click '{self.cta1_label}' on the '{self.target_item}' dossier."
            elif self.card_flow == "two_stage_cta":
                self.instruction = (
                    f"Click '{self.cta1_label}' and then '{self.cta2_label}' for '{self.target_item}'."
                )
            else:
                self.instruction = (
                    f"Open '{self.target_item}' from the roster and click '{self.cta1_label}'."
                )

        elif self.sub_kind == "native_scroll_list":
            # Real CSS overflow-y: auto list with clickable row buttons & ZERO fake .scroll-track!
            pool = list(V3_LAB_ASSETS if (seed % 2 == 0) else V3_FLEET_UNITS)
            n_items = self.rng.randint(10, min(13, len(pool)))
            self.items = self.rng.sample(pool, n_items)
            self.row_pitch = 70  # 60px row + 10px margin-bottom
            self.pane_h = 376  # matches rendered container height
            self.content_h = n_items * self.row_pitch + 20
            self.max_scroll = max(0, self.content_h - self.pane_h)

            self.scroll_regime = "down" if self.rng.random() < 0.70 else "up"
            if self.scroll_regime == "down":
                self.scroll_px = 0
                self.target_idx = self.rng.randint(6, n_items - 2)
            else:
                self.scroll_px = self.max_scroll
                self.target_idx = self.rng.randint(0, 3)

            self.target_item = self.items[self.target_idx]
            self.row_verb = self.rng.choice(["Assign", "Inspect", "Verify", "Calibrate", "Reserve"])
            self.list_title = self.rng.choice(
                ["Laboratory Roster", "Fleet Bay Directory", "Instrument Registry", "Depot Inventory"]
            )
            dir_word = "down" if self.scroll_regime == "down" else "up"
            self.instruction = f"Scroll {dir_word} and click {self.row_verb} on '{self.target_item}'."

        else:  # inline_toggle_panel
            self.toggles = self.rng.sample(list(V3_TOGGLE_CONTROLS), 4)
            self.n_targets = 1 if self.rng.random() < 0.40 else 2
            self.target_toggles = self.rng.sample(self.toggles, self.n_targets)
            distractors = [t for t in self.toggles if t not in self.target_toggles]
            self.checked: set[str] = {self.rng.choice(distractors)} if self.rng.random() < 0.55 else set()
            self.require_save_btn = bool(self.rng.random() < 0.30)
            self.grid_2x2 = bool(self.rng.random() < 0.45)
            self.panel_title = self.rng.choice(
                ["Facility Safety Controls", "Sensor Routing Policies", "Lab Bench Switches", "Depot Access Rules"]
            )
            if self.n_targets == 1:
                if self.require_save_btn:
                    self.instruction = f"Enable '{self.target_toggles[0]}' and click Apply Rules."
                else:
                    self.instruction = f"Enable '{self.target_toggles[0]}' in {self.panel_title}."
            else:
                if self.require_save_btn:
                    self.instruction = (
                        f"Enable both '{self.target_toggles[0]}' and '{self.target_toggles[1]}', then click Apply Rules."
                    )
                else:
                    self.instruction = (
                        f"Enable both '{self.target_toggles[0]}' and '{self.target_toggles[1]}'."
                    )

    def _target_row_visible(self) -> bool:
        top = 10 + self.target_idx * self.row_pitch - self.scroll_px
        bot = top + 60
        return top >= 6 and bot <= (self.pane_h - 6)

    def _render_emblem_svg(self, label: str, swatch: str, w: int = 160, h: int = 106) -> str:
        code = label.split()[-1][:4].upper()
        return (
            f'<svg width="{w}" height="{h}" viewBox="0 0 160 106">'
            f'<rect width="160" height="106" rx="10" fill="{swatch}" opacity="0.14"/>'
            f'<rect x="18" y="18" width="124" height="70" rx="8" fill="{swatch}" opacity="0.22"/>'
            f'<polygon points="80,24 106,52 80,80 54,52" fill="{swatch}" opacity="0.88"/>'
            f'<text x="80" y="56" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="900">{html_lib.escape(code)}</text>'
            f"</svg>"
        )

    def render_html(self) -> str:
        esc = html_lib.escape
        sidebar = ("Dashboard", "Operations", "Records", "Policy") if self.show_sidebar else None
        script_js = ""

        if self.sub_kind == "native_form_distractor":
            if self.completed and not self.inline_banner_done:
                body = f"""
                <div class="v3-detail-wrap">
                  <div class="v3-card v3-col" style="width:560px;align-items:center;text-align:center;gap:12px;border-color:var(--success);">
                    <div class="v3-inline-banner" style="justify-content:center;width:100%;">ENTRY CONFIRMED</div>
                    <div style="font-size:18px;font-weight:900;">{esc(self.target_field)}: {esc(self.target_text)}</div>
                    <div style="color:var(--muted);">Logged in {esc(self.form_title)} ({self.ep_code}).</div>
                  </div>
                </div>
                """
                return _wrap_v3_web(self.theme, self.form_title, f"Ref {self.ep_code}", body, sidebar_items=sidebar, active_nav=1)

            if 0 <= self.focused_idx < len(self.fields) and not self.completed:
                script_js = f"const el = document.getElementById('f_inp_{self.focused_idx}'); if (el) el.focus();"

            fields_html: list[str] = []
            for idx, flbl in enumerate(self.fields):
                fields_html.append(
                    f"<div class='v3-field'>"
                    f"<label for='f_inp_{idx}'>{esc(flbl)}</label>"
                    f"<input id='f_inp_{idx}' data-uid='f_inp_{idx}' class='v3-input' type='text' "
                    f"value='{esc(self.values[idx])}' placeholder='Enter {esc(flbl.lower())}...' autocomplete='off' />"
                    f"</div>"
                )
            btns_html: list[str] = []
            for idx, blbl in enumerate(self.buttons):
                cls = "v3-btn primary" if blbl == self.submit_label else "v3-btn"
                uid = "btn_submit" if blbl == self.submit_label else f"btn_other_{idx}"
                btns_html.append(f"<button class='{cls}' data-uid='{uid}'>{esc(blbl)}</button>")

            # Inline green banner keeps ALL form inputs & buttons rendered on screen!
            banner_html = ""
            if self.completed:
                banner_html = (
                    f"<div class='v3-inline-banner'>"
                    f"<span>SAVED &amp; RECORDED</span>"
                    f"<span class='sub'>{esc(self.target_field)} updated ({self.ep_code})</span></div>"
                )

            body = f"""
            <div style="display:flex;flex:1;align-items:flex-start;justify-content:{self.card_align};">
              <div class="v3-card v3-col" style="width:560px;gap:13px;">
                <div class="v3-row" style="justify-content:space-between;">
                  <h2 style="font-size:18px;font-weight:900;">{esc(self.form_title)}</h2>
                  <span class="v3-pill">{'SAVED' if self.completed else 'DRAFT'}</span>
                </div>
                {''.join(fields_html)}
                <div class="v3-row" style="margin-top:4px;">{''.join(btns_html)}</div>
                {banner_html}
              </div>
            </div>
            """
            return _wrap_v3_web(
                self.theme,
                self.form_title,
                f"Session {self.ep_code}",
                body,
                sidebar_items=sidebar,
                active_nav=1,
                script_js=script_js,
            )

        if self.sub_kind == "detail_card_cta":
            if self.stage == "grid":
                cards = "".join(
                    f"<div class='v3-card v3-col' style='gap:8px;cursor:pointer;padding:14px;' data-uid='card_{i}'>"
                    f"{self._render_emblem_svg(name, self.swatch, 180, 96)}"
                    f"<div class='v3-pill' style='align-self:flex-start;'>{esc(self.badge_tag)}</div>"
                    f"<div style='font-size:15px;font-weight:900;'>{esc(name)}</div>"
                    f"<div style='font-size:12px;color:var(--accent);font-weight:800;'>Inspect Dossier &rarr;</div>"
                    f"</div>"
                    for i, name in enumerate(self.grid_items)
                )
                body = f"""
                <div class="v3-row" style="justify-content:space-between;">
                  <h2 style="font-size:19px;font-weight:900;">Active Asset Roster</h2>
                  <span class="v3-pill">{len(self.grid_items)} Available</span>
                </div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px;">{cards}</div>
                """
                return _wrap_v3_web(self.theme, f"Asset Registry · {self.ep_code}", "Roster View", body, sidebar_items=sidebar, active_nav=2)

            # Centered single-card detail view (NON-DONE when stage1/stage2, inline-banner DONE when completed!)
            if self.completed and not self.inline_banner_done:
                body = f"""
                <div class="v3-detail-wrap">
                  <div class="v3-detail-card" style="text-align:center;align-items:center;border-color:var(--success);">
                    <div class="v3-inline-banner" style="justify-content:center;width:100%;">ALLOCATION CONFIRMED</div>
                    <h2 style="font-size:21px;font-weight:900;">{esc(self.target_item)}</h2>
                    <div style="color:var(--muted);">Authorization recorded under {self.ep_code}.</div>
                  </div>
                </div>
                """
                return _wrap_v3_web(self.theme, f"Asset Registry · {self.ep_code}", "Dossier", body, sidebar_items=sidebar, active_nav=2)

            stage_pill = ""
            if self.stage == "card_stage2" and not self.completed:
                stage_pill = "<span class='v3-pill stage-ok'>Step 1 Complete &middot; Ready for Final Authorization</span>"
            elif self.completed:
                stage_pill = "<span class='v3-pill stage-ok'>VERIFIED</span>"

            if self.stage == "card_stage2":
                cta_uid = "btn_cta2"
                cta_txt = self.cta2_label
            else:
                cta_uid = "btn_cta1"
                cta_txt = self.cta1_label

            inline_done_html = ""
            if self.completed:
                inline_done_html = (
                    f"<div class='v3-inline-banner'>"
                    f"<span>REQUEST COMPLETED</span>"
                    f"<span class='sub'>{esc(self.target_item)} &middot; {self.ep_code}</span></div>"
                )

            body = f"""
            <div class="v3-detail-wrap">
              <div class="v3-detail-card">
                <div class="v3-row" style="justify-content:space-between;">
                  <span class="v3-pill">{esc(self.badge_tag)} &middot; {self.ep_code}</span>
                  {stage_pill}
                </div>
                <div class="v3-row" style="gap:22px;align-items:flex-start;">
                  {self._render_emblem_svg(self.target_item, self.swatch, 180, 118)}
                  <div class="v3-col" style="flex:1;gap:8px;">
                    <h2 style="font-size:22px;font-weight:900;">{esc(self.target_item)}</h2>
                    <p style="color:var(--muted);line-height:1.45;">
                      Assigned to Sector B &middot; Inspection current. Confirm authorization to update facility records.
                    </p>
                    <div class="v3-row" style="margin-top:6px;">
                      <button class="v3-btn-lg" data-uid="{cta_uid}">{esc(cta_txt)}</button>
                    </div>
                  </div>
                </div>
                {inline_done_html}
              </div>
            </div>
            """
            return _wrap_v3_web(self.theme, f"Asset Registry · {self.ep_code}", "Dossier View", body, sidebar_items=sidebar, active_nav=2)

        if self.sub_kind == "native_scroll_list":
            if self.completed and not self.inline_banner_done:
                body = f"""
                <div class="v3-detail-wrap">
                  <div class="v3-card v3-col" style="width:560px;align-items:center;text-align:center;gap:12px;border-color:var(--success);">
                    <div class="v3-inline-banner" style="justify-content:center;width:100%;">{esc(self.row_verb.upper())} COMPLETE</div>
                    <div style="font-size:18px;font-weight:900;">{esc(self.target_item)}</div>
                    <div style="color:var(--muted);">Updated in {esc(self.list_title)} ({self.ep_code}).</div>
                  </div>
                </div>
                """
                return _wrap_v3_web(self.theme, self.list_title, "Directory", body, sidebar_items=sidebar, active_nav=0)

            script_js = f"const sc = document.getElementById('scroller'); if (sc) sc.scrollTop = {int(self.scroll_px)};"
            banner_html = ""
            if self.completed:
                banner_html = (
                    f"<div class='v3-inline-banner'>"
                    f"<span>{esc(self.row_verb.upper())} CONFIRMED: {esc(self.target_item)}</span>"
                    f"<span class='sub'>{self.ep_code}</span></div>"
                )
            rows_html: list[str] = []
            for idx, name in enumerate(self.items):
                done_cls = " done-row" if (self.completed and idx == self.target_idx) else ""
                rows_html.append(
                    f"<div class='v3-scroll-row{done_cls}'>"
                    f"<div><div style='font-weight:800;font-size:14px;'>{esc(name)}</div>"
                    f"<div style='font-size:12px;color:var(--muted);'>Bay #{idx + 1:02d} &middot; Unit {self.ep_code[-3:]}-{idx + 10}</div></div>"
                    f"<button class='v3-btn primary' data-uid='row_btn_{idx}'>{esc(self.row_verb)}</button>"
                    f"</div>"
                )
            # Real native CSS overflow-y: auto pane — ZERO .scroll-track, ZERO "Rows X-Y / N" pill!
            body = f"""
            <div class="v3-row" style="justify-content:space-between;">
              <h2 style="font-size:18px;font-weight:900;">{esc(self.list_title)}</h2>
              <span class="v3-pill">Directory &middot; {self.ep_code}</span>
            </div>
            {banner_html}
            <div class="v3-scroll-pane" id="scroller" style="height:{self.pane_h}px;flex:none;">
              {''.join(rows_html)}
            </div>
            """
            return _wrap_v3_web(
                self.theme,
                self.list_title,
                "Directory",
                body,
                sidebar_items=sidebar,
                active_nav=0,
                script_js=script_js,
            )

        # inline_toggle_panel
        if self.completed and not self.inline_banner_done:
            enabled_str = ", ".join(self.target_toggles)
            body = f"""
            <div class="v3-detail-wrap">
              <div class="v3-card v3-col" style="width:560px;align-items:center;text-align:center;gap:12px;border-color:var(--success);">
                <div class="v3-inline-banner" style="justify-content:center;width:100%;">POLICY UPDATED</div>
                <div style="font-size:17px;font-weight:900;">Enabled: {esc(enabled_str)}</div>
                <div style="color:var(--muted);">{esc(self.panel_title)} ({self.ep_code}) saved.</div>
              </div>
            </div>
            """
            return _wrap_v3_web(self.theme, self.panel_title, f"Policy {self.ep_code}", body, sidebar_items=sidebar, active_nav=3)

        grid_css = "display:grid;grid-template-columns:1fr 1fr;gap:12px;" if self.grid_2x2 else "display:flex;flex-direction:column;gap:10px;"
        rows_html = []
        for idx, lbl in enumerate(self.toggles):
            is_on = lbl in self.checked
            on_cls = " on" if is_on else ""
            rows_html.append(
                f"<div class='v3-toggle-row{on_cls}' data-uid='tog_{idx}'>"
                f"<span style='font-weight:800;font-size:14px;'>{esc(lbl)}</span>"
                f"<div class='v3-switch{on_cls}'><div class='v3-switch-knob'></div></div>"
                f"</div>"
            )
        save_html = (
            "<div class='v3-row' style='justify-content:flex-end;margin-top:4px;'>"
            "<button class='v3-btn primary' data-uid='btn_apply'>Apply Rules</button></div>"
            if self.require_save_btn
            else ""
        )
        banner_html = ""
        if self.completed:
            banner_html = (
                f"<div class='v3-inline-banner'>"
                f"<span>RULES APPLIED SUCCESSFULLY</span>"
                f"<span class='sub'>{len(self.target_toggles)} control(s) enabled</span></div>"
            )
        body = f"""
        <div class="v3-card v3-col" style="gap:14px;max-width:660px;">
          <div class="v3-row" style="justify-content:space-between;">
            <h2 style="font-size:18px;font-weight:900;">{esc(self.panel_title)}</h2>
            <span class="v3-pill">{'UPDATED' if self.completed else 'CONFIG'}</span>
          </div>
          <div style="{grid_css}">{''.join(rows_html)}</div>
          {save_html}
          {banner_html}
        </div>
        """
        return _wrap_v3_web(self.theme, self.panel_title, f"Policy {self.ep_code}", body, sidebar_items=sidebar, active_nav=3)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.completed:
            return _done_step()

        if self.sub_kind == "native_form_distractor":
            t_uid = f"f_inp_{self.target_idx}"
            if self.values[self.target_idx] != self.target_text:
                if self.focused_idx != self.target_idx:
                    act, val = _sample_click(self.rng, t_uid, dom_boxes)
                    st = "focus_from_distractor" if self.focused_idx >= 0 else "focus_unfocused_input"
                    return act, [val], True, st
                act, val = _make_type(self.instruction, self.target_text, span_computer, mode_id="type_native_input")
                return act, [val], False, f"type_{self.focus_regime}"
            act, val = _sample_click(self.rng, "btn_submit", dom_boxes)
            return act, [val], False, "submit_native_form"

        if self.sub_kind == "detail_card_cta":
            if self.stage == "grid":
                idx = self.grid_items.index(self.target_item)
                act, val = _sample_click(self.rng, f"card_{idx}", dom_boxes)
                return act, [val], False, "open_detail_card"
            if self.stage == "card_stage1":
                act, val = _sample_click(self.rng, "btn_cta1", dom_boxes)
                return act, [val], False, "detail_card_cta1"
            act, val = _sample_click(self.rng, "btn_cta2", dom_boxes)
            return act, [val], False, "detail_card_cta2"

        if self.sub_kind == "native_scroll_list":
            btn_uid = f"row_btn_{self.target_idx}"
            if self._target_row_visible() and btn_uid in dom_boxes:
                act, val = _sample_click(self.rng, btn_uid, dom_boxes)
                return act, [val], False, "click_scrolled_row_btn"
            target_top = 10 + self.target_idx * self.row_pitch
            if target_top >= self.scroll_px + self.pane_h - 66:
                dy = round(self.rng.uniform(0.50, 0.68), 3)
                return (
                    WaitAction(type="scroll", scroll_dy=dy),
                    [_valid_dict(atype="scroll", mode_id="scroll_down_native", scroll_dir=1)],
                    False,
                    "native_scroll_down",
                )
            dy = -round(self.rng.uniform(0.50, 0.68), 3)
            return (
                WaitAction(type="scroll", scroll_dy=dy),
                [_valid_dict(atype="scroll", mode_id="scroll_up_native", scroll_dir=-1)],
                False,
                "native_scroll_up",
            )

        # inline_toggle_panel
        remaining = [t for t in self.target_toggles if t not in self.checked]
        if remaining:
            pairs = [_sample_click(self.rng, f"tog_{self.toggles.index(t)}", dom_boxes) for t in remaining]
            chosen_act, _ = self.rng.choice(pairs)
            valids = [v for _, v in pairs]
            return chosen_act, valids, False, "toggle_inline_control"
        act, val = _sample_click(self.rng, "btn_apply", dom_boxes)
        return act, [val], False, "apply_inline_toggles"

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return

        if self.sub_kind == "native_form_distractor":
            if action.type == "click" and hit_uid.startswith("f_inp_"):
                idx = int(hit_uid[6:])
                if 0 <= idx < len(self.fields):
                    self.focused_idx = idx
            elif action.type == "type" and 0 <= self.focused_idx < len(self.fields):
                self.values[self.focused_idx] = action.text or self.target_text
            elif action.type == "click" and hit_uid == "btn_submit":
                if self.values[self.target_idx].strip().lower() == self.target_text.strip().lower():
                    self.completed = True
            return

        if self.sub_kind == "detail_card_cta":
            if self.stage == "grid" and action.type == "click" and hit_uid.startswith("card_"):
                idx = int(hit_uid[5:])
                if 0 <= idx < len(self.grid_items) and self.grid_items[idx] == self.target_item:
                    self.stage = "card_stage1"
            elif self.stage == "card_stage1" and action.type == "click" and hit_uid == "btn_cta1":
                if self.card_flow == "two_stage_cta":
                    self.stage = "card_stage2"
                else:
                    self.completed = True
            elif self.stage == "card_stage2" and action.type == "click" and hit_uid == "btn_cta2":
                self.completed = True
            return

        if self.sub_kind == "native_scroll_list":
            if action.type == "scroll":
                delta = int(round(action.scroll_dy * 340.0))
                if delta == 0:
                    delta = 180 if action.scroll_dy >= 0 else -180
                self.scroll_px = max(0, min(self.max_scroll, self.scroll_px + delta))
            elif action.type == "click" and hit_uid == f"row_btn_{self.target_idx}":
                self.completed = True
            return

        # inline_toggle_panel
        if action.type == "click" and hit_uid.startswith("tog_"):
            idx = int(hit_uid[4:])
            if 0 <= idx < len(self.toggles):
                lbl = self.toggles[idx]
                if lbl in self.checked:
                    self.checked.remove(lbl)
                else:
                    self.checked.add(lbl)
                if not self.require_save_btn and all(t in self.checked for t in self.target_toggles):
                    self.completed = True
        elif action.type == "click" and hit_uid == "btn_apply":
            if all(t in self.checked for t in self.target_toggles):
                self.completed = True


_V3_APP_CLASSES: dict[str, type[BaseWaitApp]] = {
    "md_proximity_dodge": MdProximityDodgeGame,
    "md_keyboard_workflows": MdKeyboardWorkflowApp,
    "md_inline_status_web": MdInlineStatusWebApp,
}


def make_md_v3_app(family: str, *, seed: int, theme: str | None = None) -> BaseWaitApp:
    if family not in _V3_APP_CLASSES:
        raise ValueError(f"Unknown V3 family {family!r}; expected one of {MD_V3_FAMILIES}")
    cls = _V3_APP_CLASSES[family]
    if theme is None:
        if family == "md_proximity_dodge":
            keys = list(_DODGE_THEMES.keys())
            theme = keys[seed % len(keys)]
        else:
            theme = V3_WEB_THEMES[seed % len(V3_WEB_THEMES)]
    return cls(seed=seed, theme=theme)


__all__ = [
    "MD_V3_FAMILIES",
    "V3_SEED_BASES",
    "V3_WEB_THEMES",
    "_EXTRA_DINO_RE",
    "_SHORTCUT_RE",
    "MdInlineStatusWebApp",
    "MdKeyboardWorkflowApp",
    "MdProximityDodgeGame",
    "make_md_v3_app",
]
