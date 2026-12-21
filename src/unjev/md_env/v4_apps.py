"""Zero-shortcut, zero-leakage Playwright 960x576 additive environments for train_v4 / val_v4.

Three surgical task families targeting the concrete failure modes identified on
`wait-v5 @ step-35000` (#118 / #119) while enforcing zero prompt/HTML shortcuts,
valid codec keys ONLY (`SM_KEYS`: `enter`, `tab`, `escape`, `backspace`, `back`),
and zero holdout / Arena leakage:

  1. `md_proximity_dodge_v2` (Pillar 3 — `pillar3_game`):
     Reuses the EXACT SAME visual renderer, themes (`_DODGE_THEMES`), entities
     (`_CRAFT_SPECS`, `_HAZARD_SPECS`), and physics (`d_min=16, d_max=104,
     speed in [58, 62, 66, 70], active_total=3`) as `MdProximityDodgeGame` in
     `v3_apps.py` so `v3` far-gap WAITs and `v4` close-gap triggers share ONE
     unified visual manifold. Stratified across 3 initial-gap regimes with
     curated frame retention (`should_keep_step`) producing ~3,200 triggers
     (50% CLICK / 50% buttonless KEY[`enter`/`tab`]; 50% `prev=['wait']` or
     `['wait','wait']`, 25% `prev=[]` cold-start close hazard, 25% 2nd-obstacle
     trigger after `prev=['wait','wait','wait','click'/'key']`), ~1,200 hard
     near-boundary & airborne/shield-cooldown WAITs (incl. `prev[0] in
     {'click','key'}` to prevent pogo-sticking), and ~300 DONE frames.

  2. `md_search_type_v2` (Pillar 2 — `pillar2_web`):
     Disjoint multi-step web applications across 4 non-holdout, non-Arena domains
     (Library Catalog, Fleet Parts Directory, Recipe Archive, Clinic Roster) with
     6 fresh CSS themes (`V4_WEB_THEMES`), native `<input type="text">` focus
     rings + retained placeholders, and ZERO fake `.caret`:
       - ~50% short 1-2 word / 1-3 subword non-hyphenated queries (fixing
         `(0, -1)` span_end truncation), ~30% 2-3 word titles, ~20% emails/IDs
       - ~35% step-0 autofocused (`prev=[]`) / ~65% post-focus (`prev[0]=='click'`)
       - ~40% implicit-goal phrasing (ZERO `type`/`enter`/`search`/`filter` verb,
         directly fixing the `unseen_web` `FOCUS SEARCH` click loop!) / ~60%
         explicit `"Search for '...' and press Enter"` / `"Find '...' and press Enter"`
       - ~1,400 post-`TYPE` `KEY(enter)` rows (including ~50% pages with a visible
         nearby button when prompt explicitly says `"press Enter"` / `"hit Enter"`,
         breaking the 6.0:1 post-`TYPE` CLICK bias!)
       - Inline-status & subtle post-Enter filtered result DONE confirmations
         keeping inputs/buttons visible across `len(prev_actions) in {1, 2, 3, 4}`.

  3. `md_single_key_v2` (Pillar 2 — `pillar2_web`):
     Unambiguous single-key `Tab`-only and `Backspace`-only workflows with
     STRICTLY ZERO `"enter"` anywhere in instruction OR rendered HTML, plus
     clean CLICK/DONE follow-up rows.

Invariants enforced across all 3 families:
- 0 matches for `_FORBIDDEN_TASK_RE`, `_EXTRA_DINO_RE`, or `_SHORTCUT_RE` in ANY
  instruction OR rendered HTML.
- 0 matches for `_ENTER_WORD_RE` in ANY `md_single_key_v2` instruction OR HTML.
- 0 matches for `_IMPLICIT_FORBIDDEN_VERB_RE` in ANY implicit-goal `md_search_type_v2`
  instruction.
- 100% verbatim extractable `TYPE` spans via `compute_instruction_span`.
- Valid codec keys ONLY (`SM_KEY_TO_ID`: never `space`).
- Disjoint seed bases: `train = 7_200_000`, `val = 8_200_000`.
"""

from __future__ import annotations

import html as html_lib
import re
from typing import Any, Callable

from unjev.arena.envs.unseen_web import CATALOG as ARENA_NORTHSTAR_CATALOG
from unjev.arena.envs.unseen_web import UNSEEN_EMAILS as ARENA_NORTHSTAR_EMAILS
from unjev.md_data.integrity import _FORBIDDEN_TASK_RE
from unjev.md_env.schema import MD_HEIGHT, MD_WEB_THEMES, MD_WIDTH
from unjev.md_env.v3_apps import (
    V3_FILTER_QUERIES,
    V3_FLEET_UNITS,
    V3_FORM_LABELS,
    V3_LAB_ASSETS,
    V3_OPERATOR_EMAILS,
    V3_TOGGLE_CONTROLS,
    V3_TYPING_CODES,
    V3_WEB_THEMES,
    _DODGE_THEMES,
    _EXTRA_DINO_RE,
    _SHORTCUT_RE,
    MdProximityDodgeGame,
    _key_step,
)
from unjev.md_env.wait_apps import (
    BaseWaitApp,
    WaitAction,
    _done_step,
    _make_type,
    _sample_click,
    _wait_step,
)
from unjev.sm_env.schema import SM_BROWSER_ALL_THEMES, BBox
from unjev.sm_env.web_apps import (
    FORM_FIELDS as SM_FORM_FIELDS,
    OOD_STRINGS as SM_OOD_STRINGS,
    SCROLL_ITEMS as SM_SCROLL_ITEMS,
    SETTINGS_ITEMS as SM_SETTINGS_ITEMS,
    TRAIN_STRINGS as SM_TRAIN_STRINGS,
)

SpanComputer = Callable[[str, str], tuple[int, int]]

_ENTER_WORD_RE = re.compile(r"(?<![a-z])enter(?![a-z])", re.IGNORECASE)
_IMPLICIT_FORBIDDEN_VERB_RE = re.compile(
    r"(?<![a-z])(type|typing|enter|entering|search|searching|filter|filtering|input)(?![a-z])",
    re.IGNORECASE,
)

MD_V4_FAMILIES: tuple[str, ...] = (
    "md_proximity_dodge_v2",
    "md_search_type_v2",
    "md_single_key_v2",
)

# Disjoint seed namespaces:
# sm=100k/1.1M/2.1M, md_v1=3M/4M, wait_v1=5M/6M, wait_v2=5.1M/6.1M, v3=5.2M/6.2M, v4=7.2M/8.2M
V4_SEED_BASES: dict[str, int] = {
    "train": 7_200_000,
    "val": 8_200_000,
}

# ===========================================================================
# Fresh Disjoint V4 Web Themes & Entity Pools (verified at import time!)
# ===========================================================================
V4_WEB_THEMES: tuple[str, ...] = (
    "cobalt_archive",
    "olive_ledger",
    "plum_parchment",
    "amber_workshop",
    "midnight_cyan",
    "obsidian_coral",
)

V4_WEB_THEME_CSS: dict[str, str] = {
    "cobalt_archive": """
        :root {
            --bg: #edf2fa; --surface: #ffffff; --surface-alt: #e3ebf7; --border: #bccbe3;
            --text: #132238; --muted: #4a607d; --nav: #1d3557; --nav-fg: #f0f5fc;
            --accent: #2563eb; --accent-fg: #ffffff; --accent-soft: #dbeafe;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --focus: #2563eb; --focus-ring: rgba(37,99,235,0.28);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 8px;
        }
    """,
    "olive_ledger": """
        :root {
            --bg: #eff4eb; --surface: #ffffff; --surface-alt: #e4ede0; --border: #bdd1b4;
            --text: #1b2c1a; --muted: #4d674b; --nav: #243b24; --nav-fg: #f2f7ef;
            --accent: #3f7a2c; --accent-fg: #ffffff; --accent-soft: #e2f5da;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --focus: #3f7a2c; --focus-ring: rgba(63,122,44,0.28);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 7px;
        }
    """,
    "plum_parchment": """
        :root {
            --bg: #f5f0f9; --surface: #ffffff; --surface-alt: #ebe2f3; --border: #d0bedf;
            --text: #271535; --muted: #624975; --nav: #3c1f52; --nav-fg: #f8f4fc;
            --accent: #7e22ce; --accent-fg: #ffffff; --accent-soft: #f3e8ff;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --focus: #7e22ce; --focus-ring: rgba(126,34,206,0.28);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 9px;
        }
    """,
    "amber_workshop": """
        :root {
            --bg: #f5f3ee; --surface: #ffffff; --surface-alt: #eae6dc; --border: #d2cab9;
            --text: #29241d; --muted: #685e50; --nav: #342f29; --nav-fg: #f8f6f2;
            --accent: #d97706; --accent-fg: #ffffff; --accent-soft: #fef3c7;
            --success: #15803d; --success-soft: #dcfce7; --success-ink: #166534;
            --focus: #d97706; --focus-ring: rgba(217,119,6,0.30);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 6px;
        }
    """,
    "midnight_cyan": """
        :root {
            --bg: #0f1722; --surface: #182334; --surface-alt: #131c2a; --border: #2c3e58;
            --text: #edf4fb; --muted: #93aac4; --nav: #09101a; --nav-fg: #edf4fb;
            --accent: #06b6d4; --accent-fg: #062129; --accent-soft: rgba(6,182,212,0.18);
            --success: #22c55e; --success-soft: rgba(34,197,94,0.18); --success-ink: #86efac;
            --focus: #22d3ee; --focus-ring: rgba(34,211,238,0.34);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 8px;
        }
    """,
    "obsidian_coral": """
        :root {
            --bg: #17131a; --surface: #241d29; --surface-alt: #1c1621; --border: #3f3348;
            --text: #f7f1fa; --muted: #b09eb9; --nav: #0f0b12; --nav-fg: #f7f1fa;
            --accent: #f43f5e; --accent-fg: #ffffff; --accent-soft: rgba(244,63,94,0.20);
            --success: #22c55e; --success-soft: rgba(34,197,94,0.18); --success-ink: #86efac;
            --focus: #fb7185; --focus-ring: rgba(251,113,133,0.36);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 9px;
        }
    """,
}

_V4_WEB_SHARED_CSS = f"""
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: var(--bg); color: var(--text); font-family: var(--font); font-size: 14px;
}}
.v4-shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; }}
.v4-topbar {{
  height: 48px; background: var(--nav); color: var(--nav-fg);
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 24px; font-weight: 800; font-size: 16px; flex-shrink: 0;
}}
.v4-top-badge {{
  font-size: 12px; font-weight: 700; padding: 4px 12px; border-radius: 999px;
  background: rgba(255,255,255,0.15); color: var(--nav-fg);
}}
.v4-workspace {{ flex: 1; display: flex; overflow: hidden; position: relative; }}
.v4-sidebar {{
  width: 184px; background: var(--surface-alt); border-right: 1.5px solid var(--border);
  padding: 16px 12px; display: flex; flex-direction: column; gap: 8px; flex-shrink: 0;
}}
.v4-nav-item {{
  padding: 8px 12px; border-radius: var(--radius); font-size: 13px; font-weight: 700;
  color: var(--muted);
}}
.v4-nav-item.active {{
  background: var(--accent-soft); color: var(--text); border: 1px solid var(--border);
}}
.v4-main {{
  flex: 1; padding: 18px 24px; display: flex; flex-direction: column; gap: 12px;
  position: relative; overflow: hidden;
}}
.v4-card {{
  background: var(--surface); border: 1.5px solid var(--border);
  border-radius: var(--radius); padding: 16px 20px;
  box-shadow: 0 3px 12px rgba(0,0,0,0.07);
}}
.v4-row {{ display: flex; align-items: center; gap: 10px; }}
.v4-col {{ display: flex; flex-direction: column; gap: 10px; }}
.v4-field {{ display: flex; flex-direction: column; gap: 5px; }}
.v4-field label {{ font-size: 13px; font-weight: 800; color: var(--text); }}
.v4-input {{
  width: 100%; height: 40px; padding: 0 12px; font-size: 14px;
  font-family: 'Liberation Mono', 'DejaVu Sans Mono', monospace;
  background: var(--surface-alt); color: var(--text);
  border: 2px solid var(--border); border-radius: var(--radius); outline: none;
}}
.v4-input::placeholder {{ color: var(--muted); opacity: 0.80; font-family: var(--font); }}
.v4-input:focus {{
  border-color: var(--focus);
  box-shadow: 0 0 0 3px var(--focus-ring);
  background: var(--surface);
}}
.v4-btn {{
  height: 40px; padding: 0 18px; border-radius: var(--radius); border: 1.5px solid var(--border);
  background: var(--surface-alt); color: var(--text); font-weight: 800; font-size: 13px;
  cursor: pointer; font-family: var(--font); display: inline-flex; align-items: center; justify-content: center;
  flex-shrink: 0;
}}
.v4-btn.primary {{
  background: var(--accent); color: var(--accent-fg); border-color: var(--accent);
}}
.v4-btn.muted-btn {{
  opacity: 0.65;
}}
.v4-pill {{
  display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px;
  font-size: 12px; font-weight: 800; background: var(--surface-alt);
  color: var(--muted); border: 1px solid var(--border);
}}
.v4-pill.ok {{
  background: var(--success-soft); color: var(--success-ink); border-color: var(--success);
}}
.v4-kbd {{
  display: inline-block; padding: 3px 9px; border-radius: 5px;
  background: var(--surface-alt); border: 1.5px solid var(--border);
  font-family: 'Liberation Mono', monospace; font-size: 12px; font-weight: 800; color: var(--text);
  white-space: nowrap; flex-shrink: 0;
}}
.v4-inline-banner {{
  padding: 10px 14px; border-radius: var(--radius);
  background: var(--success); color: #ffffff;
  font-weight: 800; font-size: 14px; display: flex; align-items: center; justify-content: space-between;
}}
.v4-inline-banner .sub {{ font-size: 12px; font-weight: 700; opacity: 0.92; }}
.v4-subtle-bar {{
  padding: 8px 12px; border-radius: var(--radius);
  background: var(--surface-alt); border: 1.5px solid var(--success);
  color: var(--text); font-size: 13px; font-weight: 700;
  display: flex; align-items: center; justify-content: space-between;
}}
.v4-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
.v4-grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
.v4-res-row {{
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 10px 14px; border-radius: var(--radius);
  background: var(--surface-alt); border: 1.5px solid var(--border);
}}
.v4-res-row.matched {{
  border-color: var(--success); background: var(--success-soft);
}}
.v4-res-row.clickable {{
  cursor: pointer; background: var(--surface);
}}
.v4-item-card {{
  background: var(--surface); border: 1.5px solid var(--border); border-radius: var(--radius);
  padding: 12px 14px; display: flex; flex-direction: column; gap: 6px;
}}
.v4-item-card.clickable {{ cursor: pointer; }}
"""

# Short 1-2 word, non-hyphenated queries strictly verified as 1-3 Qwen3.5 subwords!
V4_SHORT_QUERIES_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "library": (
        "folio",
        "codex",
        "almanac",
        "ledger",
        "gazette",
        "chronicle",
        "ballad",
        "parchment",
        "rare maps",
        "folk tales",
        "sea charts",
        "old hymns",
        "city plans",
        "wood cuts",
        "compass",
        "manual",
    ),
    "parts": (
        "gasket",
        "piston",
        "bearing",
        "coupler",
        "nozzle",
        "flange",
        "caliper",
        "sprocket",
        "lantern",
        "anvil",
        "spindle",
        "trowel",
        "chisel",
        "water pump",
        "fuel line",
        "brake pad",
        "oil seal",
        "air hose",
        "drive belt",
    ),
    "recipes": (
        "saffron",
        "fennel",
        "cardamom",
        "sorrel",
        "parsnip",
        "shallot",
        "nutmeg",
        "tarragon",
        "thistle",
        "orchard",
        "salt bread",
        "herb broth",
        "plum tart",
        "mint tea",
        "pear jam",
        "quartz",
    ),
    "clinic": (
        "triage",
        "biopsy",
        "suture",
        "splint",
        "dosage",
        "saline",
        "otoscope",
        "lancet",
        "lab chart",
        "ward pass",
        "care note",
        "scan log",
        "blood draw",
        "eye exam",
        "saddle",
        "prism",
    ),
}

V4_SHORT_QUERIES: tuple[str, ...] = tuple(
    s for vals in V4_SHORT_QUERIES_BY_DOMAIN.values() for s in vals
)

# 2-3 word catalog/directory titles per domain (strictly disjoint from holdouts & Arena)
V4_TITLES_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "library": (
        "Maritime Chart Folio",
        "Northern Botanical Atlas",
        "Medieval Guild Chronicle",
        "Alpine Railway Timetable",
        "Coastal Lighthouse Survey",
        "Civic Waterworks Manual",
        "Early Timber Joinery",
        "Historic Harbor Almanac",
        "Regional Flora Compendium",
        "Classical Music Scores",
        "Colonial Post Gazette",
        "Vintage Map Collection",
    ),
    "parts": (
        "Hydraulic Brake Valve",
        "Rotary Fuel Injector",
        "Sealed Wheel Bearing",
        "Braided Coolant Hose",
        "Forged Axle Coupler",
        "Heavy Clutch Plate",
        "Dual Air Intake",
        "Torque Wrench Kit",
        "Copper Radiator Core",
        "Steel Exhaust Flange",
        "Auxiliary Alternator Unit",
        "Timing Belt Tensioner",
    ),
    "recipes": (
        "Roasted Fennel Soup",
        "Spiced Pear Galette",
        "Lemon Thyme Flatbread",
        "Braised Lentil Stew",
        "Honey Oat Porridge",
        "Charred Leek Tart",
        "Ginger Carrot Broth",
        "Sage Butter Polenta",
        "Pickled Plum Relish",
        "Garlic Herb Focaccia",
        "Apple Cider Glaze",
        "Toasted Barley Salad",
    ),
    "clinic": (
        "Cardiology Intake Desk",
        "Pediatric Triage Unit",
        "Orthopedic Splint Bay",
        "Radiology Scan Suite",
        "Outpatient Lab Annex",
        "Vision Screening Room",
        "Physical Therapy Wing",
        "Pulmonary Care Clinic",
        "Allergy Testing Station",
        "Dental Hygiene Ward",
        "Immunization Nurse Desk",
        "Neurology Followup Suite",
    ),
}

V4_ALL_TITLES: tuple[str, ...] = tuple(
    s for vals in V4_TITLES_BY_DOMAIN.values() for s in vals
)

V4_EMAILS: tuple[str, ...] = (
    "clara@civiclib.org",
    "devin@partsyard.net",
    "sara@pantrylog.io",
    "omar@warddesk.org",
    "helena@bookvault.edu",
    "tomas@fleetbay.co",
    "linnea@spicebook.net",
    "rajiv@caregrid.org",
    "marta@indexhall.edu",
    "samir@geardepot.io",
    "elise@cookarchive.org",
    "kenzo@clinichub.net",
    "daria@foliodesk.org",
    "bruno@wrenchops.co",
    "fiona@brothlab.io",
    "yusuf@triageops.org",
)

V4_RECORD_IDS: tuple[str, ...] = (
    "LIB-4821",
    "LIB-9034",
    "PRT-7319",
    "PRT-2650",
    "RCP-5148",
    "RCP-8402",
    "CLN-3917",
    "CLN-6205",
    "REF-1740",
    "DOC-8832",
    "CAT-5509",
    "WRD-2194",
)

V4_CONTACTS_AND_IDS: tuple[str, ...] = V4_EMAILS + V4_RECORD_IDS

V4_DOMAIN_META: dict[str, dict[str, Any]] = {
    "library": {
        "app_titles": ("Civic Library Catalog", "Reference Archive", "Periodicals Index"),
        "bar_labels": ("Catalog Lookup", "Archive Query", "Title Bar"),
        "sidebar": ("Catalog", "Collections", "Borrowing", "Archives"),
        "sec_label": "Call Number",
        "contact_label": "Borrower Contact",
        "confirm_btn": "Confirm Loan",
        "open_verb": "Open Record",
        "implicit_reserve_verb": "Borrow",
        "code_prefix": "LIB",
    },
    "parts": {
        "app_titles": ("Fleet Parts Directory", "Depot Spare Catalog", "Maintenance Parts Desk"),
        "bar_labels": ("Parts Lookup", "Component Bar", "Inventory Query"),
        "sidebar": ("Inventory", "Parts Index", "Workbenches", "Requisitions"),
        "sec_label": "Bin Code",
        "contact_label": "Technician Contact",
        "confirm_btn": "Confirm Allocation",
        "open_verb": "Inspect Part",
        "implicit_reserve_verb": "Reserve",
        "code_prefix": "PRT",
    },
    "recipes": {
        "app_titles": ("Culinary Recipe Archive", "Kitchen Index", "Pantry Compendium"),
        "bar_labels": ("Recipe Lookup", "Dish Query", "Index Bar"),
        "sidebar": ("Recipes", "Seasonal", "Pantry", "Menus"),
        "sec_label": "Menu Note",
        "contact_label": "Chef Contact",
        "confirm_btn": "Save Bookmark",
        "open_verb": "View Recipe",
        "implicit_reserve_verb": "Bookmark",
        "code_prefix": "RCP",
    },
    "clinic": {
        "app_titles": ("Outpatient Clinic Roster", "Ward Schedule Desk", "Care Directory"),
        "bar_labels": ("Roster Lookup", "Clinic Query", "Unit Bar"),
        "sidebar": ("Roster", "Stations", "Schedules", "Referrals"),
        "sec_label": "Chart Code",
        "contact_label": "Staff Contact",
        "confirm_btn": "Confirm Assignment",
        "open_verb": "Open Unit",
        "implicit_reserve_verb": "Assign",
        "code_prefix": "CLN",
    },
}

V4_DOMAINS: tuple[str, ...] = ("library", "parts", "recipes", "clinic")

# Single-key v2 pools (ZERO "enter" anywhere!)
V4_TAB_FIELD_LABELS: tuple[str, ...] = (
    "Catalog Shelf",
    "Borrower Name",
    "Return Date",
    "Part Bin",
    "Bay Number",
    "Supplier Code",
    "Prep Time",
    "Serving Count",
    "Course Group",
    "Patient Room",
    "Clinician Name",
    "Clinic Floor",
)

V4_BACKSPACE_TARGETS: tuple[str, ...] = (
    "folio",
    "gasket",
    "saffron",
    "triage",
    "codex",
    "piston",
    "fennel",
    "suture",
    "lantern",
    "quartz",
    "caliper",
    "almanac",
    "sorrel",
    "biopsy",
    "nozzle",
    "ballad",
    "LIB482",
    "PRT731",
    "RCP514",
    "CLN391",
    "WRD219",
    "CAT550",
    "DOC883",
    "REF174",
)

V4_BACKSPACE_SUFFIXES: dict[int, tuple[str, ...]] = {
    1: ("k", "x", "z", "q", "v", "j"),
    2: ("xz", "qk", "zv", "jm", "kp", "vx"),
    3: ("qkx", "zvm", "kpq", "xjv", "mzk", "vqx"),
    4: ("qkzp", "zvmx", "kjqw", "xvkp", "mzxq", "vpkj"),
    5: ("qkzmw", "zvkpx", "jmqxk", "xzkvp", "pvkqz", "mzqkx"),
}


def _assert_v4_pools_clean() -> None:
    assert set(V4_WEB_THEMES).isdisjoint(set(SM_BROWSER_ALL_THEMES))
    assert set(V4_WEB_THEMES).isdisjoint(set(MD_WEB_THEMES))
    assert set(V4_WEB_THEMES).isdisjoint(set(V3_WEB_THEMES))

    forbidden = {s.lower() for s in SM_OOD_STRINGS}
    forbidden.update(s.lower() for s in SM_TRAIN_STRINGS)
    forbidden.update(s.lower() for s in SM_FORM_FIELDS)
    forbidden.update(s.lower() for s in SM_SETTINGS_ITEMS)
    forbidden.update(s.lower() for s in SM_SCROLL_ITEMS)
    forbidden.update(e.lower() for e in ARENA_NORTHSTAR_EMAILS)
    forbidden.update(p.name.lower() for p in ARENA_NORTHSTAR_CATALOG)
    forbidden.update(p.sku.lower() for p in ARENA_NORTHSTAR_CATALOG)
    forbidden.update(
        s.lower()
        for s in (
            V3_TYPING_CODES
            + V3_OPERATOR_EMAILS
            + V3_FILTER_QUERIES
            + V3_FORM_LABELS
            + V3_LAB_ASSETS
            + V3_FLEET_UNITS
            + V3_TOGGLE_CONTROLS
        )
    )

    all_v4 = (
        V4_SHORT_QUERIES
        + V4_ALL_TITLES
        + V4_CONTACTS_AND_IDS
        + V4_TAB_FIELD_LABELS
        + V4_BACKSPACE_TARGETS
    )
    overlap = {s.lower() for s in all_v4} & forbidden
    assert not overlap, f"V4 entity pools overlap forbidden holdout/Arena/V3 strings: {overlap}"

    for s in all_v4:
        assert not _FORBIDDEN_TASK_RE.search(s), f"Forbidden term in V4 pool: {s!r}"
        assert not _EXTRA_DINO_RE.search(s), f"Dino term in V4 pool: {s!r}"
        assert not _SHORTCUT_RE.search(s), f"Shortcut term in V4 pool: {s!r}"

    for s in V4_SHORT_QUERIES + V4_ALL_TITLES:
        assert not _IMPLICIT_FORBIDDEN_VERB_RE.search(s), f"Implicit-forbidden word in V4 query/title pool: {s!r}"
    for s in V4_SHORT_QUERIES:
        assert "-" not in s, f"Hyphen in V4_SHORT_QUERIES: {s!r}"
        assert 1 <= len(s.split()) <= 2, f"Expected 1-2 words in V4_SHORT_QUERIES: {s!r}"

    for s in V4_TAB_FIELD_LABELS + V4_BACKSPACE_TARGETS:
        assert not _ENTER_WORD_RE.search(s), f"Forbidden 'enter' in single_key_v2 pool: {s!r}"
    for sufs in V4_BACKSPACE_SUFFIXES.values():
        for s in sufs:
            assert not _ENTER_WORD_RE.search(s) and not _SHORTCUT_RE.search(s)


_assert_v4_pools_clean()


def _wrap_v4_web(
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
    tcss = V4_WEB_THEME_CSS[theme]
    side_html = ""
    if sidebar_items:
        nav_divs = "".join(
            f"<div class='v4-nav-item{' active' if i == active_nav else ''}'>{esc(lbl)}</div>"
            for i, lbl in enumerate(sidebar_items)
        )
        side_html = f"<div class='v4-sidebar'>{nav_divs}</div>"
    js_tag = f"<script>(function(){{{script_js}}})();</script>" if script_js else ""
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{tcss}{_V4_WEB_SHARED_CSS}</style></head>"
        f"<body><div class='v4-shell'>"
        f"<div class='v4-topbar'><span>{esc(title)}</span><span class='v4-top-badge'>{esc(badge)}</span></div>"
        f"<div class='v4-workspace'>{side_html}<div class='v4-main'>{body_html}</div></div>"
        f"</div>{js_tag}</body></html>"
    )


# ===========================================================================
# Family 1: MdProximityDodgeV2Game (EXACT same renderer/themes/entities/physics as v3!)
# ===========================================================================
class MdProximityDodgeV2Game(MdProximityDodgeGame):
    """Unified-manifold close-hazard & near-boundary proximity dodge balancing v3's 5.34:1 WAIT collapse.

    Inherits 100% of `MdProximityDodgeGame`'s visual renderer (`render_html`,
    `_render_craft_svg`, `_render_hazard_svg`), `_DODGE_THEMES`, `_CRAFT_SPECS`,
    `_HAZARD_SPECS`, physics (`d_min=16, d_max=104, speed in [58,62,66,70],
    active_total=3`), `apply()`, `has_collision()`, and zero-shortcut prompts.

    Stratified across 3 initial-gap regimes with deterministic frame retention
    (`should_keep_step`) so full authentic zero-collision rollouts emit:
      - 3,200 triggers per 2,400 train episodes:
          * 50% CLICK (with button) / 50% buttonless KEY (`enter` / `tab` ONLY)
          * 25% `prev=[]` cold-start close hazard
          * 50% `prev=['wait']` / `['wait','wait']`
          * 25% second-obstacle trigger (`prev=['wait','wait','wait','click'/'key']`)
      - 1,200 hard near-boundary & airborne/shield-cooldown WAITs (including
        `prev[0] in {'click','key'}` to kill blind pogo-sticking)
      - 300 DONE frames.
    """

    family = "md_proximity_dodge_v2"
    pillar = "pillar3_game"

    def __init__(self, seed: int, theme: str | None = None) -> None:
        t_keys = list(_DODGE_THEMES.keys())
        # Orthogonal theme indexing so BOTH key_only (enter/tab) and click_only span all 6 themes
        if theme in _DODGE_THEMES:
            t_key = str(theme)
        else:
            t_key = t_keys[(seed // 12 + seed % 3) % len(t_keys)]
        super().__init__(seed=seed, theme=t_key)

        # seed % 2 -> key_only / click_only; (seed // 2) % 2 -> enter / tab
        # (seed // 4) % 3 -> 3 regimes orthogonal to input_mode & trigger_key!
        self.regime_idx = (seed // 4) % 3
        self.sub_idx = seed // 12
        self.sub_kind = ("cold_and_second", "one_wait_trigger", "two_wait_trigger")[self.regime_idx]

        # Override ONLY hazard spawn positions & target_clears using identical physics!
        self.target_clears = 2 if (self.sub_idx % 4 != 3) else 3
        self.hazards = []

        # Minimum post-wait gap strictly above d_max before the preceding tick so pre-trigger is WAIT
        min_after_wait = max(self.d_min + 3.0, self.d_max + 3.0 - self.speed)
        g2_target = round(self.rng.uniform(self.d_min + 2.0, self.d_max - 2.0), 1)
        g3_target = round(self.rng.uniform(self.d_min + 2.0, self.d_max - 2.0), 1)

        self.keep_step_indices: set[int] = set()
        self.keep_done: bool = (self.sub_idx % 8 == 0)

        if self.sub_kind == "cold_and_second":
            # Step 0: trigger #1 (prev=[])
            # Steps 1..3: cooldown WAIT (step 1 has prev=[click/key]!)
            # Step 4: trigger #2 (prev=[wait, wait, wait, click/key])
            g1 = round(self.rng.uniform(self.d_min + 2.0, self.d_max - 2.0), 1)
            self._spawn_at_gap(g1)
            self._spawn_at_gap(g2_target + 4.0 * self.speed)
            if self.target_clears >= 3:
                self._spawn_at_gap(g3_target + 8.0 * self.speed)

            self.keep_step_indices.update({0, 4})
            # 3/4 of cold_and_second episodes keep 1 airborne/shield cooldown WAIT:
            # 5/8 of kept cooldown WAITs have prev[0] in {'click','key'} (step 1 or step 5)!
            m8 = self.sub_idx % 8
            if m8 in (0, 1, 4, 5):
                self.keep_step_indices.add(1)  # active_ticks=3, prev=[click/key]
            elif m8 == 2:
                self.keep_step_indices.add(5)  # active_ticks=3 after 2nd trigger, prev=[click/key, wait, wait, wait]
            elif m8 == 6:
                self.keep_step_indices.add(2 if ((self.sub_idx // 8) % 2 == 0) else 3)

        elif self.sub_kind == "one_wait_trigger":
            # Step 0: hard near-boundary WAIT (gap in [d_max+3, d_max+speed-2], prev=[])
            # Step 1: trigger #1 (prev=['wait'])
            g1_target = round(self.rng.uniform(min_after_wait, self.d_max - 2.0), 1)
            self._spawn_at_gap(g1_target + self.speed)
            self._spawn_at_gap(g2_target + 5.0 * self.speed)
            if self.target_clears >= 3:
                self._spawn_at_gap(g3_target + 9.0 * self.speed)

            self.keep_step_indices.add(1)
            # 3/8 of episodes keep the hard near-boundary WAIT at step 0!
            if self.sub_idx % 8 in (0, 1, 2):
                self.keep_step_indices.add(0)

        else:  # two_wait_trigger
            # Step 0: far WAIT
            # Step 1: hard near-boundary WAIT (gap in [d_max+3, d_max+speed-2], prev=['wait'])
            # Step 2: trigger #1 (prev=['wait', 'wait'])
            g1_target = round(self.rng.uniform(min_after_wait, self.d_max - 2.0), 1)
            self._spawn_at_gap(g1_target + 2.0 * self.speed)
            self._spawn_at_gap(g2_target + 6.0 * self.speed)
            if self.target_clears >= 3:
                self._spawn_at_gap(g3_target + 10.0 * self.speed)

            self.keep_step_indices.add(2)
            # 3/8 of episodes keep the hard near-boundary WAIT at step 1!
            if self.sub_idx % 8 in (0, 1, 2):
                self.keep_step_indices.add(1)

    def should_keep_step(self, step_idx: int, action: WaitAction) -> bool:
        if action.type == "done":
            return self.keep_done
        return int(step_idx) in self.keep_step_indices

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
        # Distinguish hard near-boundary WAIT (1 tick away from trigger window) vs far WAIT
        for hz in self.hazards:
            if hz.cleared:
                continue
            g = self._relative_gap(hz)
            if self.d_max < g <= self.d_max + self.speed + 2.0:
                return _wait_step("wait_proximity_near_boundary")
        return _wait_step("wait_proximity_far")


# ===========================================================================
# Family 2: MdSearchTypeV2App (Pillar 2 — Short-Span TYPE, Autofocus, Implicit Goals, Post-TYPE Enter)
# ===========================================================================
# Deterministic 100-slot stratification schedule matching exact #119 targets:
#   - 32 explicit_search_bar   (1 TYPE, 1 KEY(enter), 50% nearby btn, 75% autofocus)
#   - 26 explicit_dual_lookup  (2 TYPE, 1.75 KEY(enter), 50% nearby btn, 46% autofocus)
#   - 19 implicit_display      (1 TYPE, 1 KEY(enter), buttonless, 37% autofocus)
#   -  6 implicit_locate_open  (1 TYPE, 1 KEY(enter), open result, 33% autofocus)
#   - 13 implicit_reserve      (2 TYPE, 1.0 KEY(enter), open + confirm, 23% autofocus)
#   -  4 quick_confirm_done    (0 TYPE, 1 step -> DONE with len(prev_actions)==1)
_SEARCH_V2_SCHEDULE: tuple[str, ...] = (
    ("explicit_search_bar",) * 30
    + ("explicit_dual_lookup",) * 26
    + ("implicit_display",) * 20
    + ("implicit_locate_open",) * 7
    + ("implicit_reserve",) * 13
    + ("quick_confirm_done",) * 4
)
assert len(_SEARCH_V2_SCHEDULE) == 100


class MdSearchTypeV2App(BaseWaitApp):
    """Multi-step web lookup/archive workflows targeting web_search_enter, span_end, and unseen_web."""

    family = "md_search_type_v2"
    pillar = "pillar2_web"

    def __init__(self, seed: int, theme: str = "cobalt_archive") -> None:
        t_key = theme if theme in V4_WEB_THEMES else V4_WEB_THEMES[seed % len(V4_WEB_THEMES)]
        super().__init__(seed, t_key)

        # Interleave schedule deterministically so even small smoke/val slices hit every sub_kind!
        slot = ((seed * 37) + (seed // 100)) % len(_SEARCH_V2_SCHEDULE)
        self.sub_kind = _SEARCH_V2_SCHEDULE[slot]
        self.domain = V4_DOMAINS[seed % len(V4_DOMAINS)]
        self.dmeta = V4_DOMAIN_META[self.domain]
        self.app_title = self.rng.choice(self.dmeta["app_titles"])
        self.bar_label = self.rng.choice(self.dmeta["bar_labels"])
        self.ep_code = f"{self.dmeta['code_prefix']}-{(self.seed * 6133) % 99991:05d}"
        self.show_sidebar = bool(self.rng.random() < 0.45)
        self.subtle_done = bool(self.rng.random() < 0.50)  # 50% subtle filtered confirmation, 50% inline banner

        short_pool = list(V4_SHORT_QUERIES_BY_DOMAIN[self.domain])
        title_pool = list(V4_TITLES_BY_DOMAIN[self.domain])
        contact_pool = list(V4_CONTACTS_AND_IDS)

        self.completed = False
        self.is_implicit_prompt = self.sub_kind in (
            "implicit_display",
            "implicit_locate_open",
            "implicit_reserve",
        )
        self.has_nearby_btn = False
        self.search_btn_label = self.rng.choice(["Lookup", "Filter", "Query", "Search"])
        self.stage = "search"  # "search" | "results" | "detail" | "done"
        self.search_val = ""
        self.sec_val = ""
        self.focused_id = ""  # "" | "search_inp" | "sec_inp"

        # Distractor sample rows / featured cards
        self.sample_titles = self.rng.sample(title_pool, 4)

        if self.sub_kind == "explicit_search_bar":
            # 70% short 1-2 word / 1-3 subword, 30% 2-3 word title
            self.query_shape = "short" if self.rng.random() < 0.70 else "title"
            self.query = self.rng.choice(short_pool if self.query_shape == "short" else title_pool)
            self.pre_focused = bool(self.rng.random() < 0.72)
            self.focused_id = "search_inp" if self.pre_focused else ""
            # ~70% visible nearby button even though prompt explicitly says "press Enter" / "hit Enter"!
            self.has_nearby_btn = bool(self.rng.random() < 0.70)
            self.placeholder = self.rng.choice(
                ["Keyword or record...", "Archive query...", "Title or term...", "Catalog lookup..."]
            )
            if self.pre_focused:
                self.instruction = self.rng.choice(
                    [
                        f"Search for '{self.query}' in the {self.app_title} and press Enter.",
                        f"Find '{self.query}' in the active {self.bar_label} and press Enter.",
                        f"Look up '{self.query}' and hit Enter.",
                        f"Search '{self.query}' and press Enter.",
                    ]
                )
            else:
                self.instruction = self.rng.choice(
                    [
                        f"Search for '{self.query}' in the {self.bar_label} and press Enter.",
                        f"Find '{self.query}' in the {self.app_title} and press Enter.",
                        f"Click the {self.bar_label}, look up '{self.query}', and hit Enter.",
                    ]
                )

        elif self.sub_kind == "explicit_dual_lookup":
            # Stage 1: search bar (q1 = short 100%) -> KEY(enter)
            # Stage 2: secondary input (q2 = 25% short, 20% title, 55% email/ID) -> KEY(enter) (78%) or CLICK(btn_apply) (22%)
            self.query_shape = "short"
            self.query = self.rng.choice(short_pool)
            r_sh = self.rng.random()
            if r_sh < 0.55:
                self.sec_shape = "contact_id"
                self.sec_query = self.rng.choice(contact_pool)
            elif r_sh < 0.75:
                self.sec_shape = "title"
                self.sec_query = self.rng.choice(title_pool)
            else:
                self.sec_shape = "short"
                self.sec_query = self.rng.choice([x for x in short_pool if x != self.query])
            self.pre_focused = bool(self.rng.random() < 0.46)
            self.focused_id = "search_inp" if self.pre_focused else ""
            self.has_nearby_btn = bool(self.rng.random() < 0.70)
            self.sec_enter_submit = bool(self.rng.random() < 0.78)
            self.sec_has_nearby_btn = bool(self.rng.random() < 0.65) if self.sec_enter_submit else True
            self.sec_label = self.dmeta["contact_label"] if self.sec_shape == "contact_id" else self.dmeta["sec_label"]
            self.apply_btn_label = self.rng.choice(["Apply Filter", "Save Tag", "Log Entry"])
            self.placeholder = "Primary lookup term..."
            if self.sec_enter_submit:
                self.instruction = self.rng.choice(
                    [
                        f"Search for '{self.query}' and press Enter, then enter '{self.sec_query}' in {self.sec_label} and press Enter.",
                        f"Find '{self.query}' with Enter, then type '{self.sec_query}' into {self.sec_label} and hit Enter.",
                    ]
                )
            else:
                self.instruction = (
                    f"Search for '{self.query}' and press Enter, then type '{self.sec_query}' "
                    f"into {self.sec_label} and click {self.apply_btn_label}."
                )

        elif self.sub_kind == "implicit_display":
            # Implicit goal: ZERO "type"/"enter"/"search"/"filter" verb!
            # 62% short 1-2 word / 1-3 subword, 38% 2-3 word title
            self.query_shape = "short" if self.rng.random() < 0.62 else "title"
            self.query = self.rng.choice(short_pool if self.query_shape == "short" else title_pool)
            self.pre_focused = bool(self.rng.random() < 0.36)
            self.focused_id = "search_inp" if self.pre_focused else ""
            self.has_nearby_btn = False  # buttonless -> post-TYPE is unambiguously KEY(enter)
            self.placeholder = f"{self.bar_label}..."
            self.instruction = self.rng.choice(
                [
                    f"Show entries for '{self.query}' in the {self.app_title}.",
                    f"Bring up '{self.query}' in the {self.app_title}.",
                    f"Display records matching '{self.query}' in the {self.app_title}.",
                    f"Pull up '{self.query}' in the {self.app_title}.",
                ]
            )

        elif self.sub_kind == "implicit_locate_open":
            # Implicit goal: locate a 2-3 word title (absent from featured home cards!) -> Enter -> click result row -> DONE
            self.query_shape = "title"
            self.query = self.rng.choice(title_pool)
            others = [t for t in title_pool if t != self.query]
            self.featured = self.rng.sample(others, 3)
            self.pre_focused = bool(self.rng.random() < 0.33)
            self.focused_id = "search_inp" if self.pre_focused else ""
            self.has_nearby_btn = False  # buttonless -> post-TYPE is KEY(enter)
            self.placeholder = f"{self.bar_label}..."
            self.instruction = self.rng.choice(
                [
                    f"Locate '{self.query}' in the {self.app_title} and open its record.",
                    f"Pull up '{self.query}' in the {self.app_title} and view its file.",
                    f"Bring up '{self.query}' in the {self.app_title} and inspect its profile.",
                ]
            )

        elif self.sub_kind == "implicit_reserve":
            # Implicit 2-input workflow (ZERO "type"/"enter"/"search"/"filter" verb; ZERO shopping cart/Northstar!)
            # Stage 1: Locate item (absent from featured cards!) -> TYPE(title) -> KEY(enter) (75%) or CLICK(btn_lookup) (25%)
            # Stage 2: CLICK(open_result) -> opens detail/reservation card -> TYPE(email/ID) -> CLICK(confirm) (70%) or KEY(enter) (30%) -> DONE
            self.query_shape = "title"
            self.query = self.rng.choice(title_pool)
            others = [t for t in title_pool if t != self.query]
            self.featured = self.rng.sample(others, 3)
            self.sec_shape = "contact_id"
            self.sec_query = self.rng.choice(contact_pool)
            self.pre_focused = bool(self.rng.random() < 0.25)
            self.focused_id = "search_inp" if self.pre_focused else ""
            self.stage1_use_btn = bool(self.rng.random() < 0.25)
            self.has_nearby_btn = self.stage1_use_btn
            self.stage2_autofocus_on_open = bool(self.rng.random() < 0.70)
            self.stage2_use_enter = bool(self.rng.random() < 0.30)
            self.sec_label = self.dmeta["contact_label"]
            self.confirm_btn_label = self.dmeta["confirm_btn"]
            self.placeholder = f"{self.bar_label}..."
            verb = self.dmeta["implicit_reserve_verb"]
            self.instruction = self.rng.choice(
                [
                    f"{verb} '{self.query}' in the {self.app_title} and confirm with '{self.sec_query}'.",
                    f"Locate '{self.query}' in the {self.app_title} and confirm under '{self.sec_query}'.",
                    f"{verb} '{self.query}' from the {self.app_title} with '{self.sec_query}'.",
                ]
            )

        else:  # quick_confirm_done (1 step -> DONE so len(prev_actions) == 1 is well covered!)
            self.quick_mode = "enter" if (self.seed % 2 == 0) else "click"
            self.query_shape = "short"
            self.query = self.rng.choice(short_pool if self.quick_mode == "enter" else title_pool)
            self.search_val = self.query
            self.focused_id = "search_inp" if self.quick_mode == "enter" else ""
            self.has_nearby_btn = self.quick_mode == "click"
            self.confirm_btn_label = self.dmeta["confirm_btn"]
            if self.quick_mode == "enter":
                self.instruction = f"Press Enter to run the prepared lookup for '{self.query}'."
            else:
                self.instruction = f"Click '{self.confirm_btn_label}' to finalize '{self.query}'."

        if self.is_implicit_prompt:
            assert not _IMPLICIT_FORBIDDEN_VERB_RE.search(
                self.instruction
            ), f"Implicit prompt leaked explicit verb: {self.instruction!r}"

    def _result_rows_html(self, *, matched_query: str, clickable_open: bool = False) -> str:
        esc = html_lib.escape
        if clickable_open:
            rows = [
                f"<div class='v4-res-row clickable' data-uid='res_open_0'>"
                f"<div><div style='font-weight:900;font-size:15px;'>{esc(matched_query)}</div>"
                f"<div style='font-size:12px;color:var(--muted);'>{esc(self.app_title)} &middot; Ref {self.ep_code}</div></div>"
                f"<button class='v4-btn primary' data-uid='res_open_0'>{esc(self.dmeta['open_verb'])}</button>"
                f"</div>"
            ]
            for idx, extra in enumerate(self.sample_titles[:2], start=1):
                if extra == matched_query:
                    continue
                rows.append(
                    f"<div class='v4-res-row'>"
                    f"<div><div style='font-weight:700;font-size:14px;'>{esc(extra)}</div>"
                    f"<div style='font-size:12px;color:var(--muted);'>Related record #{idx + 1}</div></div>"
                    f"<span class='v4-pill'>ARCHIVED</span></div>"
                )
            return "".join(rows)

        # Filtered read-only results after Enter
        items = [matched_query] + [t for t in self.sample_titles if t != matched_query][:2]
        rows = []
        for idx, name in enumerate(items):
            cls = " matched" if (self.completed and idx == 0) else ""
            pill_cls = " ok" if self.completed else ""
            pill_txt = "MATCHED" if self.completed else "INDEXED"
            rows.append(
                f"<div class='v4-res-row{cls}'>"
                f"<div><div style='font-weight:800;font-size:14px;'>{esc(name)}</div>"
                f"<div style='font-size:12px;color:var(--muted);'>Entry #{idx + 1:02d} &middot; {self.ep_code}</div></div>"
                f"<span class='v4-pill{pill_cls}'>{pill_txt}</span></div>"
            )
        return "".join(rows)

    def _done_status_html(self, headline: str, detail: str) -> str:
        esc = html_lib.escape
        if self.subtle_done:
            return (
                f"<div class='v4-subtle-bar'>"
                f"<span>{esc(headline)} &mdash; <span style='font-weight:600;color:var(--muted);'>{esc(detail)}</span></span>"
                f"<span class='v4-pill ok'>COMPLETE</span></div>"
            )
        return (
            f"<div class='v4-inline-banner'>"
            f"<span>{esc(headline)}</span>"
            f"<span class='sub'>{esc(detail)}</span></div>"
        )

    def render_html(self) -> str:
        esc = html_lib.escape
        sidebar = self.dmeta["sidebar"] if self.show_sidebar else None
        script_js = ""
        if self.focused_id and not self.completed:
            script_js = (
                f"const el = document.getElementById('{self.focused_id}');"
                f"if (el) {{ el.focus(); el.setSelectionRange(el.value.length, el.value.length); }}"
            )

        if self.sub_kind in ("explicit_search_bar", "implicit_display"):
            btn_html = (
                f"<button class='v4-btn primary' data-uid='btn_search'>{esc(self.search_btn_label)}</button>"
                if self.has_nearby_btn
                else "<span class='v4-kbd'>Enter &crarr;</span>"
            )
            status_html = (
                self._done_status_html(
                    f"Showing matches for '{self.query}'",
                    f"3 records loaded ({self.ep_code})",
                )
                if self.completed
                else ""
            )
            rows_html = (
                self._result_rows_html(matched_query=self.query, clickable_open=False)
                if self.completed
                else "".join(
                    f"<div class='v4-res-row'>"
                    f"<span style='font-weight:700;'>{esc(t)}</span>"
                    f"<span class='v4-pill'>CATALOGED</span></div>"
                    for t in self.sample_titles[:3]
                )
            )
            body = f"""
            <div class="v4-card v4-col">
              <div class="v4-row" style="justify-content:space-between;">
                <h2 style="font-size:18px;font-weight:900;">{esc(self.app_title)}</h2>
                <span class="v4-pill{' ok' if self.completed else ''}">{'FILTERED' if self.completed else 'INDEX READY'}</span>
              </div>
              <div class="v4-field">
                <label for="search_inp">{esc(self.bar_label)}</label>
                <div class="v4-row">
                  <input id="search_inp" data-uid="search_inp" class="v4-input" type="text"
                         value="{esc(self.search_val)}" placeholder="{esc(self.placeholder)}" autocomplete="off" />
                  {btn_html}
                </div>
              </div>
              {status_html}
              <div class="v4-col" style="gap:8px;">{rows_html}</div>
            </div>
            """
            return _wrap_v4_web(
                self.theme,
                f"{self.app_title} · {self.ep_code}",
                "Directory",
                body,
                sidebar_items=sidebar,
                active_nav=0,
                script_js=script_js,
            )

        if self.sub_kind == "explicit_dual_lookup":
            btn1_html = (
                f"<button class='v4-btn primary' data-uid='btn_search'>{esc(self.search_btn_label)}</button>"
                if self.has_nearby_btn
                else "<span class='v4-kbd'>Enter &crarr;</span>"
            )
            stage2_block = ""
            if self.stage in ("detail", "done"):
                btn2_html = (
                    f"<button class='v4-btn primary' data-uid='btn_apply'>{esc(self.apply_btn_label)}</button>"
                    if self.sec_has_nearby_btn
                    else "<span class='v4-kbd'>Enter &crarr;</span>"
                )
                stage2_block = f"""
                <div class="v4-subtle-bar">
                  <span>Primary query matched: <b>{esc(self.query)}</b></span>
                  <span class="v4-pill ok">STEP 1 OK</span>
                </div>
                <div class="v4-field">
                  <label for="sec_inp">{esc(self.sec_label)}</label>
                  <div class="v4-row">
                    <input id="sec_inp" data-uid="sec_inp" class="v4-input" type="text"
                           value="{esc(self.sec_val)}" placeholder="{esc(self.sec_label)}..." autocomplete="off" />
                    {btn2_html}
                  </div>
                </div>
                """
            else:
                stage2_block = (
                    "<div class='v4-col' style='gap:7px;'>"
                    + "".join(
                        f"<div class='v4-res-row'><span style='font-weight:700;'>{esc(t)}</span>"
                        f"<span class='v4-pill'>LISTED</span></div>"
                        for t in self.sample_titles[:2]
                    )
                    + "</div>"
                )
            done_html = (
                self._done_status_html(
                    f"Record updated for '{self.query}'",
                    f"{self.sec_label}: {self.sec_query}",
                )
                if self.completed
                else ""
            )
            body = f"""
            <div class="v4-card v4-col">
              <div class="v4-row" style="justify-content:space-between;">
                <h2 style="font-size:18px;font-weight:900;">{esc(self.app_title)}</h2>
                <span class="v4-pill{' ok' if self.completed else ''}">{'SAVED' if self.completed else 'LOOKUP'}</span>
              </div>
              <div class="v4-field">
                <label for="search_inp">{esc(self.bar_label)}</label>
                <div class="v4-row">
                  <input id="search_inp" data-uid="search_inp" class="v4-input" type="text"
                         value="{esc(self.search_val)}" placeholder="{esc(self.placeholder)}" autocomplete="off" />
                  {btn1_html}
                </div>
              </div>
              {stage2_block}
              {done_html}
            </div>
            """
            return _wrap_v4_web(
                self.theme,
                f"{self.app_title} · {self.ep_code}",
                "Two-Step Lookup",
                body,
                sidebar_items=sidebar,
                active_nav=1,
                script_js=script_js,
            )

        if self.sub_kind in ("implicit_locate_open", "implicit_reserve"):
            if self.stage == "search":
                btn_html = (
                    f"<button class='v4-btn primary' data-uid='btn_search'>{esc(self.search_btn_label)}</button>"
                    if self.has_nearby_btn
                    else "<span class='v4-kbd'>Enter &crarr;</span>"
                )
                cards_html = "".join(
                    f"<div class='v4-item-card'>"
                    f"<span class='v4-pill' style='align-self:flex-start;'>FEATURED</span>"
                    f"<div style='font-size:15px;font-weight:900;'>{esc(name)}</div>"
                    f"<div style='font-size:12px;color:var(--muted);'>{esc(self.app_title)}</div>"
                    f"</div>"
                    for name in self.featured
                )
                body = f"""
                <div class="v4-card v4-col">
                  <div class="v4-row" style="justify-content:space-between;">
                    <h2 style="font-size:18px;font-weight:900;">{esc(self.app_title)}</h2>
                    <span class="v4-pill">Archive Home</span>
                  </div>
                  <div class="v4-field">
                    <label for="search_inp">{esc(self.bar_label)}</label>
                    <div class="v4-row">
                      <input id="search_inp" data-uid="search_inp" class="v4-input" type="text"
                             value="{esc(self.search_val)}" placeholder="{esc(self.placeholder)}" autocomplete="off" />
                      {btn_html}
                    </div>
                  </div>
                </div>
                <div style="font-size:13px;font-weight:800;color:var(--muted);">Highlighted Entries</div>
                <div class="v4-grid-3">{cards_html}</div>
                """
                return _wrap_v4_web(
                    self.theme,
                    f"{self.app_title} · {self.ep_code}",
                    "Archive",
                    body,
                    sidebar_items=sidebar,
                    active_nav=0,
                    script_js=script_js,
                )

            if self.stage == "results":
                btn_html = (
                    f"<button class='v4-btn primary' data-uid='btn_search'>{esc(self.search_btn_label)}</button>"
                    if self.has_nearby_btn
                    else "<span class='v4-kbd'>Enter &crarr;</span>"
                )
                body = f"""
                <div class="v4-card v4-col">
                  <div class="v4-row">
                    <input id="search_inp" data-uid="search_inp" class="v4-input" type="text"
                           value="{esc(self.search_val)}" placeholder="{esc(self.placeholder)}" autocomplete="off" />
                    {btn_html}
                  </div>
                  <div style="font-size:13px;font-weight:800;color:var(--muted);">
                    Matching entries for "{esc(self.search_val)}"
                  </div>
                  <div class="v4-col" style="gap:9px;">
                    {self._result_rows_html(matched_query=self.query, clickable_open=True)}
                  </div>
                </div>
                """
                return _wrap_v4_web(
                    self.theme,
                    f"{self.app_title} · {self.ep_code}",
                    "Matches",
                    body,
                    sidebar_items=sidebar,
                    active_nav=1,
                )

            # Detail / confirmation view (for implicit_locate_open DONE or implicit_reserve stage 2 / DONE)
            if self.sub_kind == "implicit_locate_open":
                done_html = self._done_status_html(
                    f"Record opened: {self.query}",
                    f"Dossier {self.ep_code} active",
                )
                body = f"""
                <div class="v4-card v4-col" style="gap:14px;">
                  <div class="v4-row" style="justify-content:space-between;">
                    <span class="v4-pill ok">RECORD VIEW</span>
                    <span class="v4-pill">{self.ep_code}</span>
                  </div>
                  <h2 style="font-size:21px;font-weight:900;">{esc(self.query)}</h2>
                  <p style="color:var(--muted);line-height:1.45;">
                    Full specification and archival history loaded from {esc(self.app_title)}.
                    Status verified current in registry batch {self.ep_code}.
                  </p>
                  {done_html}
                </div>
                """
                return _wrap_v4_web(
                    self.theme,
                    f"{self.app_title} · {self.ep_code}",
                    "Record",
                    body,
                    sidebar_items=sidebar,
                    active_nav=2,
                )

            # implicit_reserve detail/confirm card
            confirm_ctrl = (
                "<span class='v4-kbd'>Enter &crarr;</span>"
                if self.stage2_use_enter
                else f"<button class='v4-btn primary' data-uid='btn_confirm'>{esc(self.confirm_btn_label)}</button>"
            )
            done_html = (
                self._done_status_html(
                    f"Confirmed: {self.query}",
                    f"Recorded under {self.sec_query} ({self.ep_code})",
                )
                if self.completed
                else ""
            )
            body = f"""
            <div class="v4-card v4-col" style="gap:14px;max-width:660px;">
              <div class="v4-row" style="justify-content:space-between;">
                <span class="v4-pill">{esc(self.app_title)}</span>
                <span class="v4-pill{' ok' if self.completed else ''}">{'CONFIRMED' if self.completed else 'SELECTED'}</span>
              </div>
              <h2 style="font-size:20px;font-weight:900;">{esc(self.query)}</h2>
              <p style="color:var(--muted);">Complete contact details below to record this entry ({self.ep_code}).</p>
              <div class="v4-field">
                <label for="sec_inp">{esc(self.sec_label)}</label>
                <div class="v4-row">
                  <input id="sec_inp" data-uid="sec_inp" class="v4-input" type="text"
                         value="{esc(self.sec_val)}" placeholder="Contact email or ID..." autocomplete="off" />
                  {confirm_ctrl}
                </div>
              </div>
              {done_html}
            </div>
            """
            return _wrap_v4_web(
                self.theme,
                f"{self.app_title} · {self.ep_code}",
                "Confirmation",
                body,
                sidebar_items=sidebar,
                active_nav=2,
                script_js=script_js,
            )

        # quick_confirm_done (1 step -> DONE so len(prev_actions) == 1!)
        if self.quick_mode == "enter":
            done_html = (
                self._done_status_html(
                    f"Filtered results ready for '{self.query}'",
                    f"4 entries matched ({self.ep_code})",
                )
                if self.completed
                else ""
            )
            body = f"""
            <div class="v4-card v4-col">
              <div class="v4-row" style="justify-content:space-between;">
                <h2 style="font-size:18px;font-weight:900;">{esc(self.app_title)}</h2>
                <span class="v4-kbd">Enter &crarr;</span>
              </div>
              <div class="v4-field">
                <label for="search_inp">{esc(self.bar_label)}</label>
                <input id="search_inp" data-uid="search_inp" class="v4-input" type="text"
                       value="{esc(self.search_val)}" placeholder="Lookup term..." autocomplete="off" />
              </div>
              {done_html}
              <div class="v4-col" style="gap:8px;">
                {self._result_rows_html(matched_query=self.query, clickable_open=False)}
              </div>
            </div>
            """
        else:
            done_html = (
                self._done_status_html(
                    f"Finalized: {self.query}",
                    f"Entry logged under {self.ep_code}",
                )
                if self.completed
                else ""
            )
            body = f"""
            <div class="v4-card v4-col" style="gap:14px;max-width:620px;">
              <div class="v4-row" style="justify-content:space-between;">
                <span class="v4-pill">{esc(self.app_title)}</span>
                <span class="v4-pill{' ok' if self.completed else ''}">{'FINALIZED' if self.completed else 'READY'}</span>
              </div>
              <h2 style="font-size:20px;font-weight:900;">{esc(self.query)}</h2>
              <p style="color:var(--muted);">Details pre-verified for batch {self.ep_code}.</p>
              <div class="v4-row">
                <button class="v4-btn primary" data-uid="btn_confirm">{esc(self.confirm_btn_label)}</button>
              </div>
              {done_html}
            </div>
            """
        return _wrap_v4_web(
            self.theme,
            f"{self.app_title} · {self.ep_code}",
            "Quick Action",
            body,
            sidebar_items=sidebar,
            active_nav=0,
            script_js=script_js,
        )

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.completed:
            return _done_step()

        if self.sub_kind in ("explicit_search_bar", "implicit_display"):
            if self.search_val != self.query:
                if self.focused_id != "search_inp":
                    act, val = _sample_click(self.rng, "search_inp", dom_boxes)
                    return act, [val], True, f"{self.sub_kind}_focus"
                act, val = _make_type(self.instruction, self.query, span_computer, mode_id="type_query")
                st = f"{self.sub_kind}_type_{'af' if self.pre_focused else 'pc'}_{self.query_shape}"
                return act, [val], False, st
            return _key_step("enter", f"{self.sub_kind}_post_type_enter{'_with_btn' if self.has_nearby_btn else ''}")

        if self.sub_kind == "explicit_dual_lookup":
            if self.stage == "search":
                if self.search_val != self.query:
                    if self.focused_id != "search_inp":
                        act, val = _sample_click(self.rng, "search_inp", dom_boxes)
                        return act, [val], True, "dual_focus_primary"
                    act, val = _make_type(self.instruction, self.query, span_computer, mode_id="type_primary")
                    st = f"dual_type1_{'af' if self.pre_focused else 'pc'}_{self.query_shape}"
                    return act, [val], False, st
                return _key_step("enter", f"dual_post_type_enter1{'_with_btn' if self.has_nearby_btn else ''}")
            # stage == "detail"
            if self.sec_val != self.sec_query:
                if self.focused_id != "sec_inp":
                    act, val = _sample_click(self.rng, "sec_inp", dom_boxes)
                    return act, [val], True, "dual_focus_secondary"
                act, val = _make_type(self.instruction, self.sec_query, span_computer, mode_id="type_secondary")
                return act, [val], False, f"dual_type2_pc_{self.sec_shape}"
            if self.sec_enter_submit:
                return _key_step("enter", f"dual_post_type_enter2{'_with_btn' if self.sec_has_nearby_btn else ''}")
            act, val = _sample_click(self.rng, "btn_apply", dom_boxes)
            return act, [val], False, "dual_click_apply"

        if self.sub_kind == "implicit_locate_open":
            if self.stage == "search":
                if self.search_val != self.query:
                    if self.focused_id != "search_inp":
                        act, val = _sample_click(self.rng, "search_inp", dom_boxes)
                        return act, [val], True, "impl_open_focus"
                    act, val = _make_type(self.instruction, self.query, span_computer, mode_id="type_impl_open")
                    st = f"impl_open_type_{'af' if self.pre_focused else 'pc'}_{self.query_shape}"
                    return act, [val], False, st
                return _key_step("enter", "impl_open_post_type_enter")
            act, val = _sample_click(self.rng, "res_open_0", dom_boxes)
            return act, [val], False, "impl_open_click_result"

        if self.sub_kind == "implicit_reserve":
            if self.stage == "search":
                if self.search_val != self.query:
                    if self.focused_id != "search_inp":
                        act, val = _sample_click(self.rng, "search_inp", dom_boxes)
                        return act, [val], True, "impl_res_focus_search"
                    act, val = _make_type(self.instruction, self.query, span_computer, mode_id="type_impl_item")
                    st = f"impl_res_type1_{'af' if self.pre_focused else 'pc'}_{self.query_shape}"
                    return act, [val], False, st
                if self.stage1_use_btn:
                    act, val = _sample_click(self.rng, "btn_search", dom_boxes)
                    return act, [val], False, "impl_res_click_search"
                return _key_step("enter", "impl_res_post_type_enter1")
            if self.stage == "results":
                act, val = _sample_click(self.rng, "res_open_0", dom_boxes)
                return act, [val], False, "impl_res_click_result"
            # stage == "detail"
            if self.sec_val != self.sec_query:
                if self.focused_id != "sec_inp":
                    act, val = _sample_click(self.rng, "sec_inp", dom_boxes)
                    return act, [val], True, "impl_res_focus_contact"
                act, val = _make_type(self.instruction, self.sec_query, span_computer, mode_id="type_impl_contact")
                return act, [val], False, f"impl_res_type2_pc_{self.sec_shape}"
            if self.stage2_use_enter:
                return _key_step("enter", "impl_res_post_type_enter2")
            act, val = _sample_click(self.rng, "btn_confirm", dom_boxes)
            return act, [val], False, "impl_res_click_confirm"

        # quick_confirm_done
        if self.quick_mode == "enter":
            return _key_step("enter", "quick_confirm_enter")
        act, val = _sample_click(self.rng, "btn_confirm", dom_boxes)
        return act, [val], False, "quick_confirm_click"

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return

        if self.sub_kind in ("explicit_search_bar", "implicit_display"):
            if action.type == "click" and hit_uid == "search_inp":
                self.focused_id = "search_inp"
            elif action.type == "type" and self.focused_id == "search_inp":
                self.search_val = action.text or self.query
            elif action.type == "key" and action.key == "enter" and self.search_val == self.query:
                self.completed = True
                self.stage = "done"
            return

        if self.sub_kind == "explicit_dual_lookup":
            if self.stage == "search":
                if action.type == "click" and hit_uid == "search_inp":
                    self.focused_id = "search_inp"
                elif action.type == "type" and self.focused_id == "search_inp":
                    self.search_val = action.text or self.query
                elif action.type == "key" and action.key == "enter" and self.search_val == self.query:
                    self.stage = "detail"
                    self.focused_id = ""
            elif self.stage == "detail":
                if action.type == "click" and hit_uid == "sec_inp":
                    self.focused_id = "sec_inp"
                elif action.type == "type" and self.focused_id == "sec_inp":
                    self.sec_val = action.text or self.sec_query
                elif self.sec_val == self.sec_query and (
                    (self.sec_enter_submit and action.type == "key" and action.key == "enter")
                    or (not self.sec_enter_submit and action.type == "click" and hit_uid == "btn_apply")
                ):
                    self.completed = True
                    self.stage = "done"
            return

        if self.sub_kind == "implicit_locate_open":
            if self.stage == "search":
                if action.type == "click" and hit_uid == "search_inp":
                    self.focused_id = "search_inp"
                elif action.type == "type" and self.focused_id == "search_inp":
                    self.search_val = action.text or self.query
                elif action.type == "key" and action.key == "enter" and self.search_val == self.query:
                    self.stage = "results"
                    self.focused_id = ""
            elif self.stage == "results":
                if action.type == "click" and hit_uid == "res_open_0":
                    self.stage = "detail"
                    self.completed = True
            return

        if self.sub_kind == "implicit_reserve":
            if self.stage == "search":
                if action.type == "click" and hit_uid == "search_inp":
                    self.focused_id = "search_inp"
                elif action.type == "type" and self.focused_id == "search_inp":
                    self.search_val = action.text or self.query
                elif self.search_val == self.query and (
                    (self.stage1_use_btn and action.type == "click" and hit_uid == "btn_search")
                    or (not self.stage1_use_btn and action.type == "key" and action.key == "enter")
                ):
                    self.stage = "results"
                    self.focused_id = ""
            elif self.stage == "results":
                if action.type == "click" and hit_uid == "res_open_0":
                    self.stage = "detail"
                    self.focused_id = "sec_inp" if self.stage2_autofocus_on_open else ""
            elif self.stage == "detail":
                if action.type == "click" and hit_uid == "sec_inp":
                    self.focused_id = "sec_inp"
                elif action.type == "type" and self.focused_id == "sec_inp":
                    self.sec_val = action.text or self.sec_query
                elif self.sec_val == self.sec_query and (
                    (self.stage2_use_enter and action.type == "key" and action.key == "enter")
                    or (not self.stage2_use_enter and action.type == "click" and hit_uid == "btn_confirm")
                ):
                    self.completed = True
                    self.stage = "done"
            return

        # quick_confirm_done
        if self.quick_mode == "enter" and action.type == "key" and action.key == "enter":
            self.completed = True
            self.stage = "done"
        elif self.quick_mode == "click" and action.type == "click" and hit_uid == "btn_confirm":
            self.completed = True
            self.stage = "done"


# ===========================================================================
# Family 3: MdSingleKeyV2App (Pillar 2 — Unambiguous Tab-only & Backspace-only, ZERO "Enter"!)
# ===========================================================================
class MdSingleKeyV2App(BaseWaitApp):
    """Strictly unambiguous single-key Tab-only and Backspace-only workflows (ZERO 'Enter' in prompt/HTML!)."""

    family = "md_single_key_v2"
    pillar = "pillar2_web"

    def __init__(self, seed: int, theme: str = "cobalt_archive") -> None:
        t_key = theme if theme in V4_WEB_THEMES else V4_WEB_THEMES[seed % len(V4_WEB_THEMES)]
        super().__init__(seed, t_key)

        # Exact 50/50 split between Tab-only and Backspace-only!
        self.sub_kind = "tab_focus_only" if (seed % 2 == 0) else "backspace_trim_only"
        self.domain = V4_DOMAINS[(seed // 2) % len(V4_DOMAINS)]
        self.dmeta = V4_DOMAIN_META[self.domain]
        self.app_title = self.rng.choice(self.dmeta["app_titles"])
        self.ep_code = f"KEY-{(self.seed * 5381) % 99991:05d}"
        self.show_sidebar = bool(self.rng.random() < 0.40)
        self.completed = False
        self.has_followup_click = ((seed // 2) % 8 == 0)

        if self.sub_kind == "tab_focus_only":
            # 6 native <input> fields in a clean 2x3 grid; focus advances strictly via KEY(tab)
            self.field_labels = self.rng.sample(list(V4_TAB_FIELD_LABELS), 6)
            self.n_tabs = self.rng.choices([1, 2, 3, 4, 5], weights=[0.10, 0.18, 0.25, 0.27, 0.20], k=1)[0]
            self.start_idx = 0
            self.target_idx = self.start_idx + self.n_tabs
            self.target_label = self.field_labels[self.target_idx]
            self.pre_focused = ((seed // 2) % 9 != 1)
            self.focus_idx = self.start_idx if self.pre_focused else -1
            # Zero empty-field visual shortcut: either ALL 6 fields are pre-filled or ALL 6 are empty!
            all_prefilled = bool(self.rng.random() < 0.50)
            self.field_values = [
                f"SLOT-{100 + (seed + idx * 17) % 899}" if all_prefilled else ""
                for idx in range(len(self.field_labels))
            ]
            self.followup_btn_label = self.rng.choice(["Lock Field", "Verify Slot", "Confirm Focus"])
            if self.has_followup_click:
                if self.pre_focused:
                    self.instruction = self.rng.choice(
                        [
                            f"Press Tab to move focus to {self.target_label}, then click '{self.followup_btn_label}'.",
                            f"Use the Tab key to reach {self.target_label} and click '{self.followup_btn_label}'.",
                        ]
                    )
                else:
                    self.instruction = (
                        f"Click {self.field_labels[0]}, press Tab until {self.target_label} is focused, "
                        f"then click '{self.followup_btn_label}'."
                    )
            else:
                if self.pre_focused:
                    self.instruction = self.rng.choice(
                        [
                            f"Press Tab to move focus to the {self.target_label} field.",
                            f"Use the Tab key to advance focus to {self.target_label}.",
                            f"Step across the form with Tab until {self.target_label} is focused.",
                        ]
                    )
                else:
                    self.instruction = (
                        f"Click {self.field_labels[0]} and use Tab to move focus to {self.target_label}."
                    )

        else:  # backspace_trim_only
            self.target_text = self.rng.choice(V4_BACKSPACE_TARGETS)
            self.n_backspaces = self.rng.choices([1, 2, 3, 4, 5], weights=[0.10, 0.18, 0.25, 0.27, 0.20], k=1)[0]
            self.stray_suffix = self.rng.choice(V4_BACKSPACE_SUFFIXES[self.n_backspaces])
            self.current_text = self.target_text + self.stray_suffix
            self.field_label = self.rng.choice(V4_TAB_FIELD_LABELS)
            self.pre_focused = ((seed // 2) % 9 != 1)
            self.focused = self.pre_focused
            self.followup_btn_label = self.rng.choice(["Save Value", "Confirm Code", "Lock Entry"])
            if self.has_followup_click:
                self.instruction = self.rng.choice(
                    [
                        f"Trim the stray trailing characters in {self.field_label} to '{self.target_text}' with Backspace, then click '{self.followup_btn_label}'.",
                        f"Erase the extra trailing text in {self.field_label} back to '{self.target_text}' using Backspace and click '{self.followup_btn_label}'.",
                    ]
                )
            else:
                self.instruction = self.rng.choice(
                    [
                        f"Remove the extra trailing characters in {self.field_label} to leave '{self.target_text}' using Backspace.",
                        f"Trim {self.field_label} back to '{self.target_text}' with the Backspace key.",
                        f"Use Backspace to erase the stray suffix in {self.field_label} until it reads '{self.target_text}'.",
                    ]
                )

        assert not _ENTER_WORD_RE.search(self.instruction), f"Forbidden 'enter' in single_key_v2 prompt: {self.instruction!r}"

    def render_html(self) -> str:
        esc = html_lib.escape
        sidebar = self.dmeta["sidebar"] if self.show_sidebar else None
        script_js = ""

        if self.sub_kind == "tab_focus_only":
            if 0 <= self.focus_idx < len(self.field_labels):
                script_js = f"const el = document.getElementById('sk_tab_{self.focus_idx}'); if (el) el.focus();"
            fields_html: list[str] = []
            for idx, lbl in enumerate(self.field_labels):
                # Only field 0 gets data-uid for initial focus click; subsequent steps are strictly KEY(tab)!
                uid_attr = " data-uid='sk_tab_0'" if idx == 0 else ""
                fields_html.append(
                    f"<div class='v4-field'>"
                    f"<label for='sk_tab_{idx}'>{esc(lbl)}</label>"
                    f"<input id='sk_tab_{idx}'{uid_attr} class='v4-input' type='text' "
                    f"value='{esc(self.field_values[idx])}' placeholder='Slot value...' autocomplete='off' />"
                    f"</div>"
                )
            btn_html = ""
            if self.has_followup_click:
                at_target = self.focus_idx == self.target_idx
                btn_cls = "v4-btn primary" if at_target else "v4-btn muted-btn"
                btn_html = (
                    f"<div class='v4-row' style='justify-content:flex-end;margin-top:4px;'>"
                    f"<button class='{btn_cls}' data-uid='btn_sk_confirm'>{esc(self.followup_btn_label)}</button>"
                    f"</div>"
                )
            banner_html = ""
            if self.completed:
                banner_html = (
                    f"<div class='v4-inline-banner'>"
                    f"<span>FOCUS VERIFIED: {esc(self.target_label.upper())}</span>"
                    f"<span class='sub'>{self.ep_code}</span></div>"
                )
            body = f"""
            <div class="v4-card v4-col" style="gap:14px;">
              <div class="v4-row" style="justify-content:space-between;">
                <h2 style="font-size:18px;font-weight:900;">{esc(self.app_title)} &middot; Field Grid</h2>
                <span class="v4-kbd">Tab &rarr;</span>
              </div>
              <div class="v4-grid-2">{''.join(fields_html)}</div>
              {btn_html}
              {banner_html}
            </div>
            """
            html = _wrap_v4_web(
                self.theme,
                f"{self.app_title} · {self.ep_code}",
                "Tab Navigation",
                body,
                sidebar_items=sidebar,
                active_nav=1,
                script_js=script_js,
            )
            assert not _ENTER_WORD_RE.search(html), f"Forbidden 'enter' in tab_focus_only HTML ({self.ep_code})"
            return html

        # backspace_trim_only
        if self.focused and not self.completed:
            script_js = (
                "const el = document.getElementById('sk_bs_inp');"
                "if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }"
            )
        btn_html = ""
        if self.has_followup_click:
            trimmed = self.current_text == self.target_text
            btn_cls = "v4-btn primary" if trimmed else "v4-btn muted-btn"
            btn_html = (
                f"<div class='v4-row' style='justify-content:flex-end;margin-top:4px;'>"
                f"<button class='{btn_cls}' data-uid='btn_sk_confirm'>{esc(self.followup_btn_label)}</button>"
                f"</div>"
            )
        banner_html = ""
        if self.completed:
            banner_html = (
                f"<div class='v4-inline-banner'>"
                f"<span>VALUE CLEANED</span>"
                f"<span class='sub'>{esc(self.field_label)}: {esc(self.current_text)}</span></div>"
            )
        body = f"""
        <div class="v4-card v4-col" style="gap:14px;max-width:620px;">
          <div class="v4-row" style="justify-content:space-between;">
            <h2 style="font-size:18px;font-weight:900;">{esc(self.app_title)} &middot; Text Cleanup</h2>
            <span class="v4-kbd">Backspace &larr;</span>
          </div>
          <div class="v4-field">
            <label for="sk_bs_inp">{esc(self.field_label)}</label>
            <input id="sk_bs_inp" data-uid="sk_bs_inp" class="v4-input" type="text"
                   value="{esc(self.current_text)}" placeholder="Clean value..." autocomplete="off" />
          </div>
          <div style="font-size:12px;color:var(--muted);">
            Target format: <b>{esc(self.target_text)}</b> &middot; Record {self.ep_code}
          </div>
          {btn_html}
          {banner_html}
        </div>
        """
        html = _wrap_v4_web(
            self.theme,
            f"{self.app_title} · {self.ep_code}",
            "Backspace Trim",
            body,
            sidebar_items=sidebar,
            active_nav=2,
            script_js=script_js,
        )
        assert not _ENTER_WORD_RE.search(html), f"Forbidden 'enter' in backspace_trim_only HTML ({self.ep_code})"
        return html

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.completed:
            return _done_step()

        if self.sub_kind == "tab_focus_only":
            if self.focus_idx < 0:
                act, val = _sample_click(self.rng, "sk_tab_0", dom_boxes)
                return act, [val], True, "sk_tab_focus_first"
            if self.focus_idx < self.target_idx:
                return _key_step("tab", "sk_tab_advance")
            act, val = _sample_click(self.rng, "btn_sk_confirm", dom_boxes)
            return act, [val], False, "sk_tab_followup_click"

        # backspace_trim_only
        if not self.focused:
            act, val = _sample_click(self.rng, "sk_bs_inp", dom_boxes)
            return act, [val], True, "sk_bs_focus"
        if len(self.current_text) > len(self.target_text):
            return _key_step("backspace", "sk_backspace_erase")
        act, val = _sample_click(self.rng, "btn_sk_confirm", dom_boxes)
        return act, [val], False, "sk_bs_followup_click"

    def apply(self, action: WaitAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return

        if self.sub_kind == "tab_focus_only":
            if action.type == "click" and hit_uid == "sk_tab_0":
                self.focus_idx = 0
            elif action.type == "key" and action.key == "tab" and 0 <= self.focus_idx < self.target_idx:
                self.focus_idx += 1
                if self.focus_idx == self.target_idx and not self.has_followup_click:
                    self.completed = True
            elif (
                action.type == "click"
                and hit_uid == "btn_sk_confirm"
                and self.has_followup_click
                and self.focus_idx == self.target_idx
            ):
                self.completed = True
            return

        # backspace_trim_only
        if action.type == "click" and hit_uid == "sk_bs_inp":
            self.focused = True
        elif action.type == "key" and action.key == "backspace" and self.focused and self.current_text:
            self.current_text = self.current_text[:-1]
            if self.current_text == self.target_text and not self.has_followup_click:
                self.completed = True
        elif (
            action.type == "click"
            and hit_uid == "btn_sk_confirm"
            and self.has_followup_click
            and self.current_text == self.target_text
        ):
            self.completed = True


_V4_APP_CLASSES: dict[str, type[BaseWaitApp]] = {
    "md_proximity_dodge_v2": MdProximityDodgeV2Game,
    "md_search_type_v2": MdSearchTypeV2App,
    "md_single_key_v2": MdSingleKeyV2App,
}


def make_md_v4_app(family: str, *, seed: int, theme: str | None = None) -> BaseWaitApp:
    if family not in _V4_APP_CLASSES:
        raise ValueError(f"Unknown V4 family {family!r}; expected one of {MD_V4_FAMILIES}")
    cls = _V4_APP_CLASSES[family]
    if family == "md_proximity_dodge_v2":
        return cls(seed=seed, theme=theme)
    t_key = theme if theme in V4_WEB_THEMES else V4_WEB_THEMES[seed % len(V4_WEB_THEMES)]
    return cls(seed=seed, theme=t_key)


__all__ = [
    "MD_V4_FAMILIES",
    "V4_ALL_TITLES",
    "V4_BACKSPACE_SUFFIXES",
    "V4_BACKSPACE_TARGETS",
    "V4_CONTACTS_AND_IDS",
    "V4_DOMAINS",
    "V4_EMAILS",
    "V4_RECORD_IDS",
    "V4_SEED_BASES",
    "V4_SHORT_QUERIES",
    "V4_TAB_FIELD_LABELS",
    "V4_WEB_THEMES",
    "_ENTER_WORD_RE",
    "_EXTRA_DINO_RE",
    "_IMPLICIT_FORBIDDEN_VERB_RE",
    "_SHORTCUT_RE",
    "MdProximityDodgeV2Game",
    "MdSearchTypeV2App",
    "MdSingleKeyV2App",
    "make_md_v4_app",
]
