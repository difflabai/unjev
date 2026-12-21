"""Real HTML5/CSS3/JS web-app suite (5 CSS themes, 6 interactive task families) for Playwright 640x384."""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import random
from typing import Any

from unjev.env.minesweeper import board_canonical_key, generate_solvable_board
from unjev.sm_env.schema import (
    SM_BROWSER_FAMILIES,
    SM_BROWSER_OOD_THEMES,
    SM_BROWSER_TRAIN_THEMES,
    SmEpisodeSpec,
)

# Open-vocabulary typing pools: train/val vs strictly unseen OOD strings for browser_holdout!
TRAIN_STRINGS: tuple[str, ...] = (
    "alice", "marcus", "elena", "devon", "soren", "priya", "lucas", "hana",
    "seattle", "austin", "boston", "denver", "chicago", "madrid", "zurich", "osaka",
    "quantum", "horizon", "summit", "beacon", "cobalt", "aurora", "cipher", "nebula",
    "invoice", "deploy", "metrics", "archive", "backup", "status", "billing", "reports",
    "alpha-7", "beta-12", "delta-4", "node-88", "v2.4.1", "proj-9", "key-4096", "run-2026",
    "ops@acme.io", "dev@lab.org", "qa@site.net", "pm@demo.co", "4820", "9090", "31415", "7742",
    "dark theme", "fast cache", "weekly sync", "export csv", "reset key", "new release",
    "blue widget", "red alert", "cloud build", "user profile", "test runner", "api token",
)

OOD_STRINGS: tuple[str, ...] = (
    "zephyr", "portland", "vanguard", "obsidian", "calypso", "solstice", "kestrel", "halcyon",
    "meridian", "polaris", "tundra-9", "orbit-42", "helix-77", "nova@sky.io", "ops@zen.dev",
    "61742", "84920", "vermillion", "labyrinth", "crimson-5", "emerald-3", "stellar-8",
    "amber log", "frost queue", "shadow sync", "copper key",
)
assert set(TRAIN_STRINGS).isdisjoint(set(OOD_STRINGS))

FORM_FIELDS: tuple[str, ...] = ("Username", "Email", "City", "Project", "Access Code", "Tag")
SETTINGS_ITEMS: tuple[str, ...] = (
    "Notifications",
    "Auto-Sync",
    "Two-Factor Auth",
    "Compact View",
    "Email Digest",
    "Beta Features",
)
SCROLL_ITEMS: tuple[str, ...] = (
    "Aurora Engine", "Beacon Proxy", "Cedar Store", "Delta Queue", "Echo Gateway",
    "Falcon Index", "Granite DB", "Helios Worker", "Ion Router", "Jade Monitor",
    "Krypton Vault", "Lumen Cache", "Mercury CLI", "Nimbus Auth", "Onyx Stream",
)


# ---------------------------------------------------------------------------
# 5 Rich Real-Browser CSS Themes (3 Train/Val + 2 Strictly Held-Out OOD)
# ---------------------------------------------------------------------------
THEME_CSS: dict[str, str] = {
    "light_tailwind": """
        :root {
            --bg: #f1f5f9; --surface: #ffffff; --surface-alt: #f8fafc; --border: #cbd5e1;
            --text: #0f172a; --muted: #475569; --accent: #4f46e5; --accent-fg: #ffffff;
            --danger: #e11d48; --success: #16a34a; --focus: #4f46e5; --focus-ring: rgba(79,70,229,0.28);
            --font: 'Open Sans', 'Liberation Sans', sans-serif; --radius: 8px;
            --ms-hidden: #cbd5e1; --ms-hi: #f8fafc; --ms-lo: #64748b; --ms-rev: #f8fafc;
        }
    """,
    "classic_bootstrap": """
        :root {
            --bg: #e9ecef; --surface: #ffffff; --surface-alt: #f4f6f9; --border: #adb5bd;
            --text: #212529; --muted: #5c636a; --accent: #0d6efd; --accent-fg: #ffffff;
            --danger: #dc3545; --success: #198754; --focus: #0d6efd; --focus-ring: rgba(13,110,253,0.30);
            --font: 'Liberation Sans', 'Carlito', sans-serif; --radius: 5px;
            --ms-hidden: #ced4da; --ms-hi: #ffffff; --ms-lo: #6c757d; --ms-rev: #f8f9fa;
        }
    """,
    "material_blue": """
        :root {
            --bg: #e3f2fd; --surface: #ffffff; --surface-alt: #eef6fc; --border: #90caf9;
            --text: #102a43; --muted: #486581; --accent: #0284c7; --accent-fg: #ffffff;
            --danger: #d32f2f; --success: #2e7d32; --focus: #0284c7; --focus-ring: rgba(2,132,199,0.30);
            --font: 'Carlito', 'Open Sans', sans-serif; --radius: 10px;
            --ms-hidden: #bbdefb; --ms-hi: #f0f9ff; --ms-lo: #5c8db8; --ms-rev: #f5faff;
        }
    """,
    # --- Strictly Held-Out OOD Visual CSS Themes ---
    "dark_slate": """
        :root {
            --bg: #0b1120; --surface: #1e293b; --surface-alt: #0f172a; --border: #334155;
            --text: #f1f5f9; --muted: #94a3b8; --accent: #06b6d4; --accent-fg: #04131c;
            --danger: #f43f5e; --success: #10b981; --focus: #22d3ee; --focus-ring: rgba(34,211,238,0.38);
            --font: 'Cantarell', 'Adwaita Sans', sans-serif; --radius: 9px;
            --ms-hidden: #334155; --ms-hi: #64748b; --ms-lo: #0f172a; --ms-rev: #172033;
        }
    """,
    "retro_terminal": """
        :root {
            --bg: #12100b; --surface: #1f1a10; --surface-alt: #16120a; --border: #8a6420;
            --text: #fde68a; --muted: #ca9a42; --accent: #f59e0b; --accent-fg: #1a1205;
            --danger: #ef4444; --success: #22c55e; --focus: #fbbf24; --focus-ring: rgba(251,191,36,0.40);
            --font: 'Liberation Mono', 'Source Code Pro', monospace; --radius: 2px;
            --ms-hidden: #4a3818; --ms-hi: #8c6a2b; --ms-lo: #1a1205; --ms-rev: #241d10;
        }
    """,
}

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: 640px; height: 384px; overflow: hidden; background: var(--bg); color: var(--text); font-family: var(--font); font-size: 14px; }
.app-shell { width: 640px; height: 384px; display: flex; flex-direction: column; }
.topbar { height: 42px; background: var(--accent); color: var(--accent-fg); display: flex; align-items: center; justify-content: space-between; padding: 0 16px; font-weight: 700; font-size: 15px; flex-shrink: 0; }
.topbar .close-x { width: 28px; height: 28px; border-radius: var(--radius); border: none; background: var(--danger); color: #fff; font-weight: 700; cursor: pointer; font-size: 15px; display: flex; align-items: center; justify-content: center; }
.main { flex: 1; padding: 14px 20px; display: flex; flex-direction: column; justify-content: space-between; position: relative; overflow: hidden; }
.card { background: var(--surface); border: 1.5px solid var(--border); border-radius: var(--radius); padding: 14px 18px; box-shadow: 0 3px 10px rgba(0,0,0,0.12); }
.field { margin-bottom: 10px; }
.field label { display: block; font-weight: 700; font-size: 13px; margin-bottom: 4px; color: var(--text); }
.field input[type="text"] {
    width: 100%; height: 34px; padding: 0 10px; font-size: 14px; font-family: 'Liberation Mono', monospace;
    background: var(--surface-alt); color: var(--text); border: 2px solid var(--border); border-radius: var(--radius); outline: none;
}
.field input[type="text"]:focus { border-color: var(--focus); box-shadow: 0 0 0 3px var(--focus-ring); }
.btn-row { display: flex; gap: 10px; margin-top: 8px; }
.btn {
    height: 34px; padding: 0 16px; border-radius: var(--radius); border: 1.5px solid var(--border);
    font-weight: 700; font-size: 13px; cursor: pointer; font-family: var(--font);
    background: var(--surface-alt); color: var(--text);
}
.btn.primary { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
.btn.danger { background: var(--danger); color: #fff; border-color: var(--danger); }
.status-banner {
    display: none; margin-top: 8px; padding: 7px 12px; border-radius: var(--radius);
    font-weight: 700; text-align: center; font-size: 14px;
}
.status-banner.success { display: block; background: var(--success); color: #fff; }
.status-banner.error { display: block; background: var(--danger); color: #fff; }
.toggle-row {
    display: flex; align-items: center; gap: 10px; padding: 8px 12px; margin-bottom: 7px;
    background: var(--surface-alt); border: 1.5px solid var(--border); border-radius: var(--radius); cursor: pointer;
}
.toggle-box {
    width: 20px; height: 20px; border: 2px solid var(--border); border-radius: 4px;
    display: flex; align-items: center; justify-content: center; font-weight: 900; font-size: 14px;
    background: var(--surface); color: var(--success); flex-shrink: 0;
}
.toggle-row.checked { border-color: var(--success); }
.toggle-row.checked .toggle-box { background: var(--success); color: #fff; border-color: var(--success); }
/* Scroll list */
.scroll-pane { flex: 1; overflow-y: auto; padding: 10px 18px; background: var(--bg); }
.scroll-item {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--surface); border: 1.5px solid var(--border); border-radius: var(--radius);
    padding: 10px 14px; margin-bottom: 10px; height: 56px;
}
.scroll-item.done-item { border-color: var(--success); background: var(--surface-alt); }
.scroll-item .item-title { font-weight: 700; font-size: 14px; }
.scroll-item .item-sub { font-size: 12px; color: var(--muted); }
/* Modal */
.backdrop { position: absolute; inset: 0; background: rgba(6,10,20,0.58); display: flex; align-items: center; justify-content: center; padding: 16px; }
.modal-box { width: 450px; background: var(--surface); border: 2px solid var(--border); border-radius: var(--radius); overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.38); }
.modal-hdr { background: var(--accent); color: var(--accent-fg); padding: 9px 14px; display: flex; align-items: center; justify-content: space-between; font-weight: 700; }
.modal-body { padding: 14px 16px; }
/* Real HTML Minesweeper */
.ms-layout { display: flex; align-items: center; justify-content: center; gap: 22px; flex: 1; padding: 10px 18px; }
.ms-grid { display: grid; gap: 2px; background: var(--border); padding: 4px; border-radius: var(--radius); border: 2px solid var(--border); }
.ms-cell {
    border: none; display: flex; align-items: center; justify-content: center; font-weight: 800;
    cursor: pointer; user-select: none; padding: 0; font-family: var(--font);
}
.ms-cell.hidden {
    background: var(--ms-hidden);
    box-shadow: inset 2px 2px 0 var(--ms-hi), inset -2px -2px 0 var(--ms-lo);
}
.ms-cell.revealed { background: var(--ms-rev); border: 1px solid var(--border); }
.ms-cell.boom { background: var(--danger); color: #fff; }
.ms-side { width: 205px; display: flex; flex-direction: column; gap: 10px; }
.ms-stat { background: var(--surface); border: 1.5px solid var(--border); border-radius: var(--radius); padding: 10px 12px; }
.ms-stat .k { font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.ms-stat .v { font-size: 20px; font-weight: 800; margin-top: 2px; }
"""


def _esc(s: str) -> str:
    return html_lib.escape(str(s), quote=True)


def _compute_sig(cfg: dict[str, Any], instruction: str) -> str:
    raw = json.dumps({"cfg": cfg, "instr": instruction}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _pick_string(rng: random.Random, split: str, holdout_bucket: str) -> str:
    if holdout_bucket in ("ood_text", "ood_both"):
        return rng.choice(OOD_STRINGS)
    # Deterministic partition within TRAIN_STRINGS across train / val / in_dist
    if split == "train":
        pool = [s for i, s in enumerate(TRAIN_STRINGS) if i % 10 <= 7]
    elif split == "val":
        pool = [s for i, s in enumerate(TRAIN_STRINGS) if i % 10 == 8]
    else:
        pool = [s for i, s in enumerate(TRAIN_STRINGS) if i % 10 == 9]
    return rng.choice(pool)


# ---------------------------------------------------------------------------
# Episode Spec Builders (6 Interactive Real-Browser Families)
# ---------------------------------------------------------------------------
def generate_browser_episode(
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    task_family: str,
) -> SmEpisodeSpec:
    rng = random.Random(seed)
    theme = rng.choice(SM_BROWSER_OOD_THEMES if holdout_bucket in ("ood_visual", "ood_both") else SM_BROWSER_TRAIN_THEMES)
    flipped = (holdout_bucket in ("ood_visual", "ood_both")) and (rng.random() < 0.7)

    if task_family == "web_form_submit":
        fields = rng.sample(list(FORM_FIELDS), rng.choice([2, 3]))
        target_field = rng.choice(fields)
        target_text = _pick_string(rng, split, holdout_bucket)
        submit_lbl = rng.choice(["Submit", "Save", "Create", "Apply"])
        other_btns = rng.sample(["Cancel", "Reset", "Clear"], rng.choice([1, 2]))
        buttons = [submit_lbl] + other_btns
        rng.shuffle(buttons)
        distractor_focus = rng.choice([f for f in fields if f != target_field]) if rng.random() < 0.45 else None
        pad_left = rng.randint(14, 48)
        card_w = rng.randint(460, 560)
        instruction = rng.choice([
            f"Type '{target_text}' into {target_field} and click {submit_lbl}.",
            f"Enter '{target_text}' in the {target_field} field, then click {submit_lbl}.",
        ])
        cfg = {
            "family": task_family,
            "theme": theme,
            "flipped": flipped,
            "title": rng.choice(["Workspace Settings", "New Record", "Account Form", "Quick Config"]),
            "fields": fields,
            "target_field": target_field,
            "target_text": target_text,
            "submit_label": submit_lbl,
            "buttons": buttons,
            "initial_focus": distractor_focus,
            "pad_left": pad_left,
            "card_w": card_w,
        }
        return SmEpisodeSpec(
            episode_id=episode_id,
            split=split,
            holdout_bucket=holdout_bucket,
            seed=seed,
            task_family=task_family,
            theme=theme,
            instruction=instruction,
            optimal_steps=4,  # CLICK -> TYPE -> CLICK -> DONE
            is_multimodal_discrete=False,
            canonical_signature=_compute_sig(cfg, instruction),
            app_config=cfg,
        )

    if task_family == "web_search_enter":
        query = _pick_string(rng, split, holdout_bucket)
        pre_focused = rng.random() < 0.35
        placeholder = rng.choice(["Search packages...", "Filter records...", "Search docs...", "Quick find..."])
        title = rng.choice(["Package Directory", "Knowledge Base", "File Search", "Command Finder"])
        if pre_focused:
            instruction = f"Type '{query}' into the active search bar and press Enter."
            opt = 3  # TYPE -> KEY(enter) -> DONE
        else:
            instruction = f"Search for '{query}' in the Search bar and press Enter."
            opt = 4  # CLICK -> TYPE -> KEY(enter) -> DONE
        cfg = {
            "family": task_family,
            "theme": theme,
            "flipped": flipped,
            "title": title,
            "placeholder": placeholder,
            "target_text": query,
            "pre_focused": pre_focused,
            "pad_top": rng.randint(12, 42),
            "sample_tags": rng.sample(["python", "docs", "alerts", "deploy", "cache", "billing", "logs"], 4),
        }
        return SmEpisodeSpec(
            episode_id=episode_id,
            split=split,
            holdout_bucket=holdout_bucket,
            seed=seed,
            task_family=task_family,
            theme=theme,
            instruction=instruction,
            optimal_steps=opt,
            is_multimodal_discrete=False,
            canonical_signature=_compute_sig(cfg, instruction),
            app_config=cfg,
        )

    if task_family == "web_scroll_click":
        n_items = rng.randint(10, 13)
        items = rng.sample(list(SCROLL_ITEMS), n_items)
        # Target strictly below the 384px fold (index 6..n_items-2 -> requires 1-2 wheel scrolls!)
        target_idx = rng.randint(6, n_items - 2)
        target_item = items[target_idx]
        action_verb = rng.choice(["Install", "Open", "Select", "Archive"])
        instruction = f"Scroll down and click {action_verb} on '{target_item}'."
        cfg = {
            "family": task_family,
            "theme": theme,
            "flipped": flipped,
            "title": rng.choice(["Service Catalog", "App Marketplace", "Project Directory", "Task Queue"]),
            "items": items,
            "target_idx": target_idx,
            "target_item": target_item,
            "action_verb": action_verb,
        }
        return SmEpisodeSpec(
            episode_id=episode_id,
            split=split,
            holdout_bucket=holdout_bucket,
            seed=seed,
            task_family=task_family,
            theme=theme,
            instruction=instruction,
            optimal_steps=4,  # ~2 SCROLLs + CLICK + DONE
            is_multimodal_discrete=False,
            canonical_signature=_compute_sig(cfg, instruction),
            app_config=cfg,
        )

    if task_family == "web_modal_dialog":
        subtype = rng.choice(["modal_multitarget", "modal_confirm_type"])
        modal_w = rng.randint(390, 500)
        off_x = rng.randint(-44, 44)
        off_y = rng.randint(-26, 26)
        ref_id = rng.randint(1000, 9999)
        bg_label = rng.choice(["Workspace", "Deployment", "Pipeline", "Dataset", "Release", "Project"])
        if subtype == "modal_multitarget":
            pair = rng.choice(["cancel_or_x", "save_or_apply"])
            if pair == "cancel_or_x":
                valid_uids = ["btn_cancel", "btn_modal_x"]
                btns = [("btn_confirm", "Confirm", "primary"), ("btn_cancel", "Cancel", "")]
                instruction = "Click either Cancel or the X close button."
                msg = f"Unsaved changes in {bg_label} #{ref_id}. Dismiss this dialog to continue."
            else:
                valid_uids = ["btn_save", "btn_apply"]
                btns = [("btn_save", "Save", "primary"), ("btn_apply", "Apply", "primary"), ("btn_cancel", "Cancel", "")]
                instruction = "Click either Save or Apply to confirm."
                msg = f"Ready to update {bg_label} #{ref_id} configuration."
            rng.shuffle(btns)
            cfg = {
                "family": task_family,
                "subtype": subtype,
                "theme": theme,
                "flipped": flipped,
                "modal_title": rng.choice(["Confirm Action", "Workspace Dialog", "Pending Update", "Review Changes"]),
                "message": msg,
                "buttons": btns,
                "valid_uids": valid_uids,
                "modal_w": modal_w,
                "off_x": off_x,
                "off_y": off_y,
                "bg_header": f"{bg_label} #{ref_id}",
            }
            return SmEpisodeSpec(
                episode_id=episode_id,
                split=split,
                holdout_bucket=holdout_bucket,
                seed=seed,
                task_family=task_family,
                theme=theme,
                instruction=instruction,
                optimal_steps=2,
                is_multimodal_discrete=True,
                canonical_signature=_compute_sig(cfg, instruction),
                app_config=cfg,
            )
        else:
            code = _pick_string(rng, split, holdout_bucket)
            confirm_lbl = rng.choice(["Confirm", "Delete", "Approve"])
            btns = [("btn_confirm", confirm_lbl, "danger" if confirm_lbl == "Delete" else "primary"), ("btn_cancel", "Cancel", "")]
            rng.shuffle(btns)
            instruction = f"Type '{code}' into Verification and click {confirm_lbl}."
            cfg = {
                "family": task_family,
                "subtype": subtype,
                "theme": theme,
                "flipped": flipped,
                "modal_title": "Security Confirmation",
                "message": f"Confirm action on {bg_label} #{ref_id}.",
                "target_text": code,
                "confirm_label": confirm_lbl,
                "buttons": btns,
                "modal_w": modal_w,
                "off_x": off_x,
                "off_y": off_y,
                "bg_header": f"{bg_label} #{ref_id}",
            }
            return SmEpisodeSpec(
                episode_id=episode_id,
                split=split,
                holdout_bucket=holdout_bucket,
                seed=seed,
                task_family=task_family,
                theme=theme,
                instruction=instruction,
                optimal_steps=4,
                is_multimodal_discrete=False,
                canonical_signature=_compute_sig(cfg, instruction),
                app_config=cfg,
            )

    if task_family == "web_settings_multi":
        items = rng.sample(list(SETTINGS_ITEMS), 4)
        targets = rng.sample(items, 2)
        distractor_on = rng.choice([x for x in items if x not in targets]) if rng.random() < 0.5 else None
        instruction = f"Enable both {targets[0]} and {targets[1]}."
        cfg = {
            "family": task_family,
            "theme": theme,
            "flipped": flipped,
            "title": "System Preferences",
            "items": items,
            "target_items": targets,
            "initial_checked": [distractor_on] if distractor_on else [],
            "grid_2x2": flipped or (rng.random() < 0.35),
        }
        return SmEpisodeSpec(
            episode_id=episode_id,
            split=split,
            holdout_bucket=holdout_bucket,
            seed=seed,
            task_family=task_family,
            theme=theme,
            instruction=instruction,
            optimal_steps=3,  # CLICK A/B -> CLICK remaining -> DONE
            is_multimodal_discrete=True,
            canonical_signature=_compute_sig(cfg, instruction),
            app_config=cfg,
        )

    if task_family == "web_minesweeper":
        is_6x6 = (holdout_bucket in ("ood_visual", "ood_both")) and (rng.random() < 0.5)
        rows = cols = 6 if is_6x6 else 5
        num_mines = rng.choice([6, 7]) if is_6x6 else rng.choice([4, 5])
        target_hidden = rng.choice([2, 3, 4])
        deduce_mode = rng.random() < 0.2
        board = generate_solvable_board(
            rng=rng,
            rows=rows,
            cols=cols,
            num_mines=num_mines,
            target_hidden_safe=target_hidden,
            board_bbox=(0.0, 0.0, 1.0, 1.0),
            require_multimodal=True,
            deduce_mode=deduce_mode,
        )
        instruction = "Click safe tiles to clear the Minesweeper board."
        cfg = {
            "family": task_family,
            "theme": theme,
            "flipped": flipped,
            "deduce_mode": deduce_mode,
            "board": board.to_dict(),
            "board_key": board_canonical_key(board),
        }
        return SmEpisodeSpec(
            episode_id=episode_id,
            split=split,
            holdout_bucket=holdout_bucket,
            seed=seed,
            task_family=task_family,
            theme=theme,
            instruction=instruction,
            optimal_steps=board.remaining_safe_count() + 1,
            is_multimodal_discrete=True,
            canonical_signature=_compute_sig(cfg, instruction),
            app_config=cfg,
        )

    raise ValueError(f"Unknown browser task_family: {task_family!r}")


# ---------------------------------------------------------------------------
# Deterministic HTML5 / JS Document Generator
# ---------------------------------------------------------------------------
def render_episode_html(ep: SmEpisodeSpec) -> str:
    """Compile an SmEpisodeSpec into a self-contained HTML5+CSS+JS document for 640x384 Chromium."""
    cfg = ep.app_config
    fam = cfg["family"]
    theme_css = THEME_CSS.get(cfg["theme"], THEME_CSS["light_tailwind"])
    flipped = bool(cfg.get("flipped", False))
    cfg_json = json.dumps(cfg)

    if fam == "web_form_submit":
        fields_html = []
        for idx, flabel in enumerate(cfg["fields"]):
            uid = f"input_{idx}"
            fields_html.append(
                f'<div class="field"><label for="{uid}">{_esc(flabel)}</label>'
                f'<input id="{uid}" data-uid="{uid}" data-label="{_esc(flabel)}" type="text" autocomplete="off" /></div>'
            )
        btns_html = []
        for blabel in cfg["buttons"]:
            cls = "btn primary" if blabel == cfg["submit_label"] else "btn"
            uid = f"btn_{blabel.lower()}"
            btns_html.append(f'<button class="{cls}" data-uid="{uid}" data-label="{_esc(blabel)}" onclick="onBtn(\'{_esc(blabel)}\')">{_esc(blabel)}</button>')

        justify = "flex-end" if flipped else "flex-start"
        body = f"""
        <div class="app-shell">
          <div class="topbar"><span>{_esc(cfg['title'])}</span><button class="close-x" data-uid="btn_close_x">×</button></div>
          <div class="main" style="align-items:{justify}; padding-left:{cfg['pad_left']}px;">
            <div class="card" style="width:{cfg['card_w']}px;">
              {''.join(fields_html)}
              <div class="btn-row">{''.join(btns_html)}</div>
              <div id="status" class="status-banner"></div>
            </div>
          </div>
        </div>
        <script>
          const CFG = {cfg_json};
          window.__GOAL_MET__ = false;
          window.__FAILED__ = false;
          if (CFG.initial_focus) {{
            document.querySelectorAll('input[data-label]').forEach(el => {{
              if (el.dataset.label === CFG.initial_focus) el.focus();
            }});
          }}
          function onBtn(lbl) {{
            if (lbl === 'Clear' || lbl === 'Reset') {{
              document.querySelectorAll('input[type="text"]').forEach(el => el.value = '');
              return;
            }}
            if (lbl === CFG.submit_label) {{
              let ok = false;
              document.querySelectorAll('input[data-label]').forEach(el => {{
                if (el.dataset.label === CFG.target_field && el.value.trim().toLowerCase() === CFG.target_text.trim().toLowerCase()) ok = true;
              }});
              if (ok) {{
                window.__GOAL_MET__ = true;
                const st = document.getElementById('status');
                st.textContent = 'SAVED SUCCESSFULLY!';
                st.className = 'status-banner success';
              }}
            }}
          }}
          window.__UNJEV_STATE__ = () => {{
            const inputs = Array.from(document.querySelectorAll('input[data-uid]')).map(el => ({{
              uid: el.dataset.uid, label: el.dataset.label, value: el.value, focused: document.activeElement === el
            }}));
            return {{ goal_met: window.__GOAL_MET__, failed: window.__FAILED__, inputs }};
          }};
        </script>
        """

    elif fam == "web_search_enter":
        tags_html = "".join(f'<span style="padding:3px 9px;border-radius:12px;background:var(--surface-alt);border:1px solid var(--border);font-size:12px;color:var(--muted);">#{_esc(t)}</span>' for t in cfg["sample_tags"])
        body = f"""
        <div class="app-shell">
          <div class="topbar"><span>{_esc(cfg['title'])}</span><button class="close-x" data-uid="btn_close_x">×</button></div>
          <div class="main" style="padding-top:{cfg['pad_top']}px;">
            <div class="card">
              <div class="field">
                <label for="input_search">Search</label>
                <input id="input_search" data-uid="input_search" data-label="Search" type="text" placeholder="{_esc(cfg['placeholder'])}" autocomplete="off" />
              </div>
              <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;">{tags_html}</div>
              <div id="results" style="margin-top:12px;font-size:13px;color:var(--muted);">Type a query and press Enter to run search.</div>
              <div id="status" class="status-banner"></div>
            </div>
          </div>
        </div>
        <script>
          const CFG = {cfg_json};
          window.__GOAL_MET__ = false;
          window.__FAILED__ = false;
          const inp = document.getElementById('input_search');
          if (CFG.pre_focused) inp.focus();
          inp.addEventListener('keydown', (e) => {{
            if (e.key === 'Enter') {{
              e.preventDefault();
              const v = inp.value.trim();
              if (v.toLowerCase() === CFG.target_text.trim().toLowerCase()) {{
                window.__GOAL_MET__ = true;
                document.getElementById('results').textContent = 'Found 12 matching records for "' + v + '".';
                const st = document.getElementById('status');
                st.textContent = 'SEARCH COMPLETE!';
                st.className = 'status-banner success';
              }} else {{
                document.getElementById('results').textContent = '0 results for "' + v + '".';
              }}
            }}
          }});
          window.__UNJEV_STATE__ = () => ({{
            goal_met: window.__GOAL_MET__, failed: window.__FAILED__,
            value: inp.value, focused: document.activeElement === inp
          }});
        </script>
        """

    elif fam == "web_scroll_click":
        rows_html = []
        for idx, name in enumerate(cfg["items"]):
            uid = f"btn_item_{idx}"
            rows_html.append(
                f'<div class="scroll-item" id="row_{idx}">'
                f'<div><div class="item-title">{_esc(name)}</div>'
                f'<div class="item-sub">Service #{idx + 1:02d} • v1.{idx}.0</div></div>'
                f'<button class="btn primary" data-uid="{uid}" data-idx="{idx}" onclick="onPick({idx})">{_esc(cfg["action_verb"])}</button>'
                f'</div>'
            )
        body = f"""
        <div class="app-shell">
          <div class="topbar"><span>{_esc(cfg['title'])}</span><span style="font-size:12px;opacity:0.9;">Scroll ↓ for more items</span></div>
          <div id="status" class="status-banner" style="margin:0;border-radius:0;"></div>
          <div class="scroll-pane" id="scroller">
            {''.join(rows_html)}
          </div>
        </div>
        <script>
          const CFG = {cfg_json};
          window.__GOAL_MET__ = false;
          window.__FAILED__ = false;
          function onPick(idx) {{
            if (idx === CFG.target_idx) {{
              window.__GOAL_MET__ = true;
              document.getElementById('row_' + idx).classList.add('done-item');
              const st = document.getElementById('status');
              st.textContent = CFG.action_verb.toUpperCase() + 'D: ' + CFG.target_item + '!';
              st.className = 'status-banner success';
            }}
          }}
          window.__UNJEV_STATE__ = () => {{
            const sc = document.getElementById('scroller');
            return {{
              goal_met: window.__GOAL_MET__, failed: window.__FAILED__,
              scroll_top: sc.scrollTop, scroll_height: sc.scrollHeight, client_height: sc.clientHeight
            }};
          }};
        </script>
        """

    elif fam == "web_modal_dialog":
        btns_html = []
        for uid, blabel, bstyle in cfg["buttons"]:
            cls = f"btn {bstyle}".strip()
            btns_html.append(f'<button class="{cls}" data-uid="{uid}" onclick="onModalBtn(\'{uid}\')">{_esc(blabel)}</button>')
        inp_block = ""
        if cfg["subtype"] == "modal_confirm_type":
            inp_block = (
                '<div class="field" style="margin-top:10px;"><label for="input_verify">Verification</label>'
                '<input id="input_verify" data-uid="input_verify" data-label="Verification" type="text" autocomplete="off" /></div>'
            )
        modal_w = int(cfg.get("modal_w", 450))
        off_x = int(cfg.get("off_x", 0))
        off_y = int(cfg.get("off_y", 0))
        bg_hdr = _esc(cfg.get("bg_header", "MineOS Web Dashboard"))
        body = f"""
        <div class="app-shell">
          <div class="topbar"><span>{bg_hdr}</span></div>
          <div class="main">
            <div class="card" style="opacity:0.45;"><p>Active session: {bg_hdr}</p></div>
            <div class="backdrop">
              <div class="modal-box" style="width:{modal_w}px; transform:translate({off_x}px, {off_y}px);">
                <div class="modal-hdr"><span>{_esc(cfg['modal_title'])}</span><button class="close-x" data-uid="btn_modal_x" onclick="onModalBtn('btn_modal_x')">×</button></div>
                <div class="modal-body">
                  <p style="color:var(--muted);margin-bottom:8px;">{_esc(cfg['message'])}</p>
                  {inp_block}
                  <div class="btn-row">{''.join(btns_html)}</div>
                  <div id="status" class="status-banner"></div>
                </div>
              </div>
            </div>
          </div>
        </div>
        <script>
          const CFG = {cfg_json};
          window.__GOAL_MET__ = false;
          window.__FAILED__ = false;
          function onModalBtn(uid) {{
            if (CFG.subtype === 'modal_multitarget') {{
              if (CFG.valid_uids.includes(uid)) {{
                window.__GOAL_MET__ = true;
                const st = document.getElementById('status');
                st.textContent = 'ACTION CONFIRMED!';
                st.className = 'status-banner success';
              }}
            }} else {{
              if (uid === 'btn_confirm') {{
                const el = document.getElementById('input_verify');
                if (el && el.value.trim().toLowerCase() === CFG.target_text.trim().toLowerCase()) {{
                  window.__GOAL_MET__ = true;
                  const st = document.getElementById('status');
                  st.textContent = 'VERIFIED & COMPLETED!';
                  st.className = 'status-banner success';
                }}
              }}
            }}
          }}
          window.__UNJEV_STATE__ = () => {{
            const el = document.getElementById('input_verify');
            return {{
              goal_met: window.__GOAL_MET__, failed: window.__FAILED__,
              value: el ? el.value : '', focused: el ? (document.activeElement === el) : false
            }};
          }};
        </script>
        """

    elif fam == "web_settings_multi":
        grid_style = "display:grid;grid-template-columns:1fr 1fr;gap:10px;" if cfg["grid_2x2"] else ""
        toggles_html = []
        for idx, item in enumerate(cfg["items"]):
            uid = f"chk_{idx}"
            is_on = item in cfg["initial_checked"]
            cls = "toggle-row checked" if is_on else "toggle-row"
            mark = "✓" if is_on else ""
            toggles_html.append(
                f'<div class="{cls}" id="{uid}" data-uid="{uid}" data-label="{_esc(item)}" onclick="toggleItem(\'{uid}\')">'
                f'<div class="toggle-box" id="box_{uid}">{mark}</div>'
                f'<span style="font-weight:700;">{_esc(item)}</span></div>'
            )
        body = f"""
        <div class="app-shell">
          <div class="topbar"><span>{_esc(cfg['title'])}</span><button class="close-x" data-uid="btn_close_x">×</button></div>
          <div class="main">
            <div class="card">
              <div style="{grid_style}">{''.join(toggles_html)}</div>
              <div id="status" class="status-banner"></div>
            </div>
          </div>
        </div>
        <script>
          const CFG = {cfg_json};
          window.__GOAL_MET__ = false;
          window.__FAILED__ = false;
          function checkGoal() {{
            const onLabels = new Set();
            document.querySelectorAll('.toggle-row.checked').forEach(el => onLabels.add(el.dataset.label));
            const ok = CFG.target_items.every(t => onLabels.has(t));
            window.__GOAL_MET__ = ok;
            const st = document.getElementById('status');
            if (ok) {{ st.textContent = 'PREFERENCES APPLIED!'; st.className = 'status-banner success'; }}
            else {{ st.textContent = ''; st.className = 'status-banner'; }}
          }}
          function toggleItem(uid) {{
            const row = document.getElementById(uid);
            const box = document.getElementById('box_' + uid);
            const nowOn = row.classList.toggle('checked');
            box.textContent = nowOn ? '✓' : '';
            checkGoal();
          }}
          window.__UNJEV_STATE__ = () => {{
            const checked = [];
            document.querySelectorAll('.toggle-row.checked').forEach(el => checked.push(el.dataset.label));
            return {{ goal_met: window.__GOAL_MET__, failed: window.__FAILED__, checked }};
          }};
        </script>
        """

    else:  # web_minesweeper
        b = cfg["board"]
        rows, cols = int(b["rows"]), int(b["cols"])
        cell_px = 46 if rows == 6 else 56
        clue_colors = (
            {1: "#38bdf8", 2: "#4ade80", 3: "#fb7185", 4: "#c084fc", 5: "#fbbf24", 6: "#2dd4bf"}
            if cfg["theme"] in ("dark_slate", "retro_terminal")
            else {1: "#1d4ed8", 2: "#15803d", 3: "#dc2626", 4: "#6d28d9", 5: "#991b1b", 6: "#0f766e"}
        )
        flex_dir = "row-reverse" if flipped else "row"
        body = f"""
        <div class="app-shell">
          <div class="topbar"><span>MineOS Web — Minesweeper ({rows}×{cols})</span><button class="close-x" data-uid="btn_close_x">×</button></div>
          <div class="ms-layout" style="flex-direction:{flex_dir};">
            <div id="ms-grid" class="ms-grid" style="grid-template-columns:repeat({cols}, {cell_px}px); grid-template-rows:repeat({rows}, {cell_px}px);"></div>
            <div class="ms-side">
              <div class="ms-stat"><div class="k">Mines / Flags</div><div class="v" id="st-mines"></div></div>
              <div class="ms-stat"><div class="k">Safe Tiles Left</div><div class="v" id="st-safe"></div></div>
              <div id="status" class="status-banner" style="margin-top:0;"></div>
            </div>
          </div>
        </div>
        <script>
          const CFG = {cfg_json};
          const BOARD = JSON.parse(JSON.stringify(CFG.board));
          const CLUE_COLORS = {json.dumps(clue_colors)};
          const FLAG_SVG = '<svg width="24" height="24" viewBox="0 0 24 24"><rect x="11" y="4" width="2.4" height="14" fill="currentColor"/><rect x="7" y="17" width="10" height="3" fill="currentColor"/><polygon points="12,4 4,8.5 12,13" fill="#ef4444"/></svg>';
          const MINE_SVG = '<svg width="24" height="24" viewBox="0 0 24 24"><circle cx="12" cy="12" r="6" fill="currentColor"/><path d="M12 2v20M2 12h20M5 5l14 14M19 5L5 19" stroke="currentColor" stroke-width="2.2"/></svg>';
          window.__GOAL_MET__ = false;
          window.__FAILED__ = false;

          function remainingSafe() {{
            let c = 0;
            for (let r = 0; r < BOARD.rows; r++)
              for (let col = 0; col < BOARD.cols; col++)
                if (!BOARD.mines[r][col] && !BOARD.revealed[r][col]) c++;
            return c;
          }}
          function clickCell(r, c) {{
            if (BOARD.status !== 'playing' || BOARD.revealed[r][c] || BOARD.flagged[r][c]) return;
            if (BOARD.mines[r][c]) {{
              BOARD.status = 'lost';
              BOARD.exploded_cell = [r, c];
              window.__FAILED__ = true;
              for (let rr = 0; rr < BOARD.rows; rr++)
                for (let cc = 0; cc < BOARD.cols; cc++)
                  if (BOARD.mines[rr][cc]) BOARD.revealed[rr][cc] = true;
              render();
              return;
            }}
            const q = [[r, c]];
            BOARD.revealed[r][c] = true;
            while (q.length) {{
              const [cr, cc] = q.shift();
              if (BOARD.clues[cr][cc] === 0) {{
                for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {{
                  const nr = cr + dr, nc = cc + dc;
                  if (nr >= 0 && nr < BOARD.rows && nc >= 0 && nc < BOARD.cols && !BOARD.revealed[nr][nc] && !BOARD.flagged[nr][nc] && !BOARD.mines[nr][nc]) {{
                    BOARD.revealed[nr][nc] = true;
                    q.push([nr, nc]);
                  }}
                }}
              }}
            }}
            if (remainingSafe() === 0) {{
              BOARD.status = 'won';
              window.__GOAL_MET__ = true;
            }}
            render();
          }}
          function render() {{
            const g = document.getElementById('ms-grid');
            g.innerHTML = '';
            let mines = 0, flags = 0;
            for (let r = 0; r < BOARD.rows; r++) {{
              for (let c = 0; c < BOARD.cols; c++) {{
                if (BOARD.mines[r][c]) mines++;
                if (BOARD.flagged[r][c]) flags++;
                const btn = document.createElement('button');
                btn.dataset.uid = 'cell_' + r + '_' + c;
                btn.style.fontSize = '{22 if rows == 5 else 19}px';
                const isBoom = BOARD.exploded_cell && BOARD.exploded_cell[0] === r && BOARD.exploded_cell[1] === c;
                if (BOARD.revealed[r][c]) {{
                  btn.className = 'ms-cell revealed' + (isBoom ? ' boom' : '');
                  if (BOARD.mines[r][c]) btn.innerHTML = MINE_SVG;
                  else if (BOARD.clues[r][c] > 0) {{
                    btn.textContent = String(BOARD.clues[r][c]);
                    btn.style.color = CLUE_COLORS[String(BOARD.clues[r][c])] || 'var(--text)';
                  }}
                }} else {{
                  btn.className = 'ms-cell hidden';
                  if (BOARD.flagged[r][c]) btn.innerHTML = FLAG_SVG;
                }}
                btn.onclick = () => clickCell(r, c);
                g.appendChild(btn);
              }}
            }}
            document.getElementById('st-mines').textContent = mines + ' / ' + flags;
            document.getElementById('st-safe').textContent = String(remainingSafe());
            const st = document.getElementById('status');
            if (BOARD.status === 'won') {{ st.textContent = 'YOU WIN!'; st.className = 'status-banner success'; }}
            else if (BOARD.status === 'lost') {{ st.textContent = 'BOOM! MINE HIT'; st.className = 'status-banner error'; }}
          }}
          render();
          window.__UNJEV_STATE__ = () => ({{
            goal_met: window.__GOAL_MET__, failed: window.__FAILED__,
            status: BOARD.status, revealed: BOARD.revealed, flagged: BOARD.flagged,
            mines: BOARD.mines, clues: BOARD.clues, rows: BOARD.rows, cols: BOARD.cols
          }});
        </script>
        """

    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{theme_css}\n{BASE_CSS}</style></head><body>{body}</body></html>"
