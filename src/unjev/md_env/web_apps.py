"""6 long-horizon (6-15 step) 960x576 HTML5 web apps for data/unjev/md (Pillar 2).

Key invariants enforced across all 6 apps:
- Strictly disjoint CSS themes, entity pools, and copy from `sm_env` AND Arena `UnseenWebEnv` (Northstar).
- 100% unfocused inputs -> mandatory `CLICK(input_bbox)` (`requires_focus_click=True`) before `TYPE(span)`.
- Every `TYPE` target string appears verbatim in the episode's single high-level instruction (exact span!).
- Bidirectional scroll (`scroll_up` / `scroll_down`) + calibrated non-saturated `scroll_dy` + overshoot recovery.
"""

from __future__ import annotations

import html as html_lib
import random
from typing import Any, Callable

from unjev.md_env.schema import (
    MD_CITIES,
    MD_COMMENTS,
    MD_DIRECTORY_ITEMS,
    MD_EMAILS,
    MD_FILES,
    MD_FORM_VALUES,
    MD_HEIGHT,
    MD_RENAME_TARGETS,
    MD_REPLIES,
    MD_ROOMS,
    MD_SENDERS,
    MD_TICKET_TITLES,
    MD_WEB_THEMES,
    MD_WIDTH,
)
from unjev.sm_env.schema import BBox, SmAction, SmValidAction, bbox_center

SpanComputer = Callable[[str, str], tuple[int, int]]

# 5 Brand-New CSS Themes strictly disjoint from sm_env and Arena Northstar
MD_THEME_CSS: dict[str, str] = {
    "nord_frost": """
        :root {
            --bg: #eceff4; --surface: #ffffff; --surface-alt: #e5e9f0; --border: #cbd5e1;
            --text: #2e3440; --muted: #4c566a; --nav: #2e3440; --nav-fg: #eceff4;
            --accent: #5e81ac; --accent-fg: #ffffff; --accent-2: #81a1c1;
            --success: #2e7d32; --danger: #bf616a; --focus: #5e81ac; --focus-ring: rgba(94,129,172,0.32);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 8px;
        }
    """,
    "indigo_saas": """
        :root {
            --bg: #f5f3ff; --surface: #ffffff; --surface-alt: #ede9fe; --border: #c4b5fd;
            --text: #1e1b4b; --muted: #5b21b6; --nav: #312e81; --nav-fg: #f5f3ff;
            --accent: #6d28d9; --accent-fg: #ffffff; --accent-2: #8b5cf6;
            --success: #15803d; --danger: #dc2626; --focus: #6d28d9; --focus-ring: rgba(109,40,217,0.30);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 10px;
        }
    """,
    "graphite_pro": """
        :root {
            --bg: #18181b; --surface: #27272a; --surface-alt: #1f1f23; --border: #3f3f46;
            --text: #f4f4f5; --muted: #a1a1aa; --nav: #09090b; --nav-fg: #f4f4f5;
            --accent: #38bdf8; --accent-fg: #09090b; --accent-2: #0284c7;
            --success: #22c55e; --danger: #f87171; --focus: #38bdf8; --focus-ring: rgba(56,189,248,0.38);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 7px;
        }
    """,
    "plum_studio": """
        :root {
            --bg: #faf5ff; --surface: #ffffff; --surface-alt: #f3e8ff; --border: #d8b4fe;
            --text: #3b0764; --muted: #6b21a8; --nav: #581c87; --nav-fg: #faf5ff;
            --accent: #9333ea; --accent-fg: #ffffff; --accent-2: #a855f7;
            --success: #16a34a; --danger: #e11d48; --focus: #9333ea; --focus-ring: rgba(147,51,234,0.30);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 9px;
        }
    """,
    "ocean_teal": """
        :root {
            --bg: #f0fdfa; --surface: #ffffff; --surface-alt: #ccfbf1; --border: #99f6e4;
            --text: #134e4a; --muted: #0f766e; --nav: #115e59; --nav-fg: #f0fdfa;
            --accent: #0d9488; --accent-fg: #ffffff; --accent-2: #14b8a6;
            --success: #15803d; --danger: #e11d48; --focus: #0d9488; --focus-ring: rgba(13,148,136,0.32);
            --font: 'Liberation Sans', 'DejaVu Sans', sans-serif; --radius: 8px;
        }
    """,
}

_SHARED_CSS = f"""
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: var(--bg); color: var(--text); font-family: var(--font); font-size: 14px;
}}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; }}
.topbar {{
  height: 52px; background: var(--nav); color: var(--nav-fg);
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 24px; font-weight: 800; font-size: 17px; flex-shrink: 0;
}}
.topbar-sub {{ font-size: 12px; opacity: 0.85; background: rgba(255,255,255,0.14); padding: 4px 12px; border-radius: 999px; }}
.body {{ flex: 1; padding: 18px 24px; display: flex; flex-direction: column; gap: 14px; overflow: hidden; }}
.card {{
  background: var(--surface); border: 1.5px solid var(--border);
  border-radius: var(--radius); padding: 16px 20px;
  box-shadow: 0 3px 12px rgba(0,0,0,0.08);
}}
.row {{ display: flex; align-items: center; gap: 12px; }}
.col {{ display: flex; flex-direction: column; gap: 10px; }}
.fake-input {{
  height: 40px; flex: 1; background: var(--surface); color: var(--text);
  border: 2px solid var(--border); border-radius: var(--radius);
  padding: 0 12px; display: flex; align-items: center;
  font-family: 'Liberation Mono', 'DejaVu Sans Mono', monospace; font-size: 14px;
  cursor: text;
}}
.fake-input.focused {{
  border-color: var(--focus);
  box-shadow: 0 0 0 3px var(--focus-ring);
}}
.caret {{ display: inline-block; width: 2px; height: 18px; background: var(--focus); margin-left: 2px; }}
.ph {{ color: var(--muted); opacity: 0.7; font-family: var(--font); }}
.btn {{
  height: 40px; padding: 0 20px; border: none; border-radius: var(--radius);
  background: var(--accent); color: var(--accent-fg); font-weight: 800; font-size: 14px;
  cursor: pointer; display: inline-flex; align-items: center; justify-content: center;
}}
.btn-ghost {{
  height: 36px; padding: 0 14px; border: 1.5px solid var(--border); border-radius: var(--radius);
  background: var(--surface-alt); color: var(--text); font-weight: 700; font-size: 13px; cursor: pointer;
}}
.btn-ghost.active {{
  background: var(--accent); color: var(--accent-fg); border-color: var(--accent);
}}
.btn-ok {{ background: var(--success); color: #ffffff; }}
.pill {{
  display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 800;
  background: var(--surface-alt); color: var(--text); border: 1px solid var(--border);
}}
.list-item {{
  display: flex; align-items: center; justify-content: space-between;
  padding: 11px 14px; border: 1.5px solid var(--border); border-radius: var(--radius);
  background: var(--surface); cursor: pointer;
}}
.list-item.selected {{ border-color: var(--accent); background: var(--surface-alt); }}
.done-box {{
  margin: auto; width: 580px; text-align: center; padding: 32px;
  background: var(--surface); border: 2px solid var(--success); border-radius: 14px;
  display: flex; flex-direction: column; gap: 12px; align-items: center;
}}
.done-badge {{
  background: var(--success); color: #fff; font-weight: 900; font-size: 18px;
  padding: 8px 24px; border-radius: 999px;
}}
.scroll-track {{
  width: 10px; background: var(--surface-alt); border-radius: 999px;
  border: 1px solid var(--border); position: relative; flex-shrink: 0;
}}
.scroll-thumb {{
  position: absolute; left: 1px; right: 1px; border-radius: 999px; background: var(--accent);
}}
.modal-backdrop {{
  position: absolute; inset: 0; background: rgba(0,0,0,0.45);
  display: flex; align-items: center; justify-content: center;
}}
.modal-card {{
  width: 460px; background: var(--surface); border: 2px solid var(--accent);
  border-radius: 12px; padding: 22px; display: flex; flex-direction: column; gap: 14px;
  box-shadow: 0 12px 32px rgba(0,0,0,0.32);
}}
.chk-row {{
  display: flex; align-items: center; gap: 12px; padding: 10px 14px;
  border: 1.5px solid var(--border); border-radius: var(--radius);
  background: var(--surface); cursor: pointer;
}}
.chk-box {{
  width: 20px; height: 20px; border-radius: 5px; border: 2px solid var(--border);
  display: flex; align-items: center; justify-content: center; font-weight: 900; font-size: 13px;
}}
.chk-box.on {{ background: var(--accent); border-color: var(--accent); color: var(--accent-fg); }}
"""


def _sample_click_action(
    rng: random.Random,
    uid: str,
    dom_boxes: dict[str, BBox],
    mode_id: str | None = None,
    inset: float = 0.14,
) -> tuple[SmAction, SmValidAction]:
    box = dom_boxes[uid]
    x0, y0, x1, y1 = box
    ix = (x1 - x0) * inset
    iy = (y1 - y0) * inset
    px = rng.uniform(x0 + ix, x1 - ix)
    py = rng.uniform(y0 + iy, y1 - iy)
    cx, cy = bbox_center(box)
    return (
        SmAction(type="click", x=px, y=py),
        SmValidAction(type="click", mode_id=mode_id or uid, bbox=box, point=(cx, cy)),
    )


def _make_type_action(
    instruction: str,
    text: str,
    span_computer: SpanComputer,
    mode_id: str = "type_target",
) -> tuple[SmAction, SmValidAction]:
    s0, s1 = span_computer(instruction, text)
    if s0 <= 0 or s1 < s0:
        raise ValueError(f"Non-extractable TYPE text {text!r} in instruction {instruction!r} -> ({s0}, {s1})")
    return (
        SmAction(type="type", text=text, span_start=s0, span_end=s1),
        SmValidAction(type="type", mode_id=mode_id, text=text, span_start=s0, span_end=s1),
    )


def _wrap_html(theme: str, title: str, badge: str, body_html: str) -> str:
    esc = html_lib.escape
    tcss = MD_THEME_CSS[theme]
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{tcss}{_SHARED_CSS}</style></head>"
        f"<body><div class='shell'>"
        f"<div class='topbar'><span>{esc(title)}</span><span class='topbar-sub'>{esc(badge)}</span></div>"
        f"<div class='body' style='position:relative;'>{body_html}</div>"
        f"</div></body></html>"
    )


def _input_html(uid: str, value: str, placeholder: str, focused: bool) -> str:
    esc = html_lib.escape
    cls = "fake-input focused" if focused else "fake-input"
    inner = (esc(value) + ("<span class='caret'></span>" if focused else "")) if value else (
        ("<span class='caret'></span>" if focused else f"<span class='ph'>{esc(placeholder)}</span>")
    )
    return f"<div class='{cls}' data-uid='{uid}'>{inner}</div>"


class BaseMdWebApp:
    """Base deterministic state machine for Pillar-2 long-horizon web apps."""

    family: str = ""

    def __init__(self, seed: int, theme: str) -> None:
        self.seed = int(seed)
        self.theme = theme
        self.rng = random.Random(seed * 31337 + 19)
        self.instruction: str = ""
        self.done: bool = False

    def render_html(self) -> str:
        raise NotImplementedError

    def oracle_step(
        self,
        dom_boxes: dict[str, BBox],
        span_computer: SpanComputer,
    ) -> tuple[SmAction, list[SmValidAction], bool, str]:
        """Return (chosen_action, valid_actions, requires_focus_click, subtype)."""
        raise NotImplementedError

    def apply(self, action: SmAction, hit_uid: str) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# App 1: md_project_board (Kanban Issue Tracker, 9 steps)
# ---------------------------------------------------------------------------
class MdProjectBoardApp(BaseMdWebApp):
    family = "md_project_board"

    def __init__(self, seed: int, theme: str) -> None:
        super().__init__(seed, theme)
        pool = list(MD_TICKET_TITLES)
        self.rng.shuffle(pool)
        self.tickets = [
            {"id": f"SG-{210 + i}", "title": t, "status": self.rng.choice(["Backlog", "In Progress"])}
            for i, t in enumerate(pool[:6])
        ]
        self.target = self.tickets[self.rng.randrange(len(self.tickets))]
        self.target_status = self.rng.choice(["In Review", "Approved", "Shipped"])
        self.comment_val = self.rng.choice(MD_COMMENTS)
        self.query_key = self.target["title"]
        self.use_enter_search = self.rng.random() < 0.35

        self.page = "board"  # "board" | "detail" | "saved"
        self.search_text = ""
        self.applied_query = ""
        self.comment_text = ""
        self.focused = ""  # "" | "search" | "comment"
        self.current_status = self.target["status"]
        self.instruction = (
            f"Search SprintGrid for '{self.query_key}', open the issue, set status to "
            f"'{self.target_status}', add comment '{self.comment_val}', and save."
        )

    def _visible_tickets(self) -> list[dict[str, str]]:
        if not self.applied_query:
            # Show 4 distractors first so searching is genuinely required
            return [t for t in self.tickets if t["id"] != self.target["id"]][:4]
        q = self.applied_query.lower()
        return [t for t in self.tickets if q in t["title"].lower()]

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.page == "board":
            rows = []
            for t in self._visible_tickets():
                rows.append(
                    f"<div class='list-item' data-uid='tkt_{t['id']}'>"
                    f"<div><b>{t['id']}</b> &nbsp; {esc(t['title'])}</div>"
                    f"<span class='pill'>{esc(t['status'])}</span></div>"
                )
            body = (
                f"<div class='card col'>"
                f"<div class='row'>{_input_html('input_search', self.search_text, 'Filter issues by title...', self.focused == 'search')}"
                f"<button class='btn' data-uid='btn_search'>Find Issue</button></div>"
                f"</div>"
                f"<div class='col' style='gap:9px;'>{''.join(rows)}</div>"
            )
        elif self.page == "detail":
            statuses = ["Backlog", "In Progress", "In Review", "Approved", "Shipped"]
            s_btns = "".join(
                f"<button class='btn-ghost{' active' if s == self.current_status else ''}' "
                f"data-uid='st_{s.lower().replace(' ', '_')}'>{esc(s)}</button>"
                for s in statuses
            )
            body = (
                f"<div class='card col' style='gap:14px;'>"
                f"<div class='row' style='justify-content:space-between;'>"
                f"<h3>{self.target['id']}: {esc(self.target['title'])}</h3>"
                f"<span class='pill'>Current: {esc(self.current_status)}</span></div>"
                f"<div class='col'><label style='font-weight:700;'>Update Status</label>"
                f"<div class='row'>{s_btns}</div></div>"
                f"<div class='col'><label style='font-weight:700;'>Engineering Comment</label>"
                f"{_input_html('input_comment', self.comment_text, 'Add status update note...', self.focused == 'comment')}</div>"
                f"<div class='row' style='justify-content:flex-end;'>"
                f"<button class='btn btn-ok' data-uid='btn_save'>Save Issue</button></div>"
                f"</div>"
            )
        else:
            body = (
                f"<div class='done-box'><div class='done-badge'>ISSUE UPDATED</div>"
                f"<h3>{self.target['id']} moved to {esc(self.current_status)}</h3>"
                f"<p>Comment recorded: <b>{esc(self.comment_text)}</b></p></div>"
            )
        return _wrap_html(self.theme, "SprintGrid Issues", f"Board · #{self.seed % 997}", body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.page == "saved":
            a = SmAction(type="done")
            return a, [SmValidAction(type="done", mode_id="done")], False, "done"
        if self.page == "board":
            if not self.applied_query:
                if self.search_text != self.query_key:
                    if self.focused != "search":
                        a, v = _sample_click_action(self.rng, "input_search", dom_boxes)
                        return a, [v], True, "focus_search"
                    a, v = _make_type_action(self.instruction, self.query_key, span_computer)
                    return a, [v], False, "type_search"
                c_a, c_v = _sample_click_action(self.rng, "btn_search", dom_boxes)
                k_a = SmAction(type="key", key="enter")
                k_v = SmValidAction(type="key", mode_id="key_enter", key="enter")
                if self.use_enter_search:
                    return k_a, [k_v, c_v], False, "submit_enter"
                return c_a, [c_v, k_v], False, "submit_click"
            uid = f"tkt_{self.target['id']}"
            a, v = _sample_click_action(self.rng, uid, dom_boxes)
            return a, [v], False, "open_issue"

        # detail page
        if self.current_status != self.target_status:
            uid = f"st_{self.target_status.lower().replace(' ', '_')}"
            a, v = _sample_click_action(self.rng, uid, dom_boxes)
            return a, [v], False, "set_status"
        if self.comment_text != self.comment_val:
            if self.focused != "comment":
                a, v = _sample_click_action(self.rng, "input_comment", dom_boxes)
                return a, [v], True, "focus_comment"
            a, v = _make_type_action(self.instruction, self.comment_val, span_computer)
            return a, [v], False, "type_comment"
        a, v = _sample_click_action(self.rng, "btn_save", dom_boxes)
        return a, [v], False, "save_issue"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
        elif action.type == "click":
            if hit_uid == "input_search":
                self.focused = "search"
            elif hit_uid == "btn_search":
                self.applied_query = self.search_text.strip()
                self.focused = ""
            elif hit_uid == f"tkt_{self.target['id']}":
                self.page = "detail"
                self.focused = ""
            elif hit_uid.startswith("st_"):
                st_map = {
                    "st_backlog": "Backlog",
                    "st_in_progress": "In Progress",
                    "st_in_review": "In Review",
                    "st_approved": "Approved",
                    "st_shipped": "Shipped",
                }
                if hit_uid in st_map:
                    self.current_status = st_map[hit_uid]
            elif hit_uid == "input_comment":
                self.focused = "comment"
            elif hit_uid == "btn_save":
                self.page = "saved"
                self.focused = ""
        elif action.type == "type":
            if self.focused == "search":
                self.search_text = action.text
            elif self.focused == "comment":
                self.comment_text = action.text
        elif action.type == "key" and action.key == "enter" and self.page == "board":
            self.applied_query = self.search_text.strip()
            self.focused = ""


# ---------------------------------------------------------------------------
# App 2: md_booking_wizard (Multi-Page Workspace Booking w/ Scroll, 10-12 steps)
# ---------------------------------------------------------------------------
class MdBookingWizardApp(BaseMdWebApp):
    family = "md_booking_wizard"

    def __init__(self, seed: int, theme: str) -> None:
        super().__init__(seed, theme)
        self.city = self.rng.choice(MD_CITIES)
        rooms = list(MD_ROOMS)
        self.rng.shuffle(rooms)
        self.rooms = rooms  # 12 rooms, 4 visible at a time -> scroll needed for index >= 4!
        self.target_idx = self.rng.randint(5, 10)
        self.target_room = self.rooms[self.target_idx]
        self.email = self.rng.choice(MD_EMAILS)

        self.page = "search"  # "search" | "rooms" | "guest" | "confirmed"
        self.city_text = ""
        self.email_text = ""
        self.focused = ""
        self.scroll_top = 0  # index of first visible room (0..8)
        self.instruction = (
            f"Find workspaces in '{self.city}', scroll to book '{self.target_room}', "
            f"enter guest email '{self.email}', and confirm the booking."
        )

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.page == "search":
            body = (
                f"<div class='card col' style='margin:auto;width:620px;gap:14px;'>"
                f"<h2>Workspace Reservation</h2>"
                f"<p style='color:var(--muted);'>Enter a hub city to browse available studios and meeting pods.</p>"
                f"<label style='font-weight:700;'>Hub City</label>"
                f"<div class='row'>{_input_html('input_city', self.city_text, 'e.g. Lisbon, Vienna...', self.focused == 'city')}"
                f"<button class='btn' data-uid='btn_find'>Search Spaces</button></div></div>"
            )
        elif self.page == "rooms":
            vis = self.rooms[self.scroll_top : self.scroll_top + 4]
            cards = "".join(
                f"<div class='list-item' data-uid='room_{self.scroll_top + i}'>"
                f"<div><b>{esc(r)}</b><div style='font-size:12px;color:var(--muted);'>{esc(self.city)} Hub · Fiber Wi-Fi</div></div>"
                f"<span class='btn' style='height:32px;padding:0 14px;'>Select</span></div>"
                for i, r in enumerate(vis)
            )
            thumb_top = int(round(100.0 * self.scroll_top / max(1, len(self.rooms) - 4) * 0.65))
            body = (
                f"<div class='row' style='justify-content:space-between;'>"
                f"<h3>Available in {esc(self.city)}</h3>"
                f"<span class='pill'>Showing {self.scroll_top + 1}-{self.scroll_top + len(vis)} of {len(self.rooms)} (scroll)</span></div>"
                f"<div class='row' style='flex:1;align-items:stretch;'>"
                f"<div class='col' style='flex:1;gap:10px;'>{cards}</div>"
                f"<div class='scroll-track'><div class='scroll-thumb' style='top:{thumb_top}%;height:34%;'></div></div>"
                f"</div>"
            )
        elif self.page == "guest":
            body = (
                f"<div class='card col' style='margin:auto;width:600px;gap:14px;'>"
                f"<h3>Confirm: {esc(self.target_room)} ({esc(self.city)})</h3>"
                f"<label style='font-weight:700;'>Guest Confirmation Email</label>"
                f"{_input_html('input_email', self.email_text, 'name@company.example', self.focused == 'email')}"
                f"<button class='btn btn-ok' data-uid='btn_confirm'>Confirm Booking</button></div>"
            )
        else:
            body = (
                f"<div class='done-box'><div class='done-badge'>BOOKING CONFIRMED</div>"
                f"<h3>{esc(self.target_room)} reserved in {esc(self.city)}</h3>"
                f"<p>Pass sent to <b>{esc(self.email_text)}</b>.</p></div>"
            )
        return _wrap_html(self.theme, "DeskSpace Booking", f"Step: {self.page.upper()} · #{self.seed % 9997}", body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.page == "confirmed":
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if self.page == "search":
            if self.city_text != self.city:
                if self.focused != "city":
                    a, v = _sample_click_action(self.rng, "input_city", dom_boxes)
                    return a, [v], True, "focus_city"
                a, v = _make_type_action(self.instruction, self.city, span_computer)
                return a, [v], False, "type_city"
            c_a, c_v = _sample_click_action(self.rng, "btn_find", dom_boxes)
            k_v = SmValidAction(type="key", mode_id="key_enter", key="enter")
            return c_a, [c_v, k_v], False, "submit_city"
        if self.page == "rooms":
            if self.scroll_top <= self.target_idx < self.scroll_top + 4:
                a, v = _sample_click_action(self.rng, f"room_{self.target_idx}", dom_boxes)
                return a, [v], False, "select_room"
            dy = 0.55 if self.target_idx >= self.scroll_top + 4 else -0.55
            s_dir = 1 if dy > 0 else -1
            return (
                SmAction(type="scroll", scroll_dy=dy),
                [SmValidAction(type="scroll", mode_id="scroll_rooms", scroll_dir=s_dir)],
                False,
                "scroll_down" if dy > 0 else "scroll_up",
            )
        # guest page
        if self.email_text != self.email:
            if self.focused != "email":
                a, v = _sample_click_action(self.rng, "input_email", dom_boxes)
                return a, [v], True, "focus_email"
            a, v = _make_type_action(self.instruction, self.email, span_computer)
            return a, [v], False, "type_email"
        a, v = _sample_click_action(self.rng, "btn_confirm", dom_boxes)
        return a, [v], False, "confirm_booking"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
        elif action.type == "click":
            if hit_uid == "input_city":
                self.focused = "city"
            elif hit_uid == "btn_find":
                self.page = "rooms"
                self.focused = ""
            elif hit_uid == f"room_{self.target_idx}":
                self.page = "guest"
                self.focused = ""
            elif hit_uid == "input_email":
                self.focused = "email"
            elif hit_uid == "btn_confirm":
                self.page = "confirmed"
                self.focused = ""
        elif action.type == "type":
            if self.focused == "city":
                self.city_text = action.text
            elif self.focused == "email":
                self.email_text = action.text
        elif action.type == "key" and action.key == "enter" and self.page == "search":
            self.page = "rooms"
            self.focused = ""
        elif action.type == "scroll" and self.page == "rooms":
            step = 3 if action.scroll_dy > 0 else -3
            self.scroll_top = max(0, min(len(self.rooms) - 4, self.scroll_top + step))


# ---------------------------------------------------------------------------
# App 3: md_scroll_directory (Bidirectional Scroll + Overshoot Recovery, 6-10 steps)
# ---------------------------------------------------------------------------
class MdScrollDirectoryApp(BaseMdWebApp):
    family = "md_scroll_directory"

    def __init__(self, seed: int, theme: str) -> None:
        super().__init__(seed, theme)
        items = list(MD_DIRECTORY_ITEMS)
        self.rng.shuffle(items)
        self.items = items  # 24 services, 6 visible at a time
        self.action_verb = self.rng.choice(["Restart", "Inspect", "Escalate", "Archive"])
        regime = self.rng.choices(["down_normal", "up_recovery", "overshoot_recover"], weights=[0.40, 0.35, 0.25])[0]
        self.regime = regime
        self._did_overshoot = False

        if regime == "down_normal":
            self.scroll_top = 0
            self.target_idx = self.rng.randint(10, 21)
        elif regime == "up_recovery":
            self.scroll_top = self.rng.randint(14, 18)
            self.target_idx = self.rng.randint(1, 7)
        else:
            self.scroll_top = 0
            self.target_idx = self.rng.randint(6, 9)

        self.target_name = self.items[self.target_idx]
        self.page = "list"  # "list" | "detail" | "modal" | "done"
        self.instruction = (
            f"Scroll the ServiceMesh directory to open '{self.target_name}', "
            f"click '{self.action_verb}', and confirm the operation."
        )

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.page == "list":
            vis = self.items[self.scroll_top : self.scroll_top + 6]
            rows = "".join(
                f"<div class='list-item' style='padding:9px 14px;' data-uid='svc_{self.scroll_top + i}'>"
                f"<span><b>#{self.scroll_top + i + 1:02d}</b> &nbsp; {esc(name)}</span>"
                f"<span class='pill'>Healthy</span></div>"
                for i, name in enumerate(vis)
            )
            thumb_top = int(round(100.0 * self.scroll_top / max(1, len(self.items) - 6) * 0.72))
            hint = "Scroll up or down to locate target"
            if self.scroll_top > 0 and self.target_idx < self.scroll_top:
                hint = "Scrolled past top rows — scroll UP to reach earlier items"
            elif self.target_idx >= self.scroll_top + 6:
                hint = "More services below — scroll DOWN to browse"
            body = (
                f"<div class='row' style='justify-content:space-between;'>"
                f"<h3>ServiceMesh Directory ({len(self.items)} services)</h3>"
                f"<span class='pill'>Rows {self.scroll_top + 1}-{self.scroll_top + len(vis)} / {len(self.items)}</span></div>"
                f"<div style='font-size:12px;color:var(--muted);'>{hint}</div>"
                f"<div class='row' style='flex:1;align-items:stretch;'>"
                f"<div class='col' style='flex:1;gap:7px;'>{rows}</div>"
                f"<div class='scroll-track'><div class='scroll-thumb' style='top:{thumb_top}%;height:26%;'></div></div>"
                f"</div>"
            )
        elif self.page in ("detail", "modal"):
            btns = "".join(
                f"<button class='btn{' btn-ok' if v == self.action_verb else ''}' data-uid='act_{v.lower()}'>{v}</button>"
                for v in ("Inspect", "Restart", "Escalate", "Archive")
            )
            modal_html = ""
            if self.page == "modal":
                modal_html = (
                    f"<div class='modal-backdrop'><div class='modal-card'>"
                    f"<h3>Confirm {self.action_verb}</h3>"
                    f"<p>Proceed with <b>{self.action_verb}</b> on <b>{esc(self.target_name)}</b>?</p>"
                    f"<div class='row' style='justify-content:flex-end;'>"
                    f"<button class='btn-ghost' data-uid='btn_cancel'>Cancel</button>"
                    f"<button class='btn btn-ok' data-uid='btn_confirm'>Confirm</button>"
                    f"</div></div></div>"
                )
            body = (
                f"<div class='card col' style='gap:16px;'>"
                f"<h2>{esc(self.target_name)}</h2>"
                f"<p style='color:var(--muted);'>Service Index #{self.target_idx + 1:02d} · Region us-west-2 · Status Online</p>"
                f"<div class='row'>{btns}</div></div>{modal_html}"
            )
        else:
            body = (
                f"<div class='done-box'><div class='done-badge'>OPERATION COMPLETE</div>"
                f"<h3>{self.action_verb} completed for {esc(self.target_name)}</h3></div>"
            )
        return _wrap_html(self.theme, "ServiceMesh Ops", f"Mode: {self.regime} · #{self.seed % 9997}", body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.page == "done":
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if self.page == "list":
            if self.regime == "overshoot_recover" and not self._did_overshoot and self.scroll_top == 0:
                # Realistic initial scroll down that overshoots past target -> forces subsequent scroll UP recovery!
                return (
                    SmAction(type="scroll", scroll_dy=0.72),
                    [SmValidAction(type="scroll", mode_id="scroll_down", scroll_dir=1)],
                    False,
                    "scroll_down_overshoot",
                )
            if self.scroll_top <= self.target_idx < self.scroll_top + 6:
                a, v = _sample_click_action(self.rng, f"svc_{self.target_idx}", dom_boxes)
                return a, [v], False, "click_target_row"
            if self.target_idx >= self.scroll_top + 6:
                dist = self.target_idx - (self.scroll_top + 5)
                dy = round(min(0.68, max(0.35, 0.28 + 0.06 * dist)), 3)
                return (
                    SmAction(type="scroll", scroll_dy=dy),
                    [SmValidAction(type="scroll", mode_id="scroll_down", scroll_dir=1)],
                    False,
                    "scroll_down",
                )
            dist = self.scroll_top - self.target_idx
            dy = round(-min(0.68, max(0.35, 0.28 + 0.06 * dist)), 3)
            return (
                SmAction(type="scroll", scroll_dy=dy),
                [SmValidAction(type="scroll", mode_id="scroll_up", scroll_dir=-1)],
                False,
                "scroll_up_recovery",
            )
        if self.page == "detail":
            a, v = _sample_click_action(self.rng, f"act_{self.action_verb.lower()}", dom_boxes)
            return a, [v], False, "click_action"
        a, v = _sample_click_action(self.rng, "btn_confirm", dom_boxes)
        return a, [v], False, "confirm_modal"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
        elif action.type == "scroll" and self.page == "list":
            if self.regime == "overshoot_recover" and not self._did_overshoot and action.scroll_dy > 0:
                self._did_overshoot = True
                # Jump cleanly past target_idx so next step requires scroll UP!
                self.scroll_top = min(len(self.items) - 6, self.target_idx + 4)
            else:
                delta_rows = max(2, min(6, int(round(abs(action.scroll_dy) * 8))))
                if action.scroll_dy < 0:
                    delta_rows = -delta_rows
                self.scroll_top = max(0, min(len(self.items) - 6, self.scroll_top + delta_rows))
        elif action.type == "click":
            if hit_uid == f"svc_{self.target_idx}":
                self.page = "detail"
            elif hit_uid == f"act_{self.action_verb.lower()}":
                self.page = "modal"
            elif hit_uid == "btn_confirm":
                self.page = "done"


# ---------------------------------------------------------------------------
# App 4: md_multi_form_tabs (3-Tab Admin Console w/ Multimodal Checkboxes, 9-10 steps)
# ---------------------------------------------------------------------------
class MdMultiFormTabsApp(BaseMdWebApp):
    family = "md_multi_form_tabs"

    def __init__(self, seed: int, theme: str) -> None:
        super().__init__(seed, theme)
        self.target_tab = self.rng.choice(["Network", "Alerts"])
        vals = self.rng.sample(MD_FORM_VALUES, 2)
        self.val1, self.val2 = vals[0], vals[1]
        self.flags = ["Strict TLS", "Auto Failover", "Audit Trail", "Digest Sync"]
        self.req_flags = self.rng.sample(self.flags, 2)
        self.checked: set[str] = set()
        self.tab = "General"
        self.text1 = ""
        self.text2 = ""
        self.focused = ""
        self.saved = False
        self.instruction = (
            f"Open the '{self.target_tab}' tab in ClusterConfig, set Primary ID to '{self.val1}', "
            f"set Policy Tag to '{self.val2}', enable '{self.req_flags[0]}' and '{self.req_flags[1]}', and click Apply."
        )

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.saved:
            body = (
                f"<div class='done-box'><div class='done-badge'>SETTINGS APPLIED</div>"
                f"<h3>{self.target_tab} saved: {esc(self.text1)} / {esc(self.text2)}</h3></div>"
            )
            return _wrap_html(self.theme, "ClusterConfig Admin", "Saved", body)

        tabs_html = "".join(
            f"<button class='btn-ghost{' active' if t == self.tab else ''}' data-uid='tab_{t.lower()}'>{t}</button>"
            for t in ("General", "Network", "Alerts")
        )
        if self.tab != self.target_tab:
            panel = (
                f"<div class='card col' style='gap:12px;'><h3>{self.tab} Overview</h3>"
                f"<p style='color:var(--muted);'>Select the Network or Alerts tab above to modify cluster parameters.</p></div>"
            )
        else:
            chks = "".join(
                f"<div class='chk-row' data-uid='chk_{i}'>"
                f"<div class='chk-box{' on' if f in self.checked else ''}'>{'✓' if f in self.checked else ''}</div>"
                f"<span>{esc(f)}</span></div>"
                for i, f in enumerate(self.flags)
            )
            panel = (
                f"<div class='card col' style='gap:12px;'>"
                f"<div class='row'>"
                f"<div class='col' style='flex:1;'><label style='font-weight:700;'>Primary ID</label>"
                f"{_input_html('input_f1', self.text1, 'Enter primary identifier...', self.focused == 'f1')}</div>"
                f"<div class='col' style='flex:1;'><label style='font-weight:700;'>Policy Tag</label>"
                f"{_input_html('input_f2', self.text2, 'Enter policy tag...', self.focused == 'f2')}</div></div>"
                f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;'>{chks}</div>"
                f"<div class='row' style='justify-content:flex-end;'>"
                f"<button class='btn btn-ok' data-uid='btn_apply'>Apply Settings</button></div></div>"
            )
        body = f"<div class='row'>{tabs_html}</div>{panel}"
        return _wrap_html(self.theme, "ClusterConfig Admin", f"Tab: {self.tab} · #{self.seed % 9997}", body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.saved:
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if self.tab != self.target_tab:
            a, v = _sample_click_action(self.rng, f"tab_{self.target_tab.lower()}", dom_boxes)
            return a, [v], False, "switch_tab"
        if self.text1 != self.val1:
            if self.focused != "f1":
                a, v = _sample_click_action(self.rng, "input_f1", dom_boxes)
                return a, [v], True, "focus_f1"
            a, v = _make_type_action(self.instruction, self.val1, span_computer)
            return a, [v], False, "type_f1"
        if self.text2 != self.val2:
            if self.focused != "f2":
                a, v = _sample_click_action(self.rng, "input_f2", dom_boxes)
                return a, [v], True, "focus_f2"
            a, v = _make_type_action(self.instruction, self.val2, span_computer)
            return a, [v], False, "type_f2"
        rem_flags = [f for f in self.req_flags if f not in self.checked]
        if rem_flags:
            # Multimodal: all remaining required checkboxes are simultaneously valid!
            valids: list[SmValidAction] = []
            actions: list[SmAction] = []
            for f in rem_flags:
                idx = self.flags.index(f)
                a, v = _sample_click_action(self.rng, f"chk_{idx}", dom_boxes)
                actions.append(a)
                valids.append(v)
            pick = self.rng.randrange(len(actions))
            return actions[pick], valids, False, "toggle_checkbox"
        a, v = _sample_click_action(self.rng, "btn_apply", dom_boxes)
        return a, [v], False, "apply_settings"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
        elif action.type == "click":
            if hit_uid.startswith("tab_"):
                self.tab = hit_uid[4:].capitalize()
                self.focused = ""
            elif hit_uid == "input_f1":
                self.focused = "f1"
            elif hit_uid == "input_f2":
                self.focused = "f2"
            elif hit_uid.startswith("chk_"):
                idx = int(hit_uid[4:])
                f = self.flags[idx]
                if f in self.checked:
                    self.checked.remove(f)
                else:
                    self.checked.add(f)
            elif hit_uid == "btn_apply":
                self.saved = True
        elif action.type == "type":
            if self.focused == "f1":
                self.text1 = action.text
            elif self.focused == "f2":
                self.text2 = action.text


# ---------------------------------------------------------------------------
# App 5: md_file_manager (Cloud Drive Folder -> File -> Rename Modal, 7 steps)
# ---------------------------------------------------------------------------
class MdFileManagerApp(BaseMdWebApp):
    family = "md_file_manager"

    def __init__(self, seed: int, theme: str) -> None:
        super().__init__(seed, theme)
        self.folders = ["Engineering", "Finance", "Operations", "Design"]
        self.target_folder = self.rng.choice(self.folders[1:])
        idx = self.rng.randrange(len(MD_FILES))
        self.target_file = MD_FILES[idx]
        self.new_name = MD_RENAME_TARGETS[idx]
        distractors = [f for i, f in enumerate(MD_FILES) if i != idx]
        self.rng.shuffle(distractors)
        self.folder_files = sorted([self.target_file] + distractors[:4])
        self.home_files = distractors[4:8]

        self.cur_folder = "Engineering"
        self.selected_file = ""
        self.modal_open = False
        self.rename_text = ""
        self.focused = ""
        self.renamed = False
        self.instruction = (
            f"In VaultDrive, open folder '{self.target_folder}', select '{self.target_file}', "
            f"click Rename, type '{self.new_name}', and confirm."
        )

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.renamed:
            body = (
                f"<div class='done-box'><div class='done-badge'>FILE RENAMED</div>"
                f"<h3>{esc(self.target_file)} -> {esc(self.rename_text)}</h3></div>"
            )
            return _wrap_html(self.theme, "VaultDrive Files", self.target_folder, body)

        nav = "".join(
            f"<button class='btn-ghost{' active' if f == self.cur_folder else ''}' "
            f"style='width:100%;text-align:left;' data-uid='fld_{f.lower()}'>{f}</button>"
            for f in self.folders
        )
        cur_files = self.folder_files if self.cur_folder == self.target_folder else self.home_files
        rows = "".join(
            f"<div class='list-item{' selected' if fn == self.selected_file else ''}' data-uid='file_{i}'>"
            f"<span><b>{esc(fn)}</b></span><span class='pill'>Cloud Synced</span></div>"
            for i, fn in enumerate(cur_files)
        )
        modal_html = ""
        if self.modal_open:
            modal_html = (
                f"<div class='modal-backdrop'><div class='modal-card'>"
                f"<h3>Rename File</h3>"
                f"<label style='font-weight:700;'>New Filename</label>"
                f"{_input_html('input_rename', self.rename_text, 'Enter new filename...', self.focused == 'rename')}"
                f"<div class='row' style='justify-content:flex-end;'>"
                f"<button class='btn-ghost' data-uid='btn_cancel'>Cancel</button>"
                f"<button class='btn btn-ok' data-uid='btn_confirm'>Confirm Rename</button></div></div></div>"
            )
        body = (
            f"<div class='row' style='flex:1;align-items:stretch;'>"
            f"<div class='card col' style='width:190px;gap:8px;'><b>Folders</b>{nav}</div>"
            f"<div class='card col' style='flex:1;gap:10px;'>"
            f"<div class='row' style='justify-content:space-between;'><h3>{self.cur_folder}</h3>"
            f"<button class='btn' data-uid='btn_rename'>Rename</button></div>"
            f"<div class='col' style='gap:8px;'>{rows}</div></div></div>{modal_html}"
        )
        return _wrap_html(self.theme, "VaultDrive Files", f"Folder: {self.cur_folder} · #{self.seed % 9997}", body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.renamed:
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if self.cur_folder != self.target_folder:
            a, v = _sample_click_action(self.rng, f"fld_{self.target_folder.lower()}", dom_boxes)
            return a, [v], False, "open_folder"
        if self.selected_file != self.target_file:
            idx = self.folder_files.index(self.target_file)
            a, v = _sample_click_action(self.rng, f"file_{idx}", dom_boxes)
            return a, [v], False, "select_file"
        if not self.modal_open:
            a, v = _sample_click_action(self.rng, "btn_rename", dom_boxes)
            return a, [v], False, "open_rename_modal"
        if self.rename_text != self.new_name:
            if self.focused != "rename":
                a, v = _sample_click_action(self.rng, "input_rename", dom_boxes)
                return a, [v], True, "focus_rename"
            a, v = _make_type_action(self.instruction, self.new_name, span_computer)
            return a, [v], False, "type_rename"
        c_a, c_v = _sample_click_action(self.rng, "btn_confirm", dom_boxes)
        k_v = SmValidAction(type="key", mode_id="key_enter", key="enter")
        return c_a, [c_v, k_v], False, "confirm_rename"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
        elif action.type == "click":
            if hit_uid.startswith("fld_"):
                self.cur_folder = hit_uid[4:].capitalize()
                self.selected_file = ""
            elif hit_uid.startswith("file_"):
                cur_files = self.folder_files if self.cur_folder == self.target_folder else self.home_files
                self.selected_file = cur_files[int(hit_uid[5:])]
            elif hit_uid == "btn_rename" and self.selected_file:
                self.modal_open = True
                self.focused = ""
            elif hit_uid == "input_rename":
                self.focused = "rename"
            elif hit_uid == "btn_confirm":
                self.renamed = True
        elif action.type == "type" and self.focused == "rename":
            self.rename_text = action.text
        elif action.type == "key" and action.key == "enter" and self.modal_open:
            self.renamed = True


# ---------------------------------------------------------------------------
# App 6: md_inbox_triage (Mail Filter -> Open -> Reply -> Send -> Archive, 10 steps)
# ---------------------------------------------------------------------------
class MdInboxTriageApp(BaseMdWebApp):
    family = "md_inbox_triage"

    def __init__(self, seed: int, theme: str) -> None:
        super().__init__(seed, theme)
        senders = list(MD_SENDERS)
        self.rng.shuffle(senders)
        self.msgs = [
            {"id": i, "sender": s, "subject": f"Sync #{300 + i}: Weekly Roadmap"}
            for i, s in enumerate(senders[:6])
        ]
        self.target = self.msgs[self.rng.randrange(len(self.msgs))]
        self.reply_val = self.rng.choice(MD_REPLIES)

        self.filter_text = ""
        self.applied_filter = ""
        self.opened = False
        self.composing = False
        self.reply_text = ""
        self.sent = False
        self.archived = False
        self.focused = ""
        self.instruction = (
            f"Filter RelayMail for '{self.target['sender']}', open their message, click Reply, "
            f"type '{self.reply_val}', send the reply, and archive the thread."
        )

    def _visible_msgs(self) -> list[dict[str, Any]]:
        if not self.applied_filter:
            return [m for m in self.msgs if m["id"] != self.target["id"]][:4]
        q = self.applied_filter.lower()
        return [m for m in self.msgs if q in m["sender"].lower()]

    def render_html(self) -> str:
        esc = html_lib.escape
        if self.archived:
            body = (
                f"<div class='done-box'><div class='done-badge'>THREAD ARCHIVED</div>"
                f"<h3>Replied to {esc(self.target['sender'])} & archived</h3></div>"
            )
            return _wrap_html(self.theme, "RelayMail Inbox", "Zero Inbox", body)

        if not self.opened:
            rows = "".join(
                f"<div class='list-item' data-uid='msg_{m['id']}'>"
                f"<div><b>{esc(m['sender'])}</b> &nbsp; <span style='color:var(--muted);'>{esc(m['subject'])}</span></div>"
                f"<span class='pill'>Unread</span></div>"
                for m in self._visible_msgs()
            )
            body = (
                f"<div class='card row'>{_input_html('input_filter', self.filter_text, 'Filter by sender...', self.focused == 'filter')}"
                f"<button class='btn' data-uid='btn_filter'>Filter</button></div>"
                f"<div class='col' style='gap:9px;'>{rows}</div>"
            )
        else:
            composer = ""
            if self.composing and not self.sent:
                composer = (
                    f"<div class='col' style='margin-top:8px;padding-top:12px;border-top:1.5px solid var(--border);'>"
                    f"<label style='font-weight:700;'>Reply Message</label>"
                    f"{_input_html('input_reply', self.reply_text, 'Write your reply...', self.focused == 'reply')}"
                    f"<div class='row' style='justify-content:flex-end;'>"
                    f"<button class='btn btn-ok' data-uid='btn_send'>Send Reply</button></div></div>"
                )
            sent_note = (
                f"<div class='pill' style='background:var(--success);color:#fff;border:none;'>Reply sent: {esc(self.reply_text)}</div>"
                if self.sent
                else ""
            )
            body = (
                f"<div class='card col' style='gap:12px;'>"
                f"<div class='row' style='justify-content:space-between;'>"
                f"<div><h3>{esc(self.target['subject'])}</h3><div style='color:var(--muted);'>From: {esc(self.target['sender'])}</div></div>"
                f"<div class='row'>"
                f"<button class='btn' data-uid='btn_reply'>Reply</button>"
                f"<button class='btn-ghost' data-uid='btn_archive'>Archive</button></div></div>"
                f"<p>Hi team, please confirm whether the sprint deliverable is ready to move forward this week.</p>"
                f"{sent_note}{composer}</div>"
            )
        return _wrap_html(self.theme, "RelayMail Inbox", f"Messages · #{self.seed % 997}", body)

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.archived:
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if not self.opened:
            if not self.applied_filter:
                if self.filter_text != self.target["sender"]:
                    if self.focused != "filter":
                        a, v = _sample_click_action(self.rng, "input_filter", dom_boxes)
                        return a, [v], True, "focus_filter"
                    a, v = _make_type_action(self.instruction, self.target["sender"], span_computer)
                    return a, [v], False, "type_filter"
                c_a, c_v = _sample_click_action(self.rng, "btn_filter", dom_boxes)
                k_v = SmValidAction(type="key", mode_id="key_enter", key="enter")
                return c_a, [c_v, k_v], False, "submit_filter"
            a, v = _sample_click_action(self.rng, f"msg_{self.target['id']}", dom_boxes)
            return a, [v], False, "open_msg"
        if not self.sent:
            if not self.composing:
                a, v = _sample_click_action(self.rng, "btn_reply", dom_boxes)
                return a, [v], False, "click_reply"
            if self.reply_text != self.reply_val:
                if self.focused != "reply":
                    a, v = _sample_click_action(self.rng, "input_reply", dom_boxes)
                    return a, [v], True, "focus_reply"
                a, v = _make_type_action(self.instruction, self.reply_val, span_computer)
                return a, [v], False, "type_reply"
            a, v = _sample_click_action(self.rng, "btn_send", dom_boxes)
            return a, [v], False, "send_reply"
        a, v = _sample_click_action(self.rng, "btn_archive", dom_boxes)
        return a, [v], False, "archive_thread"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
        elif action.type == "click":
            if hit_uid == "input_filter":
                self.focused = "filter"
            elif hit_uid == "btn_filter":
                self.applied_filter = self.filter_text.strip()
                self.focused = ""
            elif hit_uid == f"msg_{self.target['id']}":
                self.opened = True
                self.focused = ""
            elif hit_uid == "btn_reply":
                self.composing = True
            elif hit_uid == "input_reply":
                self.focused = "reply"
            elif hit_uid == "btn_send":
                self.sent = True
                self.composing = False
                self.focused = ""
            elif hit_uid == "btn_archive":
                self.archived = True
        elif action.type == "type":
            if self.focused == "filter":
                self.filter_text = action.text
            elif self.focused == "reply":
                self.reply_text = action.text
        elif action.type == "key" and action.key == "enter" and not self.opened:
            self.applied_filter = self.filter_text.strip()
            self.focused = ""


_WEB_APP_CLASSES: dict[str, type[BaseMdWebApp]] = {
    "md_project_board": MdProjectBoardApp,
    "md_booking_wizard": MdBookingWizardApp,
    "md_scroll_directory": MdScrollDirectoryApp,
    "md_multi_form_tabs": MdMultiFormTabsApp,
    "md_file_manager": MdFileManagerApp,
    "md_inbox_triage": MdInboxTriageApp,
}


def make_md_web_app(family: str, seed: int, theme: str | None = None) -> BaseMdWebApp:
    if family not in _WEB_APP_CLASSES:
        raise ValueError(f"Unknown Pillar-2 web family {family!r}")
    th = theme or MD_WEB_THEMES[int(seed) % len(MD_WEB_THEMES)]
    return _WEB_APP_CLASSES[family](seed=seed, theme=th)


__all__ = [
    "BaseMdWebApp",
    "MD_THEME_CSS",
    "MdBookingWizardApp",
    "MdFileManagerApp",
    "MdInboxTriageApp",
    "MdMultiFormTabsApp",
    "MdProjectBoardApp",
    "MdScrollDirectoryApp",
    "make_md_web_app",
]
