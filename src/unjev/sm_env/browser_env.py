"""Headless Playwright Chromium interactive environment (640x384) + live DOM Markov oracle."""

from __future__ import annotations

import io
import random
from typing import Any, Callable

from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from unjev.env.minesweeper import find_deducible_safe_cells
from unjev.env.schema import MinesweeperBoard
from unjev.sm_env.schema import (
    BBox,
    SM_HEIGHT,
    SM_WIDTH,
    SmAction,
    SmEpisodeSpec,
    SmValidAction,
)
from unjev.sm_env.web_apps import render_episode_html

SpanComputer = Callable[[str, str], tuple[int, int]]

_PW_KEY_MAP: dict[str, str] = {
    "enter": "Enter",
    "tab": "Tab",
    "escape": "Escape",
    "backspace": "Backspace",
    "back": "Alt+ArrowLeft",
}


class PlaywrightBrowserEnv:
    """Fast, deterministic headless Chromium 640x384 environment reusing one browser across episodes."""

    def __init__(self, width: int = SM_WIDTH, height: int = SM_HEIGHT) -> None:
        self.width = int(width)
        self.height = int(height)
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._current_ep: SmEpisodeSpec | None = None

    def start(self) -> "PlaywrightBrowserEnv":
        if self._page is not None:
            return self
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=True,
            args=["--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage"],
        )
        self._context = self._browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
        )
        self._page = self._context.new_page()
        return self

    def close(self) -> None:
        try:
            if self._context is not None:
                self._context.close()
            if self._browser is not None:
                self._browser.close()
            if self._pw is not None:
                self._pw.stop()
        finally:
            self._page = None
            self._context = None
            self._browser = None
            self._pw = None

    def __enter__(self) -> "PlaywrightBrowserEnv":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def page(self) -> Page:
        if self._page is None:
            self.start()
        assert self._page is not None
        return self._page

    def reset(self, episode: SmEpisodeSpec) -> tuple[Image.Image, dict[str, Any]]:
        self._current_ep = episode
        html = render_episode_html(episode)
        self.page.goto("about:blank", wait_until="load")
        self.page.set_content(html, wait_until="load")
        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
        return self.screenshot(), self.get_dom_state()

    def screenshot(self) -> Image.Image:
        raw = self.page.screenshot(type="png")
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def get_dom_state(self) -> dict[str, Any]:
        return dict(self.page.evaluate("() => window.__UNJEV_STATE__ ? window.__UNJEV_STATE__() : {goal_met:false, failed:false}"))

    def get_element_bbox(self, uid: str) -> BBox | None:
        """Return normalized [0, 1] bbox for [data-uid=uid] if visible inside viewport, else None."""
        box = self.page.evaluate(
            """(uid) => {
                const el = document.querySelector('[data-uid="' + uid + '"]');
                if (!el) return null;
                const r = el.getBoundingClientRect();
                if (r.width <= 1 || r.height <= 1) return null;
                return {x0: r.left, y0: r.top, x1: r.right, y1: r.bottom};
            }""",
            uid,
        )
        if box is None:
            return None
        # Check visibility inside viewport (allowing slight edge clip for topbar/scroll)
        if box["y1"] <= 46 or box["y0"] >= self.height - 4 or box["x1"] <= 2 or box["x0"] >= self.width - 2:
            # Topbar buttons like close_x sit at y=0..42 -> allow them if not in scroll pane
            if uid not in ("btn_close_x", "btn_modal_x"):
                if box["y1"] <= 46 or box["y0"] >= self.height - 4:
                    return None
        x0 = max(0.0, min(1.0, box["x0"] / float(self.width)))
        y0 = max(0.0, min(1.0, box["y0"] / float(self.height)))
        x1 = max(0.0, min(1.0, box["x1"] / float(self.width)))
        y1 = max(0.0, min(1.0, box["y1"] / float(self.height)))
        if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4:
            return None
        return (x0, y0, x1, y1)

    def get_mine_bboxes(self) -> list[BBox]:
        ep = self._current_ep
        if ep is None or ep.task_family != "web_minesweeper":
            return []
        st = self.get_dom_state()
        mines = st.get("mines") or []
        out: list[BBox] = []
        for r, row in enumerate(mines):
            for c, is_m in enumerate(row):
                if is_m:
                    bb = self.get_element_bbox(f"cell_{r}_{c}")
                    if bb is not None:
                        out.append(bb)
        return out

    def step(self, action: SmAction) -> tuple[Image.Image, dict[str, Any], dict[str, Any]]:
        """Execute SmAction live in headless Chromium and return (image, dom_state, step_info)."""
        st_before = self.get_dom_state()
        event = "noop"
        terminated = False

        if action.type == "done":
            event = "done"
            terminated = True
            return self.screenshot(), st_before, {
                "event": event,
                "goal_satisfied": bool(st_before.get("goal_met", False)),
                "terminated": True,
            }

        if st_before.get("failed", False):
            return self.screenshot(), st_before, {"event": "noop", "goal_satisfied": False, "terminated": True}

        if action.type == "click":
            px = action.x * self.width
            py = action.y * self.height
            # Identify hit data-uid before clicking for clean telemetry
            hit_uid = self.page.evaluate(
                """([x, y]) => {
                    const el = document.elementFromPoint(x, y);
                    const target = el ? el.closest('[data-uid]') : null;
                    return target ? target.dataset.uid : '';
                }""",
                [px, py],
            )
            self.page.mouse.click(px, py)
            event = f"click:{hit_uid}" if hit_uid else "missed_bbox"

        elif action.type == "type":
            has_focus = self.page.evaluate(
                "() => document.activeElement && document.activeElement.tagName === 'INPUT'"
            )
            if not has_focus:
                event = "unfocused_type"
            else:
                # Select all + replace cleanly so retries work identically to MineOS
                self.page.evaluate("() => { if (document.activeElement) document.activeElement.value = ''; }")
                if action.text:
                    self.page.keyboard.type(action.text, delay=0)
                event = "typed"

        elif action.type == "scroll":
            # Move cursor inside viewport center so wheel hits the scrollable container
            self.page.mouse.move(self.width * 0.5, self.height * 0.55)
            delta_y = action.scroll_dy * 320.0
            self.page.mouse.wheel(0, delta_y)
            event = "scroll_down" if action.scroll_dy >= 0 else "scroll_up"

        elif action.type == "key":
            pw_key = _PW_KEY_MAP.get(action.key.lower())
            if pw_key:
                self.page.keyboard.press(pw_key)
                event = f"key:{action.key.lower()}"
            else:
                event = "noop"

        elif action.type == "wait":
            event = "wait"

        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
        st_after = self.get_dom_state()
        if st_after.get("failed", False):
            event = "mine_hit"
            terminated = True
        return self.screenshot(), st_after, {
            "event": event,
            "goal_satisfied": bool(st_after.get("goal_met", False)),
            "terminated": terminated,
        }

    def get_valid_actions(
        self,
        episode: SmEpisodeSpec,
        span_computer: SpanComputer | None = None,
    ) -> list[SmValidAction]:
        """Exact live DOM Markov oracle returning ALL optimal valid actions for the current Chromium frame."""
        st = self.get_dom_state()
        if st.get("failed", False):
            return []
        if st.get("goal_met", False):
            return [SmValidAction(type="done", mode_id="done")]

        cfg = episode.app_config
        fam = cfg["family"]

        def _span(txt: str) -> tuple[int, int]:
            if span_computer is not None:
                return span_computer(episode.instruction, txt)
            return (0, 0)

        if fam == "web_form_submit":
            inputs = st.get("inputs", [])
            target_inp = next((i for i in inputs if i["label"] == cfg["target_field"]), None)
            if target_inp is None:
                return []
            if target_inp["value"].strip().lower() != cfg["target_text"].strip().lower():
                bb = self.get_element_bbox(target_inp["uid"]) or (0.0, 0.0, 0.0, 0.0)
                if target_inp["focused"]:
                    s0, s1 = _span(cfg["target_text"])
                    return [SmValidAction(
                        type="type",
                        mode_id=f"type_{target_inp['uid']}",
                        widget_id=target_inp["uid"],
                        widget_label=target_inp["label"],
                        bbox=bb,
                        text=cfg["target_text"],
                        span_start=s0,
                        span_end=s1,
                    )]
                return [SmValidAction(
                    type="click",
                    mode_id=f"focus_{target_inp['uid']}",
                    widget_id=target_inp["uid"],
                    widget_label=target_inp["label"],
                    bbox=bb,
                )]
            sub_uid = f"btn_{cfg['submit_label'].lower()}"
            sub_bb = self.get_element_bbox(sub_uid) or (0.0, 0.0, 0.0, 0.0)
            return [SmValidAction(
                type="click",
                mode_id=f"click_{sub_uid}",
                widget_id=sub_uid,
                widget_label=cfg["submit_label"],
                bbox=sub_bb,
            )]

        if fam == "web_search_enter":
            bb = self.get_element_bbox("input_search") or (0.0, 0.0, 0.0, 0.0)
            val = str(st.get("value", "")).strip().lower()
            tgt = cfg["target_text"].strip().lower()
            if val != tgt:
                if st.get("focused", False):
                    s0, s1 = _span(cfg["target_text"])
                    return [SmValidAction(
                        type="type",
                        mode_id="type_search",
                        widget_id="input_search",
                        widget_label="Search",
                        bbox=bb,
                        text=cfg["target_text"],
                        span_start=s0,
                        span_end=s1,
                    )]
                return [SmValidAction(
                    type="click",
                    mode_id="focus_search",
                    widget_id="input_search",
                    widget_label="Search",
                    bbox=bb,
                )]
            return [SmValidAction(type="key", mode_id="key_enter", key="enter")]

        if fam == "web_scroll_click":
            uid = f"btn_item_{cfg['target_idx']}"
            # Check strict comfortable visibility inside the scroll viewport (y in 52..368)
            rect = self.page.evaluate(
                """(uid) => {
                    const el = document.querySelector('[data-uid="' + uid + '"]');
                    if (!el) return null;
                    const r = el.getBoundingClientRect();
                    return {x0: r.left, y0: r.top, x1: r.right, y1: r.bottom};
                }""",
                uid,
            )
            if rect is not None and rect["y0"] >= 48 and rect["y1"] <= self.height - 8:
                bb = (
                    rect["x0"] / float(self.width),
                    rect["y0"] / float(self.height),
                    rect["x1"] / float(self.width),
                    rect["y1"] / float(self.height),
                )
                return [SmValidAction(
                    type="click",
                    mode_id=f"click_{uid}",
                    widget_id=uid,
                    widget_label=cfg["target_item"],
                    bbox=bb,
                )]
            direction = -1 if (rect is not None and rect["y0"] < 48) else 1
            return [SmValidAction(type="scroll", mode_id="scroll_down" if direction > 0 else "scroll_up", scroll_dir=direction)]

        if fam == "web_modal_dialog":
            if cfg["subtype"] == "modal_multitarget":
                out: list[SmValidAction] = []
                for uid in cfg["valid_uids"]:
                    bb = self.get_element_bbox(uid)
                    if bb is not None:
                        out.append(SmValidAction(type="click", mode_id=f"click_{uid}", widget_id=uid, bbox=bb))
                return out
            # modal_confirm_type
            bb = self.get_element_bbox("input_verify") or (0.0, 0.0, 0.0, 0.0)
            if str(st.get("value", "")).strip().lower() != cfg["target_text"].strip().lower():
                if st.get("focused", False):
                    s0, s1 = _span(cfg["target_text"])
                    return [SmValidAction(
                        type="type",
                        mode_id="type_verify",
                        widget_id="input_verify",
                        widget_label="Verification",
                        bbox=bb,
                        text=cfg["target_text"],
                        span_start=s0,
                        span_end=s1,
                    )]
                return [SmValidAction(type="click", mode_id="focus_verify", widget_id="input_verify", bbox=bb)]
            sub_bb = self.get_element_bbox("btn_confirm") or (0.0, 0.0, 0.0, 0.0)
            return [SmValidAction(type="click", mode_id="click_confirm", widget_id="btn_confirm", bbox=sub_bb)]

        if fam == "web_settings_multi":
            checked = set(st.get("checked", []))
            out = []
            for idx, item in enumerate(cfg["items"]):
                if item in cfg["target_items"] and item not in checked:
                    uid = f"chk_{idx}"
                    bb = self.get_element_bbox(uid)
                    if bb is not None:
                        out.append(SmValidAction(type="click", mode_id=f"check_{uid}", widget_id=uid, widget_label=item, bbox=bb))
            return out

        if fam == "web_minesweeper":
            board = MinesweeperBoard(
                rows=int(st["rows"]),
                cols=int(st["cols"]),
                board_bbox=(0.0, 0.0, 1.0, 1.0),
                mines=st["mines"],
                revealed=st["revealed"],
                flagged=st["flagged"],
                clues=st["clues"],
                status=str(st["status"]),
            )
            allow_subset = bool(cfg.get("deduce_mode", False))
            safe = find_deducible_safe_cells(board, allow_subset=allow_subset)
            if not safe:
                safe = find_deducible_safe_cells(board, allow_subset=True)
            out = []
            for r, c in safe:
                uid = f"cell_{r}_{c}"
                bb = self.get_element_bbox(uid)
                if bb is not None:
                    out.append(SmValidAction(type="click", mode_id=uid, widget_id=uid, widget_label=f"Tile({r},{c})", bbox=bb))
            return out

        return []


def sample_sm_action_from_valid(rng: random.Random, valid: SmValidAction, inset_frac: float = 0.14) -> SmAction:
    if valid.type == "click":
        if valid.has_bbox():
            x0, y0, x1, y1 = valid.bbox
            ix = (x1 - x0) * inset_frac
            iy = (y1 - y0) * inset_frac
            return SmAction(type="click", x=rng.uniform(x0 + ix, x1 - ix), y=rng.uniform(y0 + iy, y1 - iy))
        if valid.point is not None:
            return SmAction(type="click", x=valid.point[0], y=valid.point[1])
        return SmAction(type="click", x=0.5, y=0.5)
    if valid.type == "type":
        return SmAction(type="type", text=valid.text, span_start=valid.span_start, span_end=valid.span_end)
    if valid.type == "scroll":
        mag = rng.uniform(0.55, 0.85)
        dy = mag if valid.scroll_dir >= 0 else -mag
        return SmAction(type="scroll", scroll_dy=dy)
    if valid.type == "key":
        return SmAction(type="key", key=valid.key)
    if valid.type == "wait":
        return SmAction(type="wait")
    return SmAction(type="done")
