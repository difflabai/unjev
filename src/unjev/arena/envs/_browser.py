"""Shared headless Playwright Chromium 960x576 host for Arena environments."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH

_PW_KEY_MAP: dict[str, str] = {
    "enter": "Enter",
    "return": "Enter",
    "tab": "Tab",
    "escape": "Escape",
    "esc": "Escape",
    "backspace": "Backspace",
    "back": "Alt+ArrowLeft",
    "space": "Space",
    " ": "Space",
    "arrowup": "ArrowUp",
    "up": "ArrowUp",
}


class ArenaBrowserHost:
    """Fast deterministic headless Chromium host rendering crisp 960x576 RGB frames."""

    def __init__(self, width: int = ARENA_WIDTH, height: int = ARENA_HEIGHT) -> None:
        self.width = int(width)
        self.height = int(height)
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None

    def start(self) -> "ArenaBrowserHost":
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

    def __enter__(self) -> "ArenaBrowserHost":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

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

    @property
    def page(self) -> Page:
        if self._page is None:
            self.start()
        assert self._page is not None
        return self._page

    def load_html(self, html: str, *, reset_blank: bool = True) -> None:
        if reset_blank:
            self.page.goto("about:blank", wait_until="load")
        self.page.set_content(html, wait_until="load")
        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")

    def screenshot_rgb(self) -> np.ndarray:
        raw = self.page.screenshot(type="png")
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr)

    def hit_test_uid(self, x_norm: float, y_norm: float) -> str:
        px = float(x_norm) * self.width
        py = float(y_norm) * self.height
        uid = self.page.evaluate(
            """([x, y]) => {
                const el = document.elementFromPoint(x, y);
                if (!el) return '';
                const target = el.closest('[data-uid]');
                return target ? (target.dataset.uid || '') : '';
            }""",
            [px, py],
        )
        return str(uid or "")

    def get_element_point_norm(
        self,
        uid: str,
        *,
        rel_x: float = 0.5,
        rel_y: float = 0.5,
        y_px_from_top: float | None = None,
    ) -> tuple[float, float] | None:
        box = self.page.evaluate(
            """([uid, rx, ry, ypx]) => {
                const el = document.querySelector('[data-uid="' + uid + '"]');
                if (!el) return null;
                const r = el.getBoundingClientRect();
                if (r.width <= 1 || r.height <= 1) return null;
                const cx = r.left + r.width * rx;
                const cy = (ypx !== null && ypx !== undefined)
                    ? Math.min(r.bottom - 2, r.top + ypx)
                    : (r.top + r.height * ry);
                return {cx, cy};
            }""",
            [uid, float(rel_x), float(rel_y), y_px_from_top],
        )
        if not box:
            return None
        return (
            float(max(0.0, min(1.0, box["cx"] / float(self.width)))),
            float(max(0.0, min(1.0, box["cy"] / float(self.height)))),
        )

    def get_element_center_norm(self, uid: str) -> tuple[float, float] | None:
        return self.get_element_point_norm(uid, rel_x=0.5, rel_y=0.5)

    def click_norm(self, x_norm: float, y_norm: float) -> str:
        uid = self.hit_test_uid(x_norm, y_norm)
        self.page.mouse.click(float(x_norm) * self.width, float(y_norm) * self.height)
        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
        return uid

    def type_text(self, text: str) -> None:
        if text:
            self.page.keyboard.type(text, delay=0)
            self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")

    def press_key(self, key: str) -> str:
        mapped = _PW_KEY_MAP.get(str(key or "").lower().strip(), "Enter")
        self.page.keyboard.press(mapped)
        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
        return mapped

    def scroll(self, scroll_dy: float) -> None:
        self.page.mouse.wheel(0, int(float(scroll_dy) * 260))
        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")

    def eval_state(self, expr: str = "window.__ARENA_STATE__ ? window.__ARENA_STATE__() : {}") -> dict[str, Any]:
        return dict(self.page.evaluate(f"() => ({expr})"))
