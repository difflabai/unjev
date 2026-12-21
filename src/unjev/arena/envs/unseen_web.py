"""Completely unseen realistic multi-page storefront ('Northstar Home Goods') at 960x576."""

from __future__ import annotations

import html as html_lib
import random
from dataclasses import dataclass
from typing import Any

from unjev.arena.envs._browser import ArenaBrowserHost
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs


@dataclass(frozen=True)
class _Product:
    sku: str
    name: str
    category: str
    price: str
    blurb: str
    swatch: str


# All unseen items & emails (strictly disjoint from sm_env/web_apps.py!)
CATALOG: tuple[_Product, ...] = (
    _Product("NS-101", "Cedar Desk Lamp", "Lighting", "$84.00", "Turned red cedar stem with warm linen shade.", "#b45309"),
    _Product("NS-102", "Nordic Ceramic Kettle", "Kitchen", "$68.00", "Hand-glazed matte stoneware pour-over kettle.", "#334155"),
    _Product("NS-103", "Woven Linen Throw", "Textiles", "$92.00", "Heavyweight Baltic flax blanket in oat heather.", "#a16207"),
    _Product("NS-104", "Walnut Cutting Board", "Kitchen", "$54.00", "End-grain American black walnut prep board.", "#78350f"),
    _Product("NS-105", "Brass Table Clock", "Decor", "$76.00", "Silent sweep brushed solid brass bedside clock.", "#ca8a04"),
    _Product("NS-106", "Stoneware Coffee Mug", "Kitchen", "$28.00", "Speckled river clay 12oz morning mug.", "#475569"),
    _Product("NS-107", "Birch Wall Shelf", "Storage", "$64.00", "Floating Scandinavian birch display ledge.", "#92400e"),
    _Product("NS-108", "Olive Glass Vase", "Decor", "$46.00", "Mouth-blown recycled olive green bud vase.", "#3f6212"),
)

UNSEEN_EMAILS: tuple[str, ...] = (
    "claire@northstar.test",
    "milo@fjordmail.org",
    "nina@pinehome.io",
    "oskar@birch.dev",
    "tessa@hearth.co",
    "jonas@lumen.net",
)


class UnseenWebEnv:
    """Multi-page zero-shot e-commerce flow (search -> item -> cart -> checkout -> order -> DONE)."""

    suite_name: str = "unseen_web"

    def __init__(
        self,
        *,
        max_steps: int = 18,
        browser: ArenaBrowserHost | None = None,
    ) -> None:
        self.max_steps = int(max_steps)
        self._owns_browser = browser is None
        self._browser = browser or ArenaBrowserHost(ARENA_WIDTH, ARENA_HEIGHT)

        self._seed: int = 0
        self._target: _Product = CATALOG[0]
        self._email: str = UNSEEN_EMAILS[0]
        self._featured: list[_Product] = []
        self._instruction: str = ""

        # Page state: "home" | "results" | "product" | "checkout" | "confirmed"
        self._page: str = "home"
        self._search_text: str = ""
        self._email_text: str = ""
        self._focused_field: str = ""  # "" | "search" | "email"
        self._active_product: _Product | None = None
        self._cart_items: list[_Product] = []
        self._order_id: str = ""
        self._error_msg: str = ""

        self._milestones: dict[str, bool] = {}
        self._steps: int = 0
        self._terminated: bool = False
        self._termination_reason: str = ""

    def __enter__(self) -> "UnseenWebEnv":
        self._browser.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_browser:
            self._browser.close()

    def _search_matches(self) -> list[_Product]:
        q = self._search_text.strip().lower()
        if not q:
            return list(CATALOG[:4])
        tokens = [t for t in q.split() if t]
        exact = [p for p in CATALOG if q in p.name.lower() or q in p.category.lower()]
        if exact:
            return exact[:4]
        fuzzy = [p for p in CATALOG if any(t in p.name.lower() for t in tokens)]
        return fuzzy[:4]

    def _product_art(self, p: _Product, w: int = 120, h: int = 86) -> str:
        return (
            f'<svg width="{w}" height="{h}" viewBox="0 0 120 86">'
            f'<rect width="120" height="86" rx="8" fill="#efe9df"/>'
            f'<circle cx="60" cy="43" r="24" fill="{p.swatch}" opacity="0.88"/>'
            f'<rect x="44" y="34" width="32" height="18" rx="4" fill="rgba(255,255,255,0.28)"/>'
            f'<text x="60" y="79" text-anchor="middle" fill="#6b5e51" font-size="10" font-weight="700">{p.sku}</text>'
            f"</svg>"
        )

    def _render_html(self) -> str:
        esc = html_lib.escape
        cart_n = len(self._cart_items)
        s_foc = " focused" if self._focused_field == "search" else ""
        e_foc = " focused" if self._focused_field == "email" else ""
        err_html = f'<div class="err-bar">{esc(self._error_msg)}</div>' if self._error_msg else ""

        if self._page == "home":
            cards = "".join(
                f'<div class="prod-card" data-uid="card_{p.sku}">'
                f'{self._product_art(p, 150, 92)}'
                f'<div class="p-cat">{esc(p.category)}</div>'
                f'<div class="p-name">{esc(p.name)}</div>'
                f'<div class="p-row"><span class="p-price">{p.price}</span>'
                f'<span class="p-btn">View</span></div></div>'
                for p in self._featured
            )
            body_html = f"""
            <div class="hero">
              <div class="hero-copy">
                <div class="eyebrow">AUTUMN COLLECTION · NORDIC CRAFT</div>
                <h1>Thoughtful Objects for Calm Spaces</h1>
                <p>Search our full catalog of handmade ceramics, lighting, and solid wood essentials.</p>
              </div>
              <div class="search-wrap">
                <div class="fake-input{s_foc}" data-uid="input_search">{esc(self._search_text) if self._search_text else '<span class="ph">Search catalog (e.g. lamp, kettle)...</span>'}</div>
                <button class="btn-terra" data-uid="btn_search">Search</button>
              </div>
            </div>
            <div class="sec-title">Featured Today</div>
            <div class="grid-3">{cards}</div>
            """
        elif self._page == "results":
            matches = self._search_matches()
            if matches:
                rows = "".join(
                    f'<div class="res-row" data-uid="open_{p.sku}">'
                    f'{self._product_art(p, 110, 74)}'
                    f'<div class="res-info"><div class="p-cat">{esc(p.category)}</div>'
                    f'<div class="p-name-lg">{esc(p.name)}</div>'
                    f'<div class="p-blurb">{esc(p.blurb)}</div></div>'
                    f'<div class="res-act"><div class="p-price-lg">{p.price}</div>'
                    f'<button class="btn-forest" data-uid="open_{p.sku}">View Details</button></div></div>'
                    for p in matches
                )
            else:
                rows = '<div class="empty-msg">No items matched your search. Try another keyword above.</div>'
            body_html = f"""
            <div class="search-bar-top">
              <div class="fake-input{s_foc}" data-uid="input_search">{esc(self._search_text) if self._search_text else '<span class="ph">Search catalog...</span>'}</div>
              <button class="btn-terra" data-uid="btn_search">Search</button>
            </div>
            <div class="sec-title">Search Results for "{esc(self._search_text)}" ({len(matches)} found)</div>
            <div class="res-list">{rows}</div>
            """
        elif self._page == "product":
            p = self._active_product or self._target
            in_cart = any(x.sku == p.sku for x in self._cart_items)
            cta_html = (
                '<button class="btn-forest-lg" data-uid="btn_checkout">Proceed to Checkout</button>'
                if in_cart
                else '<button class="btn-terra-lg" data-uid="btn_add_cart">Add to Cart</button>'
            )
            added_note = '<div class="ok-pill">Added to Cart — Ready for Checkout</div>' if in_cart else ""
            body_html = f"""
            <div class="crumb"><span class="link" data-uid="nav_home">Home</span> / {esc(p.category)} / {esc(p.name)}</div>
            <div class="detail-card">
              <div class="detail-art">{self._product_art(p, 290, 210)}</div>
              <div class="detail-info">
                <div class="p-cat">{esc(p.category)} · SKU {p.sku}</div>
                <h2 class="detail-title">{esc(p.name)}</h2>
                <div class="detail-price">{p.price}</div>
                <p class="detail-blurb">{esc(p.blurb)} Ships free in plastic-free packaging.</p>
                {added_note}
                <div class="detail-actions">{cta_html}</div>
              </div>
            </div>
            """
        elif self._page == "checkout":
            summary_rows = "".join(
                f'<div class="sum-row"><span>{esc(p.name)}</span><b>{p.price}</b></div>'
                for p in self._cart_items
            )
            body_html = f"""
            <div class="sec-title">Express Checkout</div>
            <div class="checkout-grid">
              <div class="co-card">
                <div class="co-hdr">Contact & Receipt</div>
                <label class="co-lbl">Email Address</label>
                <div class="fake-input{e_foc}" data-uid="input_email">{esc(self._email_text) if self._email_text else '<span class="ph">you@example.com</span>'}</div>
                {err_html}
                <button class="btn-forest-lg" style="margin-top:18px;width:100%;" data-uid="btn_place_order">Place Order</button>
              </div>
              <div class="co-card alt">
                <div class="co-hdr">Order Summary ({cart_n} item)</div>
                {summary_rows}
                <div class="sum-row muted"><span>Shipping</span><span>Free</span></div>
              </div>
            </div>
            """
        else:  # confirmed
            body_html = f"""
            <div class="confirm-box">
              <div class="confirm-badge">ORDER CONFIRMED!</div>
              <h2>Thank you for shopping with Northstar Home Goods</h2>
              <p>Order <b>#{self._order_id}</b> for <b>{esc(self._target.name)}</b> has been confirmed.</p>
              <p>Receipt sent to <b>{esc(self._email_text)}</b>.</p>
            </div>
            """

        return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 960px; height: 576px; overflow: hidden; background: #faf7f2; color: #26211d;
  font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: 960px; height: 576px; display: flex; flex-direction: column; }}
.nav {{ height: 58px; background: #1f4e3d; color: #faf7f2; display: flex; align-items: center;
  justify-content: space-between; padding: 0 32px; }}
.brand {{ font-family: Georgia, 'Liberation Serif', serif; font-size: 23px; font-weight: 700; letter-spacing: 0.03em; cursor: pointer; }}
.nav-right {{ display: flex; align-items: center; gap: 20px; font-size: 14px; font-weight: 700; }}
.cart-pill {{ background: #c2593f; color: #fff; padding: 7px 14px; border-radius: 999px; cursor: pointer; }}
.main {{ flex: 1; padding: 20px 32px; display: flex; flex-direction: column; gap: 14px; }}
.hero {{ background: #f2ece1; border: 1.5px solid #dfd4c3; border-radius: 14px; padding: 18px 24px;
  display: flex; flex-direction: column; gap: 12px; }}
.eyebrow {{ font-size: 11px; font-weight: 800; letter-spacing: 0.12em; color: #c2593f; }}
.hero h1 {{ font-family: Georgia, 'Liberation Serif', serif; font-size: 25px; color: #1f4e3d; }}
.hero p {{ font-size: 14px; color: #5c534a; }}
.search-wrap, .search-bar-top {{ display: flex; gap: 10px; }}
.fake-input {{ flex: 1; height: 42px; background: #ffffff; border: 2px solid #cbbba6; border-radius: 8px;
  padding: 0 14px; display: flex; align-items: center; font-size: 15px; font-family: 'Liberation Mono', monospace; cursor: text; }}
.fake-input.focused {{ border-color: #c2593f; box-shadow: 0 0 0 3px rgba(194,89,63,0.25); }}
.ph {{ color: #9c8f80; font-family: 'Liberation Sans', sans-serif; }}
.btn-terra {{ height: 42px; padding: 0 24px; border: none; border-radius: 8px; background: #c2593f; color: #fff; font-weight: 800; font-size: 15px; cursor: pointer; }}
.btn-forest {{ height: 38px; padding: 0 18px; border: none; border-radius: 8px; background: #1f4e3d; color: #fff; font-weight: 800; font-size: 14px; cursor: pointer; }}
.btn-terra-lg {{ height: 46px; padding: 0 28px; border: none; border-radius: 10px; background: #c2593f; color: #fff; font-weight: 800; font-size: 16px; cursor: pointer; }}
.btn-forest-lg {{ height: 46px; padding: 0 28px; border: none; border-radius: 10px; background: #1f4e3d; color: #fff; font-weight: 800; font-size: 16px; cursor: pointer; }}
.sec-title {{ font-family: Georgia, 'Liberation Serif', serif; font-size: 19px; font-weight: 700; color: #1f4e3d; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
.prod-card {{ background: #fff; border: 1.5px solid #e5dccd; border-radius: 12px; padding: 12px; cursor: pointer;
  display: flex; flex-direction: column; gap: 6px; }}
.p-cat {{ font-size: 11px; font-weight: 800; text-transform: uppercase; color: #9c8f80; letter-spacing: 0.08em; }}
.p-name {{ font-weight: 800; font-size: 15px; color: #26211d; }}
.p-name-lg {{ font-weight: 800; font-size: 18px; color: #26211d; }}
.p-blurb {{ font-size: 13px; color: #6b5e51; margin-top: 3px; }}
.p-row {{ display: flex; justify-content: space-between; align-items: center; margin-top: 4px; }}
.p-price {{ font-weight: 800; color: #1f4e3d; font-size: 15px; }}
.p-price-lg {{ font-weight: 900; color: #1f4e3d; font-size: 19px; margin-bottom: 6px; }}
.p-btn {{ font-size: 12px; font-weight: 800; color: #c2593f; }}
.res-list {{ display: flex; flex-direction: column; gap: 12px; }}
.res-row {{ display: flex; align-items: center; gap: 18px; background: #fff; border: 1.5px solid #e5dccd;
  border-radius: 12px; padding: 12px 16px; cursor: pointer; }}
.res-info {{ flex: 1; }}
.res-act {{ text-align: right; }}
.crumb {{ font-size: 13px; color: #6b5e51; }}
.crumb .link {{ color: #c2593f; font-weight: 700; cursor: pointer; }}
.detail-card {{ display: flex; gap: 28px; background: #fff; border: 1.5px solid #e5dccd; border-radius: 14px; padding: 24px; }}
.detail-info {{ flex: 1; display: flex; flex-direction: column; gap: 10px; }}
.detail-title {{ font-family: Georgia, 'Liberation Serif', serif; font-size: 27px; color: #1f4e3d; }}
.detail-price {{ font-size: 22px; font-weight: 900; color: #c2593f; }}
.detail-blurb {{ font-size: 15px; color: #5c534a; line-height: 1.45; }}
.ok-pill {{ display: inline-block; background: #dcfce7; color: #166534; font-weight: 800; padding: 7px 14px; border-radius: 8px; font-size: 14px; }}
.checkout-grid {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 22px; }}
.co-card {{ background: #fff; border: 1.5px solid #e5dccd; border-radius: 14px; padding: 22px; }}
.co-card.alt {{ background: #f2ece1; }}
.co-hdr {{ font-family: Georgia, 'Liberation Serif', serif; font-size: 18px; font-weight: 700; color: #1f4e3d; margin-bottom: 14px; }}
.co-lbl {{ display: block; font-size: 13px; font-weight: 800; margin-bottom: 6px; }}
.sum-row {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #dfd4c3; font-size: 15px; }}
.sum-row.muted {{ color: #6b5e51; border-bottom: none; }}
.err-bar {{ margin-top: 10px; padding: 8px 12px; border-radius: 8px; background: #fee2e2; color: #b91c1c; font-weight: 700; font-size: 13px; }}
.confirm-box {{ margin: auto; width: 640px; background: #fff; border: 2px solid #16a34a; border-radius: 16px;
  padding: 36px; text-align: center; display: flex; flex-direction: column; gap: 12px; align-items: center; }}
.confirm-badge {{ background: #16a34a; color: #fff; font-weight: 900; font-size: 20px; padding: 10px 26px; border-radius: 999px; }}
.confirm-box h2 {{ font-family: Georgia, 'Liberation Serif', serif; font-size: 23px; color: #1f4e3d; }}
.confirm-box p {{ font-size: 15px; color: #475569; }}
.empty-msg {{ padding: 28px; text-align: center; background: #fff; border-radius: 12px; border: 1.5px solid #e5dccd; color: #6b5e51; }}
</style></head>
<body><div class="shell">
  <div class="nav">
    <div class="brand" data-uid="nav_home">Northstar Home Goods</div>
    <div class="nav-right">
      <span>Storefront · Seed #{self._seed}</span>
      <span class="cart-pill" data-uid="nav_cart">Cart ({cart_n})</span>
    </div>
  </div>
  <div class="main">{body_html}</div>
</div></body></html>"""

    def _obs(self) -> ArenaObs:
        self._browser.load_html(self._render_html(), reset_blank=False)
        img = self._browser.screenshot_rgb()
        return ArenaObs(
            image_rgb=img,
            instruction=self._instruction,
            meta={
                "page": self._page,
                "target_item": self._target.name,
                "target_email": self._email,
                "milestones": dict(self._milestones),
                "steps": self._steps,
            },
        )

    def reset(self, seed: int = 0) -> ArenaObs:
        self._seed = int(seed)
        rng = random.Random(self._seed * 4999 + 13)
        self._target = CATALOG[self._seed % len(CATALOG)]
        self._email = UNSEEN_EMAILS[self._seed % len(UNSEEN_EMAILS)]
        # Featured home cards strictly exclude target so agent must search the catalog!
        others = [p for p in CATALOG if p.sku != self._target.sku]
        rng.shuffle(others)
        self._featured = others[:3]
        self._instruction = (
            f"Buy the '{self._target.name}' on Northstar Home Goods "
            f"and check out with email '{self._email}'."
        )
        self._page = "home"
        self._search_text = ""
        self._email_text = ""
        self._focused_field = ""
        self._active_product = None
        self._cart_items = []
        self._order_id = f"NS-{4000 + (self._seed * 137) % 5000}"
        self._error_msg = ""
        self._milestones = {
            "search": False,
            "item": False,
            "cart": False,
            "checkout": False,
            "order": False,
            "done": False,
        }
        self._steps = 0
        self._terminated = False
        self._termination_reason = ""
        self._browser.start()
        self._browser.page.goto("about:blank", wait_until="load")
        return self._obs()

    def _submit_search(self) -> tuple[bool, bool, str]:
        self._page = "results"
        self._focused_field = ""
        matches = self._search_matches()
        if any(p.sku == self._target.sku for p in matches):
            self._milestones["search"] = True
            return True, True, "SEARCH OK"
        return True, False, "SEARCH MISS"

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        if self._terminated:
            return self._obs(), True, {"legal": False, "hit": False, "badge": "DONE", "termination_reason": self._termination_reason}

        self._steps += 1
        legal = False
        hit = False
        badge = "NOOP"
        self._error_msg = ""

        if action.type == "done":
            legal = True
            self._terminated = True
            if self._milestones["order"]:
                self._milestones["done"] = True
                hit = True
                self._termination_reason = "strict_complete"
                badge = "STRICT COMPLETE!"
            else:
                self._termination_reason = "premature_done"
                badge = "PREMATURE DONE"

        elif action.type == "click":
            uid = self._browser.hit_test_uid(action.x, action.y)
            if uid == "input_search" and self._page in ("home", "results"):
                self._focused_field = "search"
                legal = True
                hit = True
                badge = "FOCUS SEARCH"
            elif uid == "btn_search" and self._page in ("home", "results"):
                legal, hit, badge = self._submit_search()
            elif uid.startswith("open_") or uid.startswith("card_"):
                sku = uid.split("_", 1)[1]
                prod = next((p for p in CATALOG if p.sku == sku), None)
                if prod is not None:
                    self._active_product = prod
                    self._page = "product"
                    self._focused_field = ""
                    legal = True
                    if prod.sku == self._target.sku:
                        self._milestones["item"] = True
                        hit = True
                        badge = "OPEN TARGET"
                    else:
                        badge = "WRONG ITEM"
            elif uid == "btn_add_cart" and self._page == "product" and self._active_product is not None:
                if all(x.sku != self._active_product.sku for x in self._cart_items):
                    self._cart_items.append(self._active_product)
                legal = True
                if self._active_product.sku == self._target.sku:
                    self._milestones["cart"] = True
                    hit = True
                    badge = "ADDED TO CART"
                else:
                    badge = "WRONG CART ITEM"
            elif uid in ("btn_checkout", "nav_cart") and self._cart_items:
                self._page = "checkout"
                self._focused_field = ""
                legal = True
                if any(x.sku == self._target.sku for x in self._cart_items):
                    self._milestones["checkout"] = True
                    hit = True
                    badge = "CHECKOUT"
                else:
                    badge = "CHECKOUT WRONG"
            elif uid == "input_email" and self._page == "checkout":
                self._focused_field = "email"
                legal = True
                hit = True
                badge = "FOCUS EMAIL"
            elif uid == "btn_place_order" and self._page == "checkout":
                legal = True
                has_target = any(x.sku == self._target.sku for x in self._cart_items)
                email_ok = self._email_text.strip().lower() == self._email.lower()
                if has_target and email_ok:
                    self._page = "confirmed"
                    self._milestones["order"] = True
                    hit = True
                    badge = "ORDER PLACED!"
                else:
                    self._error_msg = "Please enter the exact receipt email address to place your order."
                    badge = "BAD EMAIL"
            elif uid == "nav_home":
                self._page = "home"
                self._focused_field = ""
                legal = True
                badge = "NAV HOME"
            else:
                badge = "MISSED CLICK"

        elif action.type == "type":
            txt = action.text.strip()
            if self._focused_field == "search" and self._page in ("home", "results"):
                self._search_text = txt
                legal = True
                hit = bool(txt) and (self._target.name.lower() in txt.lower() or txt.lower() in self._target.name.lower())
                badge = f"TYPE SEARCH"
            elif self._focused_field == "email" and self._page == "checkout":
                self._email_text = txt
                legal = True
                hit = txt.lower() == self._email.lower()
                badge = "TYPE EMAIL"
            else:
                badge = "UNFOCUSED TYPE"

        elif action.type == "key":
            if action.key == "enter":
                if self._focused_field == "search" and self._page in ("home", "results"):
                    legal, hit, badge = self._submit_search()
                elif self._focused_field == "email" and self._page == "checkout":
                    legal = True
                    if self._email_text.strip().lower() == self._email.lower() and any(
                        x.sku == self._target.sku for x in self._cart_items
                    ):
                        self._page = "confirmed"
                        self._milestones["order"] = True
                        hit = True
                        badge = "ORDER PLACED!"
                    else:
                        self._error_msg = "Enter receipt email before placing order."
                        badge = "ENTER ERR"
                else:
                    badge = "KEY NOOP"
            elif action.key == "backspace":
                if self._focused_field == "search":
                    self._search_text = self._search_text[:-1]
                    legal = True
                    badge = "BACKSPACE"
                elif self._focused_field == "email":
                    self._email_text = self._email_text[:-1]
                    legal = True
                    badge = "BACKSPACE"
            else:
                badge = f"KEY:{action.key}"
        else:
            badge = f"IGNORED:{action.type.upper()}"

        if not self._terminated and self._steps >= self.max_steps:
            self._terminated = True
            self._termination_reason = "goal_only_max_steps" if self._milestones["order"] else "max_steps"

        obs = self._obs()
        done_m = sum(1 for v in self._milestones.values() if v)
        hud = {
            "Page": self._page.upper(),
            "Milestones": f"{done_m}/6",
            "Cart": len(self._cart_items),
        }
        info = {
            "legal": legal,
            "hit": hit,
            "badge": badge,
            "hud_stats": hud,
            "termination_reason": self._termination_reason if self._terminated else "",
        }
        return obs, self._terminated, info

    def _click_uid(self, uid: str) -> ArenaAction:
        pt = self._browser.get_element_center_norm(uid)
        if pt is None:
            return ArenaAction(type="done")
        return ArenaAction(type="click", x=pt[0], y=pt[1])

    def oracle_action(self) -> ArenaAction:
        """Complete the entire 6-milestone storefront flow cleanly for tests & reference reels."""
        if self._page == "confirmed":
            return ArenaAction(type="done")
        if self._page == "home":
            if self._focused_field != "search":
                return self._click_uid("input_search")
            if self._search_text.strip().lower() != self._target.name.lower():
                return ArenaAction(type="type", text=self._target.name)
            return self._click_uid("btn_search")
        if self._page == "results":
            if any(p.sku == self._target.sku for p in self._search_matches()):
                return self._click_uid(f"open_{self._target.sku}")
            if self._focused_field != "search":
                return self._click_uid("input_search")
            if self._search_text.strip().lower() != self._target.name.lower():
                return ArenaAction(type="type", text=self._target.name)
            return self._click_uid("btn_search")
        if self._page == "product":
            if self._active_product is None or self._active_product.sku != self._target.sku:
                return self._click_uid("nav_home")
            if not any(x.sku == self._target.sku for x in self._cart_items):
                return self._click_uid("btn_add_cart")
            return self._click_uid("btn_checkout")
        if self._page == "checkout":
            if self._focused_field != "email":
                return self._click_uid("input_email")
            if self._email_text.strip().lower() != self._email.lower():
                return ArenaAction(type="type", text=self._email)
            return self._click_uid("btn_place_order")
        return ArenaAction(type="done")

    def episode_metrics(self) -> dict[str, Any]:
        done_cnt = sum(1 for v in self._milestones.values() if v)
        goal_ok = bool(self._milestones["order"])
        strict_ok = bool(self._milestones["order"] and self._milestones["done"])
        return {
            "success": strict_ok,
            "goal_complete": goal_ok,
            "strict_complete": strict_ok,
            "milestones": dict(self._milestones),
            "milestones_completed": int(done_cnt),
            "milestone_rate": round(done_cnt / 6.0, 4),
            "milestone_search": bool(self._milestones["search"]),
            "milestone_item": bool(self._milestones["item"]),
            "milestone_cart": bool(self._milestones["cart"]),
            "milestone_checkout": bool(self._milestones["checkout"]),
            "milestone_order": bool(self._milestones["order"]),
            "milestone_done": bool(self._milestones["done"]),
            "steps": int(self._steps),
        }
