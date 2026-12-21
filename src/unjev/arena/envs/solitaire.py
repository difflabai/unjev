"""Held-out zero-shot Klondike Solitaire (2-click select -> destination) rendered at 960x576."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from unjev.arena.envs._browser import ArenaBrowserHost
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs

INSTRUCTION = "Play Klondike Solitaire and move cards to build the foundations."

SUITS: tuple[str, ...] = ("spades", "hearts", "clubs", "diamonds")
RANK_LABEL: dict[int, str] = {
    1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K",
}


def _is_red(suit: str) -> bool:
    return suit in ("hearts", "diamonds")


def _suit_svg(suit: str, size: int = 16) -> str:
    col = "#dc2626" if _is_red(suit) else "#0f172a"
    if suit == "hearts":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24">'
            f'<path d="M12 21s-7.5-4.8-9.5-9.2C1.1 8.6 3.1 5 6.8 5c2.2 0 3.9 1.2 5.2 3 '
            f'1.3-1.8 3-3 5.2-3 3.7 0 5.7 3.6 4.3 6.8C19.5 16.2 12 21 12 21z" fill="{col}"/></svg>'
        )
    if suit == "diamonds":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24">'
            f'<polygon points="12,2 21,12 12,22 3,12" fill="{col}"/></svg>'
        )
    if suit == "spades":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24">'
            f'<path d="M12 2C9 6.5 3 10.2 3 14.3 3 17 5.1 19 7.7 19c1.5 0 2.8-.7 3.6-1.8 '
            f'-.2 1.8-.9 3.4-2.3 4.8h6c-1.4-1.4-2.1-3-2.3-4.8.8 1.1 2.1 1.8 3.6 1.8 '
            f'2.6 0 4.7-2 4.7-4.7C21 10.2 15 6.5 12 2z" fill="{col}"/></svg>'
        )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24">'
        f'<circle cx="12" cy="7.5" r="4.3" fill="{col}"/>'
        f'<circle cx="7.2" cy="13.2" r="4.1" fill="{col}"/>'
        f'<circle cx="16.8" cy="13.2" r="4.1" fill="{col}"/>'
        f'<path d="M10.8 14h2.4l1.3 8h-5z" fill="{col}"/></svg>'
    )


@dataclass
class _Card:
    suit: str
    rank: int  # 1..13
    face_up: bool = False

    def label(self) -> str:
        return f"{RANK_LABEL[self.rank]}{self.suit[0].upper()}"


class SolitaireEnv:
    """Zero-shot Klondike Solitaire environment (2-click select -> destination) at 960x576."""

    suite_name: str = "solitaire"

    def __init__(
        self,
        *,
        max_steps: int = 40,
        browser: ArenaBrowserHost | None = None,
    ) -> None:
        self.max_steps = int(max_steps)
        self._owns_browser = browser is None
        self._browser = browser or ArenaBrowserHost(ARENA_WIDTH, ARENA_HEIGHT)

        self._seed: int = 0
        self._stock: list[_Card] = []
        self._waste: list[_Card] = []
        self._foundations: dict[str, list[_Card]] = {s: [] for s in SUITS}
        self._tableau: list[list[_Card]] = [[] for _ in range(7)]
        # Selected source: None | ("waste", 0) | ("tab", col, idx)
        self._selected: tuple[Any, ...] | None = None

        self._steps: int = 0
        self._legal_clicks: int = 0
        self._move_attempts: int = 0
        self._valid_moves: int = 0
        self._cards_moved: int = 0
        self._stock_draws: int = 0
        self._stuck_steps: int = 0
        self._last_click_xy: tuple[float, float] | None = None
        self._terminated: bool = False
        self._termination_reason: str = ""
        self._oracle_pending_dst: str | None = None

    def __enter__(self) -> "SolitaireEnv":
        self._browser.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_browser:
            self._browser.close()

    def _foundation_total(self) -> int:
        return sum(len(v) for v in self._foundations.values())

    def _state_signature(self) -> tuple[Any, ...]:
        return (
            len(self._stock),
            tuple((c.suit, c.rank) for c in self._waste[-2:]),
            tuple((s, len(self._foundations[s])) for s in SUITS),
            tuple(tuple((c.suit, c.rank, c.face_up) for c in col) for col in self._tableau),
            self._selected,
        )

    def _can_move_to_foundation(self, card: _Card, suit: str) -> bool:
        if card.suit != suit:
            return False
        pile = self._foundations[suit]
        expected_rank = len(pile) + 1
        return card.rank == expected_rank

    def _can_move_to_tableau(self, card: _Card, dst_col: int) -> bool:
        col = self._tableau[dst_col]
        if not col:
            return card.rank == 13
        top = col[-1]
        return top.face_up and (_is_red(card.suit) != _is_red(top.suit)) and (card.rank == top.rank - 1)

    def _count_immediate_moves(self) -> int:
        cnt = 0
        for ci, col in enumerate(self._tableau):
            if not col:
                continue
            top = col[-1]
            if self._can_move_to_foundation(top, top.suit):
                cnt += 1
            for idx, card in enumerate(col):
                if not card.face_up:
                    continue
                for dj in range(7):
                    if dj != ci and self._can_move_to_tableau(card, dj):
                        cnt += 1
                        break
        return cnt

    def _deal(self, seed: int) -> None:
        rng = random.Random(seed * 7919 + 17)
        # Retry up to 40 shuffles to guarantee at least 2 immediate moves (incl. playable opening!)
        for _ in range(40):
            deck = [_Card(s, r, False) for s in SUITS for r in range(1, 14)]
            rng.shuffle(deck)
            self._foundations = {s: [] for s in SUITS}
            self._tableau = [[] for _ in range(7)]
            pos = 0
            for c in range(7):
                for k in range(c + 1):
                    card = deck[pos]
                    pos += 1
                    card.face_up = (k == c)
                    self._tableau[c].append(card)
            self._stock = deck[pos:]
            self._waste = []
            # Ensure at least 1 Ace or 2 immediate legal moves on turn 0 for meaningful playability
            has_ace_up = any(col and col[-1].rank == 1 for col in self._tableau)
            if has_ace_up and self._count_immediate_moves() >= 2:
                return
        # Final fallback: ensure turn-0 top card has an Ace by swapping if needed
        if self._count_immediate_moves() == 0:
            for c_idx, card in enumerate(self._stock):
                if card.rank == 1:
                    self._stock[c_idx], self._tableau[0][0] = self._tableau[0][0], card
                    self._tableau[0][0].face_up = True
                    self._stock[c_idx].face_up = False
                    break

    def _render_card_html(
        self,
        card: _Card,
        uid: str,
        *,
        top_px: int = 0,
        selected: bool = False,
        compact: bool = False,
    ) -> str:
        if not card.face_up:
            return (
                f'<div class="card back" data-uid="{uid}" style="top:{top_px}px;">'
                f'<div class="card-back-inner"></div></div>'
            )
        col = "#dc2626" if _is_red(card.suit) else "#0f172a"
        sel_cls = " selected" if selected else ""
        r_lbl = RANK_LABEL[card.rank]
        mini_svg = _suit_svg(card.suit, 15)
        big_svg = _suit_svg(card.suit, 34)
        center_html = "" if compact else f'<div class="card-mid">{big_svg}</div>'
        return (
            f'<div class="card face{sel_cls}" data-uid="{uid}" style="top:{top_px}px;color:{col};">'
            f'<div class="card-top"><span>{r_lbl}</span>{mini_svg}</div>'
            f"{center_html}</div>"
        )

    def _render_html(self) -> str:
        # Top row: Stock + Waste on left, 4 Foundations on right
        if self._stock:
            stock_html = (
                f'<div class="card back" data-uid="stock" style="top:0px;">'
                f'<div class="card-back-inner"><span class="stock-cnt">{len(self._stock)}</span></div></div>'
            )
        else:
            stock_html = '<div class="slot" data-uid="stock">RECYCLE</div>'

        if self._waste:
            w_card = self._waste[-1]
            w_sel = self._selected == ("waste", 0)
            waste_html = self._render_card_html(w_card, "waste", top_px=0, selected=w_sel)
        else:
            waste_html = '<div class="slot empty" data-uid="waste">WASTE</div>'

        found_htmls: list[str] = []
        for s in SUITS:
            pile = self._foundations[s]
            if pile:
                found_htmls.append(
                    f'<div class="pile-slot">{self._render_card_html(pile[-1], f"found_{s}", top_px=0)}</div>'
                )
            else:
                found_htmls.append(
                    f'<div class="pile-slot"><div class="slot found-empty" data-uid="found_{s}">'
                    f'{_suit_svg(s, 28)}</div></div>'
                )

        # Bottom row: 7 Tableau columns
        tab_htmls: list[str] = []
        for ci, col in enumerate(self._tableau):
            if not col:
                tab_htmls.append(
                    f'<div class="tab-col"><div class="slot empty" data-uid="tab_empty_{ci}">K</div></div>'
                )
                continue
            cards_parts: list[str] = []
            y = 0
            # Keep stack fitting cleanly inside 375px tableau area
            n = len(col)
            down_step = 14
            up_step = 28 if n <= 9 else max(18, int((260 - sum(down_step for c in col if not c.face_up)) / max(1, n - 1)))
            for idx, card in enumerate(col):
                is_sel = (
                    self._selected is not None
                    and self._selected[0] == "tab"
                    and self._selected[1] == ci
                    and idx >= self._selected[2]
                )
                cards_parts.append(
                    self._render_card_html(
                        card,
                        f"tab_{ci}_{idx}",
                        top_px=y,
                        selected=is_sel,
                        compact=(idx < n - 1),
                    )
                )
                y += up_step if card.face_up else down_step
            tab_htmls.append(f'<div class="tab-col">{"".join(cards_parts)}</div>')

        sel_text = "None"
        if self._selected is not None:
            if self._selected[0] == "waste" and self._waste:
                sel_text = self._waste[-1].label()
            elif self._selected[0] == "tab":
                _, ci, idx = self._selected
                if ci < 7 and idx < len(self._tableau[ci]):
                    sel_text = self._tableau[ci][idx].label()

        return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 960px; height: 576px; overflow: hidden;
  background: radial-gradient(circle at 50% 25%, #12734a 0%, #0b4a2f 100%);
  color: #f8fafc; font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: 960px; height: 576px; display: flex; flex-direction: column; padding: 12px 26px; gap: 12px; }}
.hdr {{ height: 36px; display: flex; align-items: center; justify-content: space-between;
  background: rgba(0,0,0,0.28); border-radius: 10px; padding: 0 16px; font-size: 14px; font-weight: 800; }}
.hdr-stats {{ display: flex; gap: 18px; font-weight: 700; color: #d1fae5; }}
.top-row {{ height: 122px; display: flex; justify-content: space-between; align-items: flex-start; }}
.left-piles {{ display: flex; gap: 18px; }}
.right-piles {{ display: flex; gap: 18px; }}
.pile-slot {{ position: relative; width: 102px; height: 118px; }}
.tab-row {{ flex: 1; display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }}
.tab-col {{ position: relative; width: 102px; height: 376px; }}
.slot {{ width: 102px; height: 118px; border: 2px dashed rgba(255,255,255,0.38); border-radius: 10px;
  display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 13px;
  color: rgba(255,255,255,0.65); background: rgba(0,0,0,0.14); cursor: pointer; }}
.found-empty {{ background: rgba(255,255,255,0.12); border-style: solid; border-color: rgba(255,255,255,0.45); }}
.card {{ position: absolute; left: 0; width: 102px; height: 118px; border-radius: 10px; cursor: pointer;
  box-shadow: 0 3px 10px rgba(0,0,0,0.32); user-select: none; }}
.card.face {{ background: #ffffff; border: 2px solid #cbd5e1; padding: 6px 8px;
  display: flex; flex-direction: column; justify-content: space-between; }}
.card.face.selected {{ border: 3.5px solid #facc15; box-shadow: 0 0 0 3px rgba(250,204,21,0.55), 0 6px 16px rgba(0,0,0,0.4); }}
.card.back {{ background: #1e3a8a; border: 2px solid #e2e8f0; padding: 6px; }}
.card-back-inner {{ width: 100%; height: 100%; border-radius: 6px; border: 1.5px solid #93c5fd;
  background: repeating-linear-gradient(45deg, #1d4ed8, #1d4ed8 6px, #1e40af 6px, #1e40af 12px);
  display: flex; align-items: center; justify-content: center; }}
.stock-cnt {{ background: rgba(15,23,42,0.8); color: #fff; font-size: 15px; font-weight: 900;
  padding: 2px 8px; border-radius: 999px; }}
.card-top {{ display: flex; align-items: center; justify-content: space-between; font-size: 19px; font-weight: 900; line-height: 1; }}
.card-mid {{ flex: 1; display: flex; align-items: center; justify-content: center; }}
</style></head>
<body><div class="shell">
  <div class="hdr">
    <span>KLONDIKE SOLITAIRE · Seed #{self._seed}</span>
    <div class="hdr-stats">
      <span>FOUNDATIONS: {self._foundation_total()}/52</span>
      <span>MOVED: {self._cards_moved}</span>
      <span>SELECTED: {sel_text}</span>
      <span>STEP: {self._steps}/{self.max_steps}</span>
    </div>
  </div>
  <div class="top-row">
    <div class="left-piles">
      <div class="pile-slot">{stock_html}</div>
      <div class="pile-slot">{waste_html}</div>
    </div>
    <div class="right-piles">{''.join(found_htmls)}</div>
  </div>
  <div class="tab-row">{''.join(tab_htmls)}</div>
</div></body></html>"""

    def _obs(self) -> ArenaObs:
        self._browser.load_html(self._render_html(), reset_blank=False)
        img = self._browser.screenshot_rgb()
        return ArenaObs(
            image_rgb=img,
            instruction=INSTRUCTION,
            meta={
                "foundation_cards": self._foundation_total(),
                "cards_moved": self._cards_moved,
                "selected": str(self._selected),
                "stock_len": len(self._stock),
                "waste_len": len(self._waste),
                "steps": self._steps,
            },
        )

    def reset(self, seed: int = 0) -> ArenaObs:
        self._seed = int(seed)
        self._deal(self._seed)
        self._selected = None
        self._steps = 0
        self._legal_clicks = 0
        self._move_attempts = 0
        self._valid_moves = 0
        self._cards_moved = 0
        self._stock_draws = 0
        self._stuck_steps = 0
        self._last_click_xy = None
        self._terminated = False
        self._termination_reason = ""
        self._oracle_pending_dst = None
        self._browser.start()
        self._browser.page.goto("about:blank", wait_until="load")
        return self._obs()

    def _selected_cards(self) -> list[_Card]:
        if self._selected is None:
            return []
        if self._selected[0] == "waste":
            return [self._waste[-1]] if self._waste else []
        _, ci, idx = self._selected
        return list(self._tableau[ci][idx:])

    def _pop_selected(self) -> list[_Card]:
        assert self._selected is not None
        if self._selected[0] == "waste":
            c = [self._waste.pop()]
        else:
            _, ci, idx = self._selected
            c = self._tableau[ci][idx:]
            del self._tableau[ci][idx:]
            if self._tableau[ci] and not self._tableau[ci][-1].face_up:
                self._tableau[ci][-1].face_up = True
        self._selected = None
        return c

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        if self._terminated:
            return self._obs(), True, {"legal": False, "hit": False, "badge": "DONE", "termination_reason": self._termination_reason}

        sig_before = self._state_signature()
        self._steps += 1
        legal = False
        hit = False
        badge = "NOOP"

        if action.type == "click":
            uid = self._browser.hit_test_uid(action.x, action.y)
            if uid == "stock":
                legal = True
                self._selected = None
                if self._stock:
                    c = self._stock.pop()
                    c.face_up = True
                    self._waste.append(c)
                    self._stock_draws += 1
                    hit = True
                    badge = f"DRAW {c.label()}"
                elif self._waste:
                    self._stock = list(reversed(self._waste))
                    for c in self._stock:
                        c.face_up = False
                    self._waste = []
                    self._stock_draws += 1
                    hit = True
                    badge = "RECYCLE STOCK"
                else:
                    badge = "STOCK EMPTY"
            elif uid == "waste":
                if self._waste:
                    legal = True
                    if self._selected == ("waste", 0):
                        self._selected = None
                        badge = "DESELECT"
                    else:
                        self._selected = ("waste", 0)
                        badge = f"SELECT {self._waste[-1].label()}"
                else:
                    badge = "EMPTY WASTE"
            elif uid.startswith("found_"):
                suit = uid[len("found_") :]
                if self._selected is not None:
                    self._move_attempts += 1
                    cards = self._selected_cards()
                    if len(cards) == 1 and self._can_move_to_foundation(cards[0], suit):
                        moved = self._pop_selected()
                        self._foundations[suit].append(moved[0])
                        self._valid_moves += 1
                        self._cards_moved += 1
                        legal = True
                        hit = True
                        badge = f"FOUND +{moved[0].label()}"
                    else:
                        self._selected = None
                        badge = "ILLEGAL FOUND"
                else:
                    badge = "NO CARD SEL"
            elif uid.startswith("tab_empty_"):
                dst_col = int(uid[len("tab_empty_") :])
                if self._selected is not None:
                    self._move_attempts += 1
                    cards = self._selected_cards()
                    if cards and self._can_move_to_tableau(cards[0], dst_col):
                        moved = self._pop_selected()
                        self._tableau[dst_col].extend(moved)
                        self._valid_moves += 1
                        self._cards_moved += len(moved)
                        legal = True
                        hit = True
                        badge = f"MOVE K -> C{dst_col}"
                    else:
                        self._selected = None
                        badge = "ILLEGAL MOVE"
                else:
                    badge = "EMPTY COL"
            elif uid.startswith("tab_"):
                _, cs, is_ = uid.split("_")
                ci, idx = int(cs), int(is_)
                if ci < 7 and idx < len(self._tableau[ci]):
                    card = self._tableau[ci][idx]
                    if not card.face_up:
                        self._selected = None
                        badge = "FACE DOWN"
                    elif self._selected is None:
                        self._selected = ("tab", ci, idx)
                        legal = True
                        badge = f"SELECT {card.label()}"
                    elif self._selected == ("tab", ci, idx):
                        self._selected = None
                        legal = True
                        badge = "DESELECT"
                    else:
                        # Attempt to move currently selected card(s) onto column ci
                        self._move_attempts += 1
                        cards = self._selected_cards()
                        same_col = self._selected[0] == "tab" and self._selected[1] == ci
                        if cards and (not same_col) and self._can_move_to_tableau(cards[0], ci):
                            moved = self._pop_selected()
                            self._tableau[ci].extend(moved)
                            self._valid_moves += 1
                            self._cards_moved += len(moved)
                            legal = True
                            hit = True
                            badge = f"MOVE {moved[0].label()}->C{ci}"
                        else:
                            # Re-select clicked face-up card cleanly if move was illegal
                            self._selected = ("tab", ci, idx)
                            badge = "ILLEGAL/RESEL"
            else:
                self._selected = None
                badge = "OFF CARD"

            if legal:
                self._legal_clicks += 1

            sig_after = self._state_signature()
            if (
                self._last_click_xy is not None
                and sig_after == sig_before
                and math.hypot(action.x - self._last_click_xy[0], action.y - self._last_click_xy[1]) <= 0.03
            ):
                self._stuck_steps += 1
            self._last_click_xy = (action.x, action.y)
        elif action.type == "done":
            self._terminated = True
            self._termination_reason = "won" if self._foundation_total() == 52 else "premature_done"
            badge = "DONE"
        else:
            badge = f"IGNORED:{action.type.upper()}"

        if self._foundation_total() == 52:
            self._terminated = True
            self._termination_reason = "won"
            badge = "SOLITAIRE WON!"
        elif not self._terminated and self._steps >= self.max_steps:
            self._terminated = True
            self._termination_reason = "max_steps"

        obs = self._obs()
        hud = {
            "Found": f"{self._foundation_total()}/52",
            "Moved": self._cards_moved,
            "Draws": self._stock_draws,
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
        y_px: float | None = None
        if uid.startswith("tab_") and not uid.startswith("tab_empty_"):
            _, cs, is_ = uid.split("_")
            ci, idx = int(cs), int(is_)
            if ci < 7 and idx < len(self._tableau[ci]) - 1:
                # Non-top tableau cards are overlapped below their visible top strip
                y_px = 12.0
        pt = self._browser.get_element_point_norm(uid, y_px_from_top=y_px)
        if pt is None:
            return ArenaAction(type="done")
        return ArenaAction(type="click", x=pt[0], y=pt[1])

    def oracle_action(self) -> ArenaAction:
        """Simple 2-click greedy Klondike solver (for unit tests & reference demos)."""
        if self._selected is not None and self._oracle_pending_dst is not None:
            dst = self._oracle_pending_dst
            self._oracle_pending_dst = None
            return self._click_uid(dst)
        self._oracle_pending_dst = None

        # 1. Any tableau top card -> foundation
        for ci, col in enumerate(self._tableau):
            if col and self._can_move_to_foundation(col[-1], col[-1].suit):
                self._oracle_pending_dst = f"found_{col[-1].suit}"
                return self._click_uid(f"tab_{ci}_{len(col) - 1}")
        # 2. Waste top card -> foundation
        if self._waste and self._can_move_to_foundation(self._waste[-1], self._waste[-1].suit):
            self._oracle_pending_dst = f"found_{self._waste[-1].suit}"
            return self._click_uid("waste")
        # 3. Tableau run exposing a face-down card (or freeing empty col for King) -> tableau
        for ci, col in enumerate(self._tableau):
            first_up = next((i for i, c in enumerate(col) if c.face_up), None)
            if first_up is None:
                continue
            card = col[first_up]
            if first_up == 0 and card.rank == 13:
                continue  # don't shuttle a bottom King between empty columns
            for dj in range(7):
                if dj != ci and self._can_move_to_tableau(card, dj):
                    dst_uid = f"tab_{dj}_{len(self._tableau[dj]) - 1}" if self._tableau[dj] else f"tab_empty_{dj}"
                    self._oracle_pending_dst = dst_uid
                    return self._click_uid(f"tab_{ci}_{first_up}")
        # 4. Waste top -> tableau
        if self._waste:
            for dj in range(7):
                if self._can_move_to_tableau(self._waste[-1], dj):
                    dst_uid = f"tab_{dj}_{len(self._tableau[dj]) - 1}" if self._tableau[dj] else f"tab_empty_{dj}"
                    self._oracle_pending_dst = dst_uid
                    return self._click_uid("waste")
        # 5. Draw from stock / recycle
        return self._click_uid("stock")

    def episode_metrics(self) -> dict[str, Any]:
        denom = float(max(1, self._steps))
        won = self._foundation_total() == 52
        return {
            "success": bool(won),
            "won": bool(won),
            "legal_click_rate": round(self._legal_clicks / denom, 4),
            "valid_move_rate": round(self._valid_moves / float(max(1, self._move_attempts)), 4)
            if self._move_attempts > 0
            else 0.0,
            "cards_moved": int(self._cards_moved),
            "foundation_cards": int(self._foundation_total()),
            "stock_draws": int(self._stock_draws),
            "stuck_loop_rate": round(self._stuck_steps / denom, 4),
            "steps": int(self._steps),
        }
