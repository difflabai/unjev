"""3 strictly disjoint 960x576 visual games for data/unjev/md (Pillar 3).

Strict zero-leakage guarantees vs all 5 Arena suites (#242):
- `md_checkers`: 8x8 slate/ivory Checkers with Red/Gold circular discs (NO chess pieces, NO rank/file
  a-h/1-8 coords, NO wood chess palette, NO dark chess sidebar). Teaches 2-click grid select -> move.
- `md_pair_match`: Geometric SVG symbol pair-matching & color-dock sorting on cool slate/indigo canvas
  (NO playing cards, NO suits, NO green felt, NO Klondike tableau/foundations). Teaches 2-click visual matching.
- `md_gate_reflex`: Vertical orbital column & golden capture zone (NO horizontal runner, NO dino, NO cacti,
  NO JUMP text). Teaches deterministic spatial timing + KEY(enter/tab) & click reflexes.
"""

from __future__ import annotations

import copy
import random
from typing import Any

from unjev.md_env.schema import MD_HEIGHT, MD_WIDTH
from unjev.md_env.web_apps import BaseMdWebApp, SpanComputer, _sample_click_action
from unjev.sm_env.schema import BBox, SmAction, SmValidAction


# ===========================================================================
# Game 1: Visual Checkers (8x8, Red vs Dark Gold AI, Depth-3 AlphaBeta)
# ===========================================================================
# Board encoding: 0=empty, 1=Red man (moves up, dr=-1), 2=Red king, -1=AI man (moves down, dr=+1), -2=AI king
_CHECKERS_PALETTES: tuple[tuple[str, str, str], ...] = (
    ("#edf2f7", "#3b6978", "#1a202c"),  # Arctic slate-teal
    ("#f1f5f9", "#4c51bf", "#1e1b4b"),  # Cool cobalt
    ("#e2e8f0", "#334155", "#0f172a"),  # Modern steel
)


def _initial_checkers_board() -> list[list[int]]:
    b = [[0] * 8 for _ in range(8)]
    for r in range(3):
        for c in range(8):
            if (r + c) % 2 == 1:
                b[r][c] = -1
    for r in range(5, 8):
        for c in range(8):
            if (r + c) % 2 == 1:
                b[r][c] = 1
    return b


def _piece_dirs(val: int) -> tuple[tuple[int, int], ...]:
    if val == 1:
        return ((-1, -1), (-1, 1))
    if val == -1:
        return ((1, -1), (1, 1))
    return ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _legal_jumps_from(board: list[list[int]], r: int, c: int) -> list[tuple[int, int, int, int]]:
    """Return single-hop capture steps (tr, tc, mid_r, mid_c) from (r, c)."""
    val = board[r][c]
    if val == 0:
        return []
    side = 1 if val > 0 else -1
    out: list[tuple[int, int, int, int]] = []
    for dr, dc in _piece_dirs(val):
        mr, mc = r + dr, c + dc
        tr, tc = r + 2 * dr, c + 2 * dc
        if 0 <= tr < 8 and 0 <= tc < 8 and board[tr][tc] == 0:
            if board[mr][mc] * side < 0:
                out.append((tr, tc, mr, mc))
    return out


def _legal_moves_for_side(
    board: list[list[int]],
    side: int,
    locked_rc: tuple[int, int] | None = None,
) -> list[tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]]:
    """Return list of (src, dst, captured_or_None) respecting forced-capture rule."""
    jumps: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]] = []
    quiets: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]] = []

    coords = [locked_rc] if locked_rc is not None else [(r, c) for r in range(8) for c in range(8)]
    for r, c in coords:
        val = board[r][c]
        if val * side <= 0:
            continue
        for tr, tc, mr, mc in _legal_jumps_from(board, r, c):
            jumps.append(((r, c), (tr, tc), (mr, mc)))
        if not jumps and locked_rc is None:
            for dr, dc in _piece_dirs(val):
                tr, tc = r + dr, c + dc
                if 0 <= tr < 8 and 0 <= tc < 8 and board[tr][tc] == 0:
                    quiets.append(((r, c), (tr, tc), None))
    return jumps if jumps else quiets


def _apply_checkers_hop(
    board: list[list[int]],
    src: tuple[int, int],
    dst: tuple[int, int],
    cap: tuple[int, int] | None,
) -> tuple[list[list[int]], bool]:
    """Apply one hop, returning (new_board, promoted)."""
    nb = [row[:] for row in board]
    sr, sc = src
    tr, tc = dst
    val = nb[sr][sc]
    nb[sr][sc] = 0
    if cap is not None:
        nb[cap[0]][cap[1]] = 0
    promoted = False
    if val == 1 and tr == 0:
        val = 2
        promoted = True
    elif val == -1 and tr == 7:
        val = -2
        promoted = True
    nb[tr][tc] = val
    return nb, promoted


def _eval_checkers(board: list[list[int]]) -> float:
    score = 0.0
    for r in range(8):
        for c in range(8):
            v = board[r][c]
            if v == 1:
                score += 1.0 + 0.05 * (7 - r) + (0.04 if 2 <= c <= 5 else 0.0)
            elif v == 2:
                score += 1.85 + (0.04 if 2 <= c <= 5 else 0.0)
            elif v == -1:
                score -= 1.0 + 0.05 * r + (0.04 if 2 <= c <= 5 else 0.0)
            elif v == -2:
                score -= 1.85 + (0.04 if 2 <= c <= 5 else 0.0)
    return score


def _alphabeta_checkers(
    board: list[list[int]],
    side: int,
    depth: int,
    alpha: float,
    beta: float,
    locked_rc: tuple[int, int] | None = None,
) -> float:
    moves = _legal_moves_for_side(board, side, locked_rc=locked_rc)
    if not moves:
        return -50.0 * side
    if depth <= 0:
        return _eval_checkers(board)

    if side == 1:
        best = -1e9
        for src, dst, cap in moves:
            nb, prom = _apply_checkers_hop(board, src, dst, cap)
            if cap is not None and not prom and _legal_jumps_from(nb, dst[0], dst[1]):
                val = _alphabeta_checkers(nb, 1, depth, alpha, beta, locked_rc=dst)
            else:
                val = _alphabeta_checkers(nb, -1, depth - 1, alpha, beta, locked_rc=None)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = 1e9
        for src, dst, cap in moves:
            nb, prom = _apply_checkers_hop(board, src, dst, cap)
            if cap is not None and not prom and _legal_jumps_from(nb, dst[0], dst[1]):
                val = _alphabeta_checkers(nb, -1, depth, alpha, beta, locked_rc=dst)
            else:
                val = _alphabeta_checkers(nb, 1, depth - 1, alpha, beta, locked_rc=None)
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


def _best_checkers_hop(
    board: list[list[int]],
    side: int,
    rng: random.Random,
    depth: int = 3,
    locked_rc: tuple[int, int] | None = None,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None] | None:
    moves = _legal_moves_for_side(board, side, locked_rc=locked_rc)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]
    scored: list[tuple[float, Any]] = []
    for mv in moves:
        src, dst, cap = mv
        nb, prom = _apply_checkers_hop(board, src, dst, cap)
        if cap is not None and not prom and _legal_jumps_from(nb, dst[0], dst[1]):
            v = _alphabeta_checkers(nb, side, depth, -1e9, 1e9, locked_rc=dst)
        else:
            v = _alphabeta_checkers(nb, -side, depth - 1, -1e9, 1e9, locked_rc=None)
        scored.append((v if side == 1 else -v, mv))
    best_v = max(s for s, _ in scored)
    top = [mv for s, mv in scored if s >= best_v - 1e-6]
    return rng.choice(top)


class MdCheckersGame(BaseMdWebApp):
    """2-click 8x8 Visual Checkers with AlphaBeta solver (strictly disjoint from Chess!)."""

    family = "md_checkers"

    def __init__(self, seed: int, theme: str = "nord_frost") -> None:
        super().__init__(seed, theme)
        self.palette = _CHECKERS_PALETTES[seed % len(_CHECKERS_PALETTES)]
        self.board = _initial_checkers_board()
        # Advance 0..14 random full turns to generate rich mid-game & capture positions
        warm_turns = self.rng.randint(0, 12)
        for _ in range(warm_turns):
            for side in (1, -1):
                locked = None
                while True:
                    mvs = _legal_moves_for_side(self.board, side, locked_rc=locked)
                    if not mvs:
                        break
                    mv = _best_checkers_hop(self.board, side, self.rng, depth=1, locked_rc=locked) if self.rng.random() < 0.45 else self.rng.choice(mvs)
                    if mv is None:
                        break
                    self.board, prom = _apply_checkers_hop(self.board, mv[0], mv[1], mv[2])
                    if mv[2] is not None and not prom and _legal_jumps_from(self.board, mv[1][0], mv[1][1]):
                        locked = mv[1]
                    else:
                        break
            if not _legal_moves_for_side(self.board, 1):
                self.board = _initial_checkers_board()
                break

        self.selected: tuple[int, int] | None = None
        self.locked_jump: tuple[int, int] | None = None
        self.last_move: tuple[tuple[int, int], tuple[int, int]] | None = None
        self.red_hops_done = 0
        self.max_red_hops = self.rng.randint(4, 7)
        self._planned_hop: tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None] | None = None
        self.instruction = (
            "Play Checkers as Red: click a Red disc to select it, then click a legal diagonal square or jump capture."
        )

    def _ai_reply(self) -> None:
        locked = None
        while True:
            mvs = _legal_moves_for_side(self.board, -1, locked_rc=locked)
            if not mvs:
                break
            mv = _best_checkers_hop(self.board, -1, self.rng, depth=2, locked_rc=locked) if self.rng.random() < 0.6 else self.rng.choice(mvs)
            if mv is None:
                break
            self.board, prom = _apply_checkers_hop(self.board, mv[0], mv[1], mv[2])
            self.last_move = (mv[0], mv[1])
            if mv[2] is not None and not prom and _legal_jumps_from(self.board, mv[1][0], mv[1][1]):
                locked = mv[1]
            else:
                break

    def render_html(self) -> str:
        light_sq, dark_sq, bg_col = self.palette
        red_cnt = sum(1 for r in range(8) for c in range(8) if self.board[r][c] > 0)
        ai_cnt = sum(1 for r in range(8) for c in range(8) if self.board[r][c] < 0)

        squares: list[str] = []
        for r in range(8):
            for c in range(8):
                is_dark = (r + c) % 2 == 1
                sq_bg = dark_sq if is_dark else light_sq
                extra = ""
                if self.selected == (r, c):
                    extra = "box-shadow:inset 0 0 0 4px #facc15;"
                elif self.last_move is not None and (r, c) in self.last_move:
                    extra = "box-shadow:inset 0 0 0 3px rgba(56,189,248,0.65);"
                v = self.board[r][c]
                piece_svg = ""
                if v != 0:
                    if v > 0:
                        fill, rim = "#ef4444", "#991b1b"
                    else:
                        fill, rim = "#f59e0b", "#78350f"
                    crown = (
                        "<polygon points='24,13 27,21 35,21 29,26 31,34 24,29 17,34 19,26 13,21 21,21' fill='#fef08a'/>"
                        if abs(v) == 2
                        else "<circle cx='24' cy='24' r='11' fill='none' stroke='rgba(255,255,255,0.45)' stroke-width='2.2'/>"
                    )
                    piece_svg = (
                        f"<svg width='48' height='48' viewBox='0 0 48 48'>"
                        f"<circle cx='24' cy='26' r='19' fill='rgba(0,0,0,0.32)'/>"
                        f"<circle cx='24' cy='24' r='18' fill='{fill}' stroke='{rim}' stroke-width='3'/>"
                        f"{crown}</svg>"
                    )
                squares.append(
                    f"<div class='sq' data-uid='sq_{r}_{c}' style='background:{sq_bg};{extra}'>{piece_svg}</div>"
                )

        sel_str = "Piece Selected" if self.selected is not None else "Select Red Disc"
        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden; background: {bg_col};
  color: #f8fafc; font-family: 'Liberation Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; align-items: center; padding: 14px 24px; gap: 12px; }}
.hud {{ width: 680px; height: 42px; background: rgba(255,255,255,0.10); border-radius: 10px;
  display: flex; align-items: center; justify-content: space-between; padding: 0 18px; font-weight: 800; font-size: 15px; }}
.board {{ display: grid; grid-template-columns: repeat(8, 58px); grid-template-rows: repeat(8, 58px);
  border: 4px solid #94a3b8; border-radius: 8px; overflow: hidden; box-shadow: 0 12px 30px rgba(0,0,0,0.45); }}
.sq {{ width: 58px; height: 58px; display: flex; align-items: center; justify-content: center; cursor: pointer; }}
</style></head><body><div class="shell">
  <div class="hud">
    <span>CHECKERS BOARD · Match #{self.seed % 9997}</span>
    <span>Red: {red_cnt} &nbsp;|&nbsp; Amber: {ai_cnt} &nbsp;|&nbsp; {sel_str}</span>
  </div>
  <div class="board">{''.join(squares)}</div>
</div></body></html>"""

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        mvs = _legal_moves_for_side(self.board, 1, locked_rc=self.locked_jump)
        if not mvs or self.red_hops_done >= self.max_red_hops:
            self.done = True
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"

        if self._planned_hop is None or self._planned_hop not in mvs:
            self._planned_hop = _best_checkers_hop(self.board, 1, self.rng, depth=3, locked_rc=self.locked_jump)
        assert self._planned_hop is not None
        src, dst, cap = self._planned_hop

        if self.selected != src:
            # Click 1: select own Red disc (emit all legal source pieces as multimodal alternatives if quiet)
            a, v = _sample_click_action(self.rng, f"sq_{src[0]}_{src[1]}", dom_boxes, mode_id=f"sel_{src[0]}_{src[1]}")
            valids = [v]
            seen = {src}
            for s2, _, _ in mvs:
                if s2 not in seen:
                    seen.add(s2)
                    _, v2 = _sample_click_action(self.rng, f"sq_{s2[0]}_{s2[1]}", dom_boxes, mode_id=f"sel_{s2[0]}_{s2[1]}")
                    valids.append(v2)
            return a, valids, False, "select_disc"

        # Click 2: click destination square (capture or diagonal step)
        a, v = _sample_click_action(self.rng, f"sq_{dst[0]}_{dst[1]}", dom_boxes, mode_id=f"dst_{dst[0]}_{dst[1]}")
        valids = [v]
        for s2, d2, _ in mvs:
            if s2 == src and d2 != dst:
                _, v2 = _sample_click_action(self.rng, f"sq_{d2[0]}_{d2[1]}", dom_boxes, mode_id=f"dst_{d2[0]}_{d2[1]}")
                valids.append(v2)
        return a, valids, False, "capture_jump" if cap is not None else "move_disc"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        if action.type == "click" and hit_uid.startswith("sq_"):
            _, rs, cs = hit_uid.split("_")
            rc = (int(rs), int(cs))
            mvs = _legal_moves_for_side(self.board, 1, locked_rc=self.locked_jump)
            if self.selected is None:
                if any(s == rc for s, _, _ in mvs):
                    self.selected = rc
            else:
                match = next((mv for mv in mvs if mv[0] == self.selected and mv[1] == rc), None)
                if match is not None:
                    self.board, prom = _apply_checkers_hop(self.board, match[0], match[1], match[2])
                    self.last_move = (match[0], match[1])
                    self.red_hops_done += 1
                    self._planned_hop = None
                    if match[2] is not None and not prom and _legal_jumps_from(self.board, rc[0], rc[1]):
                        self.locked_jump = rc
                        self.selected = rc
                    else:
                        self.locked_jump = None
                        self.selected = None
                        if self.red_hops_done < self.max_red_hops:
                            self._ai_reply()
                elif any(s == rc for s, _, _ in mvs):
                    self.selected = rc


# ===========================================================================
# Game 2: Geometric Tile Pair-Match & Color-Dock Sort (strictly NO cards/felt!)
# ===========================================================================
_GEO_SHAPES: tuple[tuple[str, str, str], ...] = (
    ("circle", "#0284c7", "<circle cx='32' cy='32' r='18' fill='#0284c7'/>"),
    ("triangle", "#ea580c", "<polygon points='32,12 52,50 12,50' fill='#ea580c'/>"),
    ("hex", "#7c3aed", "<polygon points='32,10 50,21 50,43 32,54 14,43 14,21' fill='#7c3aed'/>"),
    ("star", "#d97706", "<polygon points='32,10 38,24 53,26 42,36 45,51 32,43 19,51 22,36 11,26 26,24' fill='#d97706'/>"),
    ("plus", "#0d9488", "<path d='M25,12 H39 V25 H52 V39 H39 V52 H25 V39 H12 V25 H25 Z' fill='#0d9488'/>"),
    ("ring", "#db2777", "<circle cx='32' cy='32' r='17' fill='none' stroke='#db2777' stroke-width='8'/>"),
)


class MdPairMatchGame(BaseMdWebApp):
    """2-click geometric tile pair matching OR ascending color-dock sorting (NO playing cards/felt)."""

    family = "md_pair_match"

    def __init__(self, seed: int, theme: str = "indigo_saas") -> None:
        super().__init__(seed, theme)
        self.mode = "pair_clear" if (seed % 2 == 0) else "dock_sort"
        self.selected: int | None = None
        if self.mode == "pair_clear":
            # 10 or 12 geometric tiles (5 or 6 matched pairs)
            n_pairs = self.rng.choice([4, 5])
            chosen = list(range(n_pairs))
            tiles = chosen + chosen
            self.rng.shuffle(tiles)
            self.tiles: list[int | None] = tiles  # None = cleared
            self.instruction = "Match identical geometric tiles in pairs by clicking one tile and then its matching twin until the grid is empty."
        else:
            # 6 numbered geometric blocks (1..3 Cyan, 1..3 Coral) -> 2-click move onto matching dock in ascending order
            items = [("cyan", r) for r in range(1, 4)] + [("coral", r) for r in range(1, 4)]
            self.rng.shuffle(items)
            self.tray: list[tuple[str, int] | None] = items
            self.docks: dict[str, int] = {"cyan": 0, "coral": 0}
            self.instruction = "Move numbered geometric blocks onto their matching color dock in ascending order (1 to 3) by clicking a block and then its dock."

    def render_html(self) -> str:
        if self.mode == "pair_clear":
            rem = sum(1 for t in self.tiles if t is not None)
            cells = []
            for i, sid in enumerate(self.tiles):
                if sid is None:
                    cells.append("<div class='tile cleared'></div>")
                else:
                    name, col, svg = _GEO_SHAPES[sid]
                    sel = " selected" if self.selected == i else ""
                    cells.append(
                        f"<div class='tile{sel}' data-uid='tile_{i}'>"
                        f"<svg width='64' height='64' viewBox='0 0 64 64'>{svg}</svg>"
                        f"<span class='t-lbl' style='color:{col};'>{sid + 1}</span></div>"
                    )
            cols = 4 if len(self.tiles) == 8 else 5
            body = (
                f"<div class='hdr'><span>GEOMETRIC PAIR MATCH · #{self.seed % 9997}</span><span>Tiles Remaining: {rem}</span></div>"
                f"<div class='grid' style='grid-template-columns:repeat({cols}, 122px);'>{''.join(cells)}</div>"
            )
        else:
            docks_html = ""
            for col_name, hx in (("cyan", "#0284c7"), ("coral", "#ea580c")):
                lvl = self.docks[col_name]
                docks_html += (
                    f"<div class='dock' data-uid='dock_{col_name}' style='border-color:{hx};'>"
                    f"<div class='dock-title' style='color:{hx};'>{col_name.upper()} DOCK</div>"
                    f"<div class='dock-val'>{lvl} / 3</div>"
                    f"<div class='dock-next'>Next: {lvl + 1 if lvl < 3 else 'FULL'}</div></div>"
                )
            tray_html = ""
            for i, it in enumerate(self.tray):
                if it is None:
                    tray_html += "<div class='tile cleared'></div>"
                else:
                    cname, rank = it
                    hx = "#0284c7" if cname == "cyan" else "#ea580c"
                    sel = " selected" if self.selected == i else ""
                    shape = (
                        f"<polygon points='32,10 52,22 52,42 32,54 12,42 12,22' fill='{hx}'/>"
                        if cname == "cyan"
                        else f"<rect x='14' y='14' width='36' height='36' rx='8' fill='{hx}'/>"
                    )
                    tray_html += (
                        f"<div class='tile{sel}' data-uid='tray_{i}'>"
                        f"<svg width='64' height='64' viewBox='0 0 64 64'>{shape}"
                        f"<text x='32' y='39' text-anchor='middle' fill='#fff' font-size='22' font-weight='900'>{rank}</text></svg>"
                        f"<span class='t-lbl' style='color:{hx};'>{cname.upper()} #{rank}</span></div>"
                    )
            body = (
                f"<div class='hdr'><span>SEQUENCE DOCK SORT · #{self.seed % 9997}</span><span>Cyan: {self.docks['cyan']}/3 · Coral: {self.docks['coral']}/3</span></div>"
                f"<div class='dock-row'>{docks_html}</div>"
                f"<div class='grid' style='grid-template-columns:repeat(3, 134px);'>{tray_html}</div>"
            )

        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
  color: #1e1b4b; font-family: 'Liberation Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; align-items: center; padding: 20px 28px; gap: 20px; }}
.hdr {{ width: 820px; height: 46px; background: #312e81; color: #f8fafc; border-radius: 12px;
  display: flex; align-items: center; justify-content: space-between; padding: 0 20px; font-weight: 800; font-size: 16px; }}
.grid {{ display: grid; gap: 16px; justify-content: center; align-content: center; }}
.tile {{ width: 122px; height: 122px; background: #ffffff; border: 2.5px solid #c7d2fe; border-radius: 16px;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
  box-shadow: 0 4px 12px rgba(49,46,129,0.12); cursor: pointer; }}
.tile.selected {{ border: 4px solid #f59e0b; box-shadow: 0 0 0 4px rgba(245,158,11,0.40); background: #fffbeb; }}
.tile.cleared {{ background: rgba(49,46,129,0.06); border: 2px dashed rgba(49,46,129,0.18); box-shadow: none; }}
.t-lbl {{ font-size: 14px; font-weight: 900; }}
.dock-row {{ display: flex; gap: 36px; }}
.dock {{ width: 220px; height: 112px; background: #ffffff; border: 3px solid #6366f1; border-radius: 16px;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
  box-shadow: 0 4px 14px rgba(0,0,0,0.08); cursor: pointer; }}
.dock-title {{ font-size: 15px; font-weight: 900; letter-spacing: 0.05em; }}
.dock-val {{ font-size: 26px; font-weight: 900; }}
.dock-next {{ font-size: 12px; color: #475569; font-weight: 700; }}
</style></head><body><div class="shell">{body}</div></body></html>"""

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.mode == "pair_clear":
            open_idxs = [i for i, t in enumerate(self.tiles) if t is not None]
            if not open_idxs:
                return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
            if self.selected is None:
                # Multimodal: any open tile is a valid first selection!
                valids = []
                acts = []
                for idx in open_idxs:
                    a, v = _sample_click_action(self.rng, f"tile_{idx}", dom_boxes)
                    acts.append(a)
                    valids.append(v)
                pick = self.rng.randrange(len(acts))
                return acts[pick], valids, False, "select_pair_first"
            # Must click matching twin
            target_sid = self.tiles[self.selected]
            twin = next(i for i in open_idxs if i != self.selected and self.tiles[i] == target_sid)
            a, v = _sample_click_action(self.rng, f"tile_{twin}", dom_boxes)
            return a, [v], False, "click_pair_twin"

        # dock_sort
        ready = [
            i for i, it in enumerate(self.tray)
            if it is not None and it[1] == self.docks[it[0]] + 1
        ]
        if not ready:
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if self.selected is None or self.selected not in ready:
            valids = []
            acts = []
            for idx in ready:
                a, v = _sample_click_action(self.rng, f"tray_{idx}", dom_boxes)
                acts.append(a)
                valids.append(v)
            pick = self.rng.randrange(len(acts))
            return acts[pick], valids, False, "select_dock_tile"
        it = self.tray[self.selected]
        assert it is not None
        a, v = _sample_click_action(self.rng, f"dock_{it[0]}", dom_boxes)
        return a, [v], False, "place_on_dock"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        if action.type != "click":
            return
        if self.mode == "pair_clear" and hit_uid.startswith("tile_"):
            idx = int(hit_uid[5:])
            if self.tiles[idx] is None:
                return
            if self.selected is None:
                self.selected = idx
            elif self.selected == idx:
                self.selected = None
            elif self.tiles[self.selected] == self.tiles[idx]:
                self.tiles[self.selected] = None
                self.tiles[idx] = None
                self.selected = None
            else:
                self.selected = idx
        elif self.mode == "dock_sort":
            if hit_uid.startswith("tray_"):
                idx = int(hit_uid[5:])
                if self.tray[idx] is not None:
                    self.selected = idx
            elif hit_uid.startswith("dock_") and self.selected is not None:
                col = hit_uid[5:]
                it = self.tray[self.selected]
                if it is not None and it[0] == col and it[1] == self.docks[col] + 1:
                    self.docks[col] += 1
                    self.tray[self.selected] = None
                    self.selected = None


# ===========================================================================
# Game 3: Vertical Orbital Gate Reflex (strictly NO dino/cacti/horizontal runner!)
# ===========================================================================
class MdGateReflexGame(BaseMdWebApp):
    """Vertical descending-orb capture game teaching spatial timing + KEY(enter/tab) & click triggers."""

    family = "md_gate_reflex"

    def __init__(self, seed: int, theme: str = "graphite_pro") -> None:
        super().__init__(seed, theme)
        self.gate_top = 265
        self.gate_bot = 345
        self.orb_y = self.rng.choice([70, 114, 158])
        self.speed = 44
        self.captured = 0
        self.target_captures = self.rng.choice([2, 3])
        self.steps = 0
        self.max_steps = 16
        self.prefer_key = self.rng.choice(["enter", "enter", "tab", "click"])
        self.instruction = (
            "Capture falling energy orbs inside the golden Capture Zone by pressing Enter, Tab, "
            "or clicking Pulse; click Hold while the orb is above the zone."
        )

    def _in_gate(self) -> bool:
        return self.gate_top <= self.orb_y <= self.gate_bot

    def render_html(self) -> str:
        in_z = self._in_gate()
        orb_col = "#facc15" if in_z else "#38bdf8"
        gate_fill = "rgba(250,204,21,0.32)" if in_z else "rgba(250,204,21,0.16)"
        gate_stroke = "#facc15" if in_z else "#ca8a04"
        status = "ORB IN CAPTURE ZONE!" if in_z else "DESCENDING..."
        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; overflow: hidden;
  background: radial-gradient(circle at 50% 20%, #1e1b4b 0%, #09090b 100%);
  color: #f8fafc; font-family: 'Liberation Sans', sans-serif; }}
.shell {{ width: {MD_WIDTH}px; height: {MD_HEIGHT}px; display: flex; flex-direction: column; padding: 16px 32px; gap: 12px; }}
.hdr {{ display: flex; align-items: center; justify-content: space-between; padding-bottom: 10px;
  border-bottom: 1.5px solid #312e81; font-weight: 800; font-size: 18px; }}
.main {{ flex: 1; display: flex; align-items: center; justify-content: center; gap: 48px; }}
.tube {{ width: 260px; height: 420px; background: #0f172a; border: 2px solid #4338ca; border-radius: 18px;
  overflow: hidden; box-shadow: 0 10px 30px rgba(0,0,0,0.45); }}
.side {{ width: 280px; display: flex; flex-direction: column; gap: 16px; }}
.stat {{ background: rgba(255,255,255,0.07); border: 1.5px solid #312e81; border-radius: 12px; padding: 14px 18px; }}
.stat-lbl {{ font-size: 12px; color: #94a3b8; font-weight: 800; text-transform: uppercase; }}
.stat-val {{ font-size: 24px; font-weight: 900; margin-top: 4px; color: {orb_col}; }}
.btn-pulse {{ height: 58px; border: none; border-radius: 12px; background: #eab308; color: #09090b;
  font-size: 20px; font-weight: 900; cursor: pointer; letter-spacing: 0.05em; }}
.btn-hold {{ height: 48px; border: 2px solid #475569; border-radius: 12px; background: #1e293b; color: #e2e8f0;
  font-size: 16px; font-weight: 800; cursor: pointer; }}
</style></head><body><div class="shell">
  <div class="hdr">
    <span>ORBITAL GATE CAPTURE · #{self.seed % 9997}</span>
    <span>CAPTURED {self.captured}/{self.target_captures} &nbsp;|&nbsp; STEP {self.steps}/{self.max_steps}</span>
  </div>
  <div class="main">
    <div class="tube">
      <svg width="260" height="420" viewBox="0 0 260 420">
        <line x1="130" y1="0" x2="130" y2="420" stroke="#1e293b" stroke-width="4" stroke-dasharray="8 8"/>
        <rect x="14" y="{self.gate_top}" width="232" height="{self.gate_bot - self.gate_top}" rx="10"
              fill="{gate_fill}" stroke="{gate_stroke}" stroke-width="3"/>
        <text x="130" y="{self.gate_top + 18}" text-anchor="middle" fill="#fde047" font-size="11" font-weight="900">GOLDEN CAPTURE ZONE</text>
        <circle cx="130" cy="{self.orb_y}" r="24" fill="{orb_col}" opacity="0.25"/>
        <circle cx="130" cy="{self.orb_y}" r="16" fill="{orb_col}" stroke="#ffffff" stroke-width="3"/>
      </svg>
    </div>
    <div class="side">
      <div class="stat"><div class="stat-lbl">Orb Telemetry</div><div class="stat-val">{status}</div></div>
      <div class="stat"><div class="stat-lbl">Goal Progress</div><div class="stat-val">{self.captured} / {self.target_captures} Orbs</div></div>
      <button class="btn-pulse" data-uid="btn_pulse">PULSE (Enter / Tab)</button>
      <button class="btn-hold" data-uid="btn_hold">HOLD (Wait 1 Tick)</button>
    </div>
  </div>
</div></body></html>"""

    def oracle_step(self, dom_boxes: dict[str, BBox], span_computer: SpanComputer):
        if self.captured >= self.target_captures or self.steps >= self.max_steps:
            return SmAction(type="done"), [SmValidAction(type="done", mode_id="done")], False, "done"
        if self._in_gate():
            k_ent = SmAction(type="key", key="enter")
            v_ent = SmValidAction(type="key", mode_id="key_enter", key="enter")
            k_tab = SmAction(type="key", key="tab")
            v_tab = SmValidAction(type="key", mode_id="key_tab", key="tab")
            c_act, v_clk = _sample_click_action(self.rng, "btn_pulse", dom_boxes)
            valids = [v_ent, v_tab, v_clk]
            if self.prefer_key == "enter":
                return k_ent, valids, False, "capture_enter"
            if self.prefer_key == "tab":
                return k_tab, valids, False, "capture_tab"
            return c_act, valids, False, "capture_click"
        # Outside gate: wait cleanly
        c_act, v_clk = _sample_click_action(self.rng, "btn_hold", dom_boxes)
        k_esc = SmAction(type="key", key="escape")
        v_esc = SmValidAction(type="key", mode_id="key_escape", key="escape")
        if self.rng.random() < 0.3:
            return k_esc, [v_esc, v_clk], False, "wait_escape"
        return c_act, [v_clk, v_esc], False, "wait_hold"

    def apply(self, action: SmAction, hit_uid: str) -> None:
        if action.type == "done":
            self.done = True
            return
        self.steps += 1
        fired = (action.type == "key" and action.key in ("enter", "tab")) or (
            action.type == "click" and hit_uid == "btn_pulse"
        )
        if fired and self._in_gate():
            self.captured += 1
            self.orb_y = self.rng.choice([70, 114, 158])
        else:
            self.orb_y += self.speed
            if self.orb_y > 395:
                self.orb_y = 70


_GAME_CLASSES: dict[str, type[BaseMdWebApp]] = {
    "md_checkers": MdCheckersGame,
    "md_pair_match": MdPairMatchGame,
    "md_gate_reflex": MdGateReflexGame,
}


def make_md_game(family: str, seed: int) -> BaseMdWebApp:
    if family not in _GAME_CLASSES:
        raise ValueError(f"Unknown Pillar-3 game family {family!r}")
    return _GAME_CLASSES[family](seed=seed)


__all__ = [
    "MdCheckersGame",
    "MdGateReflexGame",
    "MdPairMatchGame",
    "make_md_game",
]
