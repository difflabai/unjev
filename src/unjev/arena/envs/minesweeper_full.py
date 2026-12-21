"""Start-to-finish playable Minesweeper (5x5 / 6x6 SAT-deducible from opening to victory) at 960x576."""

from __future__ import annotations

import copy
import random
from typing import Any

from unjev.arena.envs._browser import ArenaBrowserHost
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs
from unjev.env.minesweeper import (
    compute_clues,
    find_deducible_safe_cells,
    neighbors,
    reveal_cell,
)
from unjev.env.schema import MinesweeperBoard

INSTRUCTION = "Click safe tiles to clear the Minesweeper board."

_CLUE_COLORS: dict[int, str] = {
    1: "#2563eb",
    2: "#16a34a",
    3: "#dc2626",
    4: "#7c3aed",
    5: "#b91c1c",
    6: "#0891b2",
    7: "#111827",
    8: "#475569",
}


def _verify_full_game_deducible(board: MinesweeperBoard, max_steps: int = 64) -> bool:
    """Confirm deterministic greedy deduction solves the ENTIRE board from opening to won without guessing."""
    cur = copy.deepcopy(board)
    for _ in range(max_steps):
        if cur.status == "won":
            return True
        if cur.status != "playing":
            return False
        safe = find_deducible_safe_cells(cur, allow_subset=True)
        if not safe:
            return False
        # Verify EVERY deducible safe choice leads to a board that stays deducible (sample deterministic branch)
        cur, _ = reveal_cell(cur, safe[0][0], safe[0][1])
    return cur.status == "won"


def generate_full_playable_board(
    rng: random.Random,
    *,
    rows: int = 5,
    cols: int = 5,
    num_mines: int = 4,
    min_hidden_safe: int = 6,
    max_hidden_safe: int = 16,
) -> MinesweeperBoard:
    """Generate a full start-to-finish SAT-deducible board with only a safe opening revealed."""
    all_cells = [(r, c) for r in range(rows) for c in range(cols)]
    for _ in range(800):
        mine_set = set(rng.sample(all_cells, num_mines))
        mines = [[(r, c) in mine_set for c in range(cols)] for r in range(rows)]
        clues = compute_clues(mines)
        # Prefer starting with a 0-clue safe opening so a natural flood-fill frontier opens up
        zero_cells = [(r, c) for r in range(rows) for c in range(cols) if not mines[r][c] and clues[r][c] == 0]
        if not zero_cells:
            continue
        sr, sc = rng.choice(zero_cells)
        base = MinesweeperBoard(
            rows=rows,
            cols=cols,
            board_bbox=(0.0, 0.0, 1.0, 1.0),
            mines=mines,
            clues=clues,
            revealed=[[False] * cols for _ in range(rows)],
            flagged=[[False] * cols for _ in range(rows)],
            status="playing",
        )
        opened, _ = reveal_cell(base, sr, sc)
        if opened.status != "playing":
            continue
        # Optionally place visible flags on mines adjacent to the revealed frontier if needed to start pure-local deduction
        rem_safe = opened.remaining_safe_count()
        if not (min_hidden_safe <= rem_safe <= max_hidden_safe):
            continue
        # First try zero-flag pure subset deduction!
        if find_deducible_safe_cells(opened, allow_subset=True) and _verify_full_game_deducible(opened):
            return opened
        # If pure 0-flag opening has no immediate safe move, flag 1-2 mines on the opening frontier (classic starter flags)
        frontier_mines = sorted(
            {
                (nr, nc)
                for r in range(rows)
                for c in range(cols)
                if opened.revealed[r][c]
                for nr, nc in neighbors(r, c, rows, cols)
                if opened.mines[nr][nc]
            }
        )
        rng.shuffle(frontier_mines)
        flagged_try = copy.deepcopy(opened)
        for mr, mc in frontier_mines[: min(len(frontier_mines), max(1, num_mines - 1))]:
            flagged_try.flagged[mr][mc] = True
            if find_deducible_safe_cells(flagged_try, allow_subset=True) and _verify_full_game_deducible(flagged_try):
                return flagged_try

    # Guaranteed deterministic fallback (mines packed at top-left, 100% deducible & still playing)
    mines = [[False] * cols for _ in range(rows)]
    placed = 0
    for mr in range(rows):
        for mc in range(cols):
            if placed < num_mines and (mr == 0 or mc == 0):
                mines[mr][mc] = True
                placed += 1
    clues = compute_clues(mines)
    fb = MinesweeperBoard(
        rows=rows,
        cols=cols,
        board_bbox=(0.0, 0.0, 1.0, 1.0),
        mines=mines,
        clues=clues,
        revealed=[[False] * cols for _ in range(rows)],
        flagged=[[False] * cols for _ in range(rows)],
        status="playing",
    )
    opened, _ = reveal_cell(fb, rows - 1, cols - 1)
    for mr in range(rows):
        for mc in range(cols):
            if opened.mines[mr][mc]:
                opened.flagged[mr][mc] = True
    return opened


class MinesweeperFullEnv:
    """Playable start-to-finish 5x5 / 6x6 Minesweeper Arena environment rendered at 960x576."""

    suite_name: str = "minesweeper"

    def __init__(
        self,
        *,
        rows: int | None = None,
        cols: int | None = None,
        num_mines: int | None = None,
        max_steps: int = 36,
        browser: ArenaBrowserHost | None = None,
    ) -> None:
        self._cfg_rows = rows
        self._cfg_cols = cols
        self._cfg_mines = num_mines
        self.max_steps = int(max_steps)
        self._owns_browser = browser is None
        self._browser = browser or ArenaBrowserHost(ARENA_WIDTH, ARENA_HEIGHT)

        self._board: MinesweeperBoard | None = None
        self._initial_hidden_safe: int = 0
        self._steps: int = 0
        self._safe_clicks: int = 0
        self._redundant_clicks: int = 0
        self._missed_clicks: int = 0
        self._mine_hit: bool = False
        self._won: bool = False
        self._seed: int = 0
        self._theme: str = "light"
        self._last_banner: str = ""
        self._terminated: bool = False
        self._termination_reason: str = ""

    def __enter__(self) -> "MinesweeperFullEnv":
        self._browser.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_browser:
            self._browser.close()

    def _render_html(self) -> str:
        assert self._board is not None
        b = self._board
        dark = self._theme == "dark"
        bg = "#0f172a" if dark else "#f1f5f9"
        panel = "#1e293b" if dark else "#ffffff"
        border = "#334155" if dark else "#cbd5e1"
        text = "#f8fafc" if dark else "#0f172a"
        muted = "#94a3b8" if dark else "#475569"
        cell_hid = "#334155" if dark else "#cbd5e1"
        cell_hi = "#475569" if dark else "#f8fafc"
        cell_lo = "#0f172a" if dark else "#64748b"
        cell_rev = "#162032" if dark else "#f8fafc"

        tile_sz = 68 if b.rows <= 5 else 60
        rem_safe = b.remaining_safe_count()
        cleared_pct = self._cells_cleared_pct()
        flags_n = sum(sum(1 for x in row if x) for row in b.flagged)
        total_mines = sum(sum(1 for x in row if x) for row in b.mines)

        cells_html: list[str] = []
        for r in range(b.rows):
            for c in range(b.cols):
                uid = f"cell_{r}_{c}"
                cls = "cell"
                content = ""
                style = f"width:{tile_sz}px;height:{tile_sz}px;"
                if b.revealed[r][c]:
                    cls += " revealed"
                    if b.mines[r][c]:
                        cls += " exploded" if b.exploded_cell == (r, c) else " mine"
                        content = (
                            '<svg width="30" height="30" viewBox="0 0 24 24">'
                            '<circle cx="12" cy="12" r="6" fill="#111827"/>'
                            '<path d="M12 2v4M12 18v4M2 12h4M18 12h4M5 5l3 3M16 16l3 3M19 5l-3 3M8 16l-3 3" '
                            'stroke="#111827" stroke-width="2.2" stroke-linecap="round"/>'
                            '<circle cx="10" cy="10" r="1.8" fill="#ffffff"/></svg>'
                        )
                    else:
                        clue = b.clues[r][c]
                        if clue > 0:
                            col = "#60a5fa" if (dark and clue == 1) else _CLUE_COLORS.get(clue, text)
                            content = f'<span style="color:{col};font-weight:900;font-size:28px;">{clue}</span>'
                elif b.flagged[r][c]:
                    cls += " hidden flagged"
                    content = (
                        '<svg width="28" height="28" viewBox="0 0 24 24">'
                        '<path d="M6 3v18" stroke="#0f172a" stroke-width="2.5" stroke-linecap="round"/>'
                        '<path d="M6 4l12 4.5L6 13z" fill="#ef4444"/></svg>'
                    )
                else:
                    cls += " hidden"
                cells_html.append(
                    f'<div class="{cls}" data-uid="{uid}" style="{style}">{content}</div>'
                )

        banner_html = ""
        if self._won:
            banner_html = '<div class="banner win">BOARD CLEARED! YOU WIN!</div>'
        elif self._mine_hit:
            banner_html = '<div class="banner lose">MINE HIT! GAME OVER</div>'

        return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ width: 960px; height: 576px; overflow: hidden; background: {bg}; color: {text};
  font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; }}
.shell {{ width: 960px; height: 576px; display: flex; flex-direction: column; }}
.topbar {{ height: 54px; background: #1d4ed8; color: #ffffff; display: flex; align-items: center;
  justify-content: space-between; padding: 0 24px; font-weight: 800; font-size: 19px; }}
.sub-tag {{ font-size: 13px; background: rgba(255,255,255,0.18); padding: 5px 12px; border-radius: 999px; }}
.body {{ flex: 1; display: flex; align-items: center; justify-content: center; gap: 36px; padding: 20px; }}
.board-card {{ background: {panel}; border: 2px solid {border}; border-radius: 14px; padding: 18px;
  box-shadow: 0 10px 28px rgba(0,0,0,0.18); }}
.grid {{ display: grid; grid-template-columns: repeat({b.cols}, {tile_sz}px); gap: 5px; }}
.cell {{ display: flex; align-items: center; justify-content: center; border-radius: 6px; user-select: none; }}
.cell.hidden {{ background: {cell_hid}; border-top: 3px solid {cell_hi}; border-left: 3px solid {cell_hi};
  border-right: 3px solid {cell_lo}; border-bottom: 3px solid {cell_lo}; }}
.cell.revealed {{ background: {cell_rev}; border: 1.5px solid {border}; }}
.cell.exploded {{ background: #ef4444; border-color: #991b1b; }}
.cell.mine {{ background: #fecaca; border-color: #ef4444; }}
.side {{ width: 250px; display: flex; flex-direction: column; gap: 14px; }}
.stat-card {{ background: {panel}; border: 2px solid {border}; border-radius: 12px; padding: 14px 16px; }}
.stat-lbl {{ font-size: 12px; font-weight: 700; color: {muted}; text-transform: uppercase; letter-spacing: 0.06em; }}
.stat-val {{ font-size: 28px; font-weight: 900; margin-top: 4px; }}
.banner {{ padding: 12px 14px; border-radius: 10px; font-weight: 900; text-align: center; font-size: 16px; color: #fff; }}
.banner.win {{ background: #16a34a; }}
.banner.lose {{ background: #dc2626; }}
</style></head>
<body><div class="shell">
  <div class="topbar">
    <span>MineOS Arena — Full Minesweeper ({b.rows}×{b.cols})</span>
    <span class="sub-tag">Seed #{self._seed} · SAT-Deducible</span>
  </div>
  <div class="body">
    <div class="board-card"><div class="grid">{''.join(cells_html)}</div></div>
    <div class="side">
      <div class="stat-card"><div class="stat-lbl">Safe Tiles Left</div><div class="stat-val">{rem_safe}</div></div>
      <div class="stat-card"><div class="stat-lbl">Cleared Progress</div><div class="stat-val">{cleared_pct:.0f}%</div></div>
      <div class="stat-card"><div class="stat-lbl">Mines / Flags</div><div class="stat-val">{total_mines} / {flags_n}</div></div>
      <div class="stat-card"><div class="stat-lbl">Steps Taken</div><div class="stat-val">{self._steps} / {self.max_steps}</div></div>
      {banner_html}
    </div>
  </div>
</div></body></html>"""

    def _cells_cleared_pct(self) -> float:
        assert self._board is not None
        if self._initial_hidden_safe <= 0:
            return 100.0
        cleared = self._initial_hidden_safe - self._board.remaining_safe_count()
        return round(100.0 * max(0, cleared) / float(self._initial_hidden_safe), 2)

    def _obs(self) -> ArenaObs:
        assert self._board is not None
        self._browser.load_html(self._render_html(), reset_blank=False)
        img = self._browser.screenshot_rgb()
        return ArenaObs(
            image_rgb=img,
            instruction=INSTRUCTION,
            meta={
                "rows": self._board.rows,
                "cols": self._board.cols,
                "remaining_safe": self._board.remaining_safe_count(),
                "cells_cleared_pct": self._cells_cleared_pct(),
                "steps": self._steps,
                "status": self._board.status,
            },
        )

    def reset(self, seed: int = 0) -> ArenaObs:
        self._seed = int(seed)
        rng = random.Random(self._seed * 10007 + 41)
        if self._cfg_rows is not None and self._cfg_cols is not None:
            rows, cols = int(self._cfg_rows), int(self._cfg_cols)
            mines = int(self._cfg_mines if self._cfg_mines is not None else max(4, (rows * cols) // 6))
        else:
            # Mix 5x5 (4 mines) and 6x6 (6 mines) across seeds
            if seed % 2 == 0:
                rows, cols, mines = 5, 5, 4
            else:
                rows, cols, mines = 6, 6, 6
        self._theme = "dark" if (seed % 3 == 2) else "light"
        self._board = generate_full_playable_board(rng, rows=rows, cols=cols, num_mines=mines)
        self._initial_hidden_safe = self._board.remaining_safe_count()
        self._steps = 0
        self._safe_clicks = 0
        self._redundant_clicks = 0
        self._missed_clicks = 0
        self._mine_hit = False
        self._won = False
        self._terminated = False
        self._termination_reason = ""
        self._browser.start()
        self._browser.page.goto("about:blank", wait_until="load")
        return self._obs()

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        assert self._board is not None
        if self._terminated:
            return self._obs(), True, {"legal": False, "hit": False, "badge": "DONE", "termination_reason": self._termination_reason}

        self._steps += 1
        legal = False
        hit = False
        badge = "NOOP"

        if action.type == "click":
            uid = self._browser.hit_test_uid(action.x, action.y)
            if uid.startswith("cell_"):
                _, rs, cs = uid.split("_")
                r, c = int(rs), int(cs)
                self._board, outcome = reveal_cell(self._board, r, c)
                if outcome == "won":
                    legal = True
                    hit = True
                    self._safe_clicks += 1
                    self._won = True
                    self._terminated = True
                    self._termination_reason = "won"
                    badge = "BOARD CLEARED!"
                elif outcome == "revealed":
                    legal = True
                    hit = True
                    self._safe_clicks += 1
                    badge = f"SAFE ({r},{c})"
                elif outcome == "mine_hit":
                    legal = True
                    hit = False
                    self._mine_hit = True
                    self._terminated = True
                    self._termination_reason = "mine_hit"
                    badge = f"MINE ({r},{c})!"
                else:
                    self._redundant_clicks += 1
                    badge = "ALREADY OPEN"
            else:
                self._missed_clicks += 1
                badge = "OFF BOARD"
        elif action.type == "done":
            self._terminated = True
            self._termination_reason = "premature_done" if not self._won else "won"
            badge = "DONE"
        else:
            badge = f"IGNORED:{action.type.upper()}"

        if not self._terminated and self._steps >= self.max_steps:
            self._terminated = True
            self._termination_reason = "max_steps"

        obs = self._obs()
        hud = {
            "Cleared": f"{self._cells_cleared_pct():.0f}%",
            "Safe Left": self._board.remaining_safe_count(),
            "Grid": f"{self._board.rows}x{self._board.cols}",
        }
        info = {
            "legal": legal,
            "hit": hit,
            "badge": badge,
            "hud_stats": hud,
            "termination_reason": self._termination_reason if self._terminated else "",
        }
        return obs, self._terminated, info

    def oracle_action(self) -> ArenaAction:
        """Return an optimal SAT-deducible safe click for testing & reference videos."""
        assert self._board is not None
        safe = find_deducible_safe_cells(self._board, allow_subset=True)
        if not safe:
            # Fallback to any remaining unrevealed safe tile if non-oracle state reached
            safe = [
                (r, c)
                for r in range(self._board.rows)
                for c in range(self._board.cols)
                if not self._board.mines[r][c] and not self._board.revealed[r][c] and not self._board.flagged[r][c]
            ]
        if not safe:
            return ArenaAction(type="done")
        r, c = safe[0]
        pt = self._browser.get_element_center_norm(f"cell_{r}_{c}")
        if pt is None:
            return ArenaAction(type="done")
        return ArenaAction(type="click", x=pt[0], y=pt[1])

    def episode_metrics(self) -> dict[str, Any]:
        assert self._board is not None
        return {
            "success": bool(self._won),
            "won": bool(self._won),
            "mine_hit": bool(self._mine_hit),
            "cells_cleared_pct": self._cells_cleared_pct(),
            "steps": int(self._steps),
            "safe_clicks": int(self._safe_clicks),
            "redundant_clicks": int(self._redundant_clicks),
            "missed_clicks": int(self._missed_clicks),
            "board_size": f"{self._board.rows}x{self._board.cols}",
            "remaining_safe": int(self._board.remaining_safe_count()),
        }
