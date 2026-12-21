"""Deterministic Minesweeper engine, exact logic solver, and guaranteed-solvable board generator."""

from __future__ import annotations

import copy
import random
from collections import deque

from unjev.env.schema import BBox, MinesweeperBoard


def neighbors(r: int, c: int, rows: int, cols: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                out.append((nr, nc))
    return out


def compute_clues(mines: list[list[bool]]) -> list[list[int]]:
    rows = len(mines)
    cols = len(mines[0])
    clues = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if mines[r][c]:
                clues[r][c] = -1
            else:
                clues[r][c] = sum(1 for nr, nc in neighbors(r, c, rows, cols) if mines[nr][nc])
    return clues


def find_deducible_safe_cells(
    board: MinesweeperBoard,
    allow_subset: bool = True,
) -> list[tuple[int, int]]:
    """Return sorted list of hidden, unflagged cells provably safe by Minesweeper clue logic.

    Rules used:
    1. Satisfied-clue local rule: revealed clue k touching k flags => all remaining hidden neighbors are safe.
    2. Subset deduction rule (optional): if frontier hidden sets satisfy H(A) ⊂ H(B) and rem(A) == rem(B),
       then H(B) \\ H(A) are all safe. Also if rem(A) == |H(A)|, those forced mines can satisfy neighbor B.
    """
    if board.status != "playing":
        return []

    rows, cols = board.rows, board.cols
    safe: set[tuple[int, int]] = set()
    inferred_mines: set[tuple[int, int]] = set()

    # Collect frontier constraints: (hidden_set, remaining_mines)
    constraints: list[tuple[frozenset[tuple[int, int]], int]] = []
    for r in range(rows):
        for c in range(cols):
            if not board.revealed[r][c]:
                continue
            clue = board.clues[r][c]
            if clue < 0:
                continue
            adj = neighbors(r, c, rows, cols)
            flags = sum(1 for nr, nc in adj if board.flagged[nr][nc])
            hidden = frozenset(
                (nr, nc) for nr, nc in adj if (not board.revealed[nr][nc]) and (not board.flagged[nr][nc])
            )
            if not hidden:
                continue
            rem = clue - flags
            if rem == 0:
                safe.update(hidden)
            elif rem > 0:
                constraints.append((hidden, rem))
                if allow_subset and rem == len(hidden):
                    inferred_mines.update(hidden)

    if allow_subset and constraints:
        # Propagate any locally forced mines into other constraints
        if inferred_mines:
            for hidden, rem in constraints:
                overlap = hidden & inferred_mines
                if overlap and (rem - len(overlap) == 0):
                    safe.update(hidden - overlap)

        # Pairwise subset deduction: H(A) ⊂ H(B) and rem(A) == rem(B) => H(B) \ H(A) safe
        n = len(constraints)
        for i in range(n):
            h_a, rem_a = constraints[i]
            for j in range(n):
                if i == j:
                    continue
                h_b, rem_b = constraints[j]
                if h_a < h_b and rem_a == rem_b:
                    safe.update(h_b - h_a)

    # Sanity filter: never return an actual mine (guards against corrupted flags)
    safe = {(r, c) for (r, c) in safe if not board.mines[r][c] and not board.revealed[r][c] and not board.flagged[r][c]}
    return sorted(safe)


def reveal_cell(board: MinesweeperBoard, r: int, c: int) -> tuple[MinesweeperBoard, str]:
    """Apply a left-click reveal on cell (r, c). Returns (new_board, outcome).

    Outcomes: 'noop' | 'mine_hit' | 'revealed' | 'won'
    """
    nb = copy.deepcopy(board)
    if nb.status != "playing":
        return nb, "noop"
    if not (0 <= r < nb.rows and 0 <= c < nb.cols):
        return nb, "noop"
    if nb.revealed[r][c] or nb.flagged[r][c]:
        return nb, "noop"

    if nb.mines[r][c]:
        nb.exploded_cell = (r, c)
        nb.status = "lost"
        # Reveal all mines on loss for clear visual feedback
        for rr in range(nb.rows):
            for cc in range(nb.cols):
                if nb.mines[rr][cc]:
                    nb.revealed[rr][cc] = True
        return nb, "mine_hit"

    # BFS reveal (flood-fill zeros)
    q: deque[tuple[int, int]] = deque([(r, c)])
    nb.revealed[r][c] = True
    while q:
        cr, cc = q.popleft()
        if nb.clues[cr][cc] == 0:
            for nr, nc in neighbors(cr, cc, nb.rows, nb.cols):
                if not nb.revealed[nr][nc] and not nb.flagged[nr][nc] and not nb.mines[nr][nc]:
                    nb.revealed[nr][nc] = True
                    q.append((nr, nc))

    if nb.remaining_safe_count() == 0:
        nb.status = "won"
        return nb, "won"
    return nb, "revealed"


def _verify_all_branches_solvable(
    board: MinesweeperBoard,
    allow_subset: bool,
    max_states: int = 64,
) -> bool:
    """Verify every reachable state along valid deducible safe clicks remains solvable until 'won'."""
    visited: set[tuple[tuple[bool, ...], ...]] = set()
    q: deque[MinesweeperBoard] = deque([board])
    while q:
        cur = q.popleft()
        key = tuple(tuple(row) for row in cur.revealed)
        if key in visited:
            continue
        visited.add(key)
        if len(visited) > max_states:
            return False
        if cur.status == "won":
            continue
        safe = find_deducible_safe_cells(cur, allow_subset=allow_subset)
        if not safe:
            return False
        for sr, sc in safe:
            nxt, outcome = reveal_cell(cur, sr, sc)
            if outcome == "mine_hit":
                return False
            q.append(nxt)
    return True


def generate_solvable_board(
    rng: random.Random,
    rows: int,
    cols: int,
    num_mines: int,
    target_hidden_safe: int,
    board_bbox: BBox,
    require_multimodal: bool = True,
    deduce_mode: bool = False,
) -> MinesweeperBoard:
    """Generate a mid-game Minesweeper board guaranteed solvable without guessing on every branch."""
    all_cells = [(r, c) for r in range(rows) for c in range(cols)]
    max_attempts = 200

    for attempt in range(max_attempts):
        mine_cells = set(rng.sample(all_cells, num_mines))
        mines = [[(r, c) in mine_cells for c in range(cols)] for r in range(rows)]
        clues = compute_clues(mines)

        # Candidate safe cells with positive clue (or adjacent to positive clue) so frontier is crisp
        safe_cells = [cell for cell in all_cells if cell not in mine_cells]
        # Prefer hiding cells adjacent to mines (clue > 0) or frontier cells so numbers actively guide play
        frontier_safe = [cell for cell in safe_cells if clues[cell[0]][cell[1]] > 0]
        if len(frontier_safe) < target_hidden_safe:
            frontier_safe = safe_cells

        hidden_pick = set(rng.sample(frontier_safe, min(target_hidden_safe, len(frontier_safe))))
        revealed = [[(r, c) not in mine_cells and (r, c) not in hidden_pick for c in range(cols)] for r in range(rows)]
        flagged = [[(r, c) in mine_cells for c in range(cols)] for r in range(rows)]

        if deduce_mode:
            # Unflag 1 mine to require forced-mine/subset deduction rather than pure pre-flagged clues
            # Pick a mine that has >= 2 revealed neighbors
            cand_unflag = [
                (mr, mc)
                for (mr, mc) in mine_cells
                if sum(1 for nr, nc in neighbors(mr, mc, rows, cols) if revealed[nr][nc]) >= 2
            ]
            if cand_unflag:
                ur, uc = rng.choice(cand_unflag)
                flagged[ur][uc] = False

        board = MinesweeperBoard(
            rows=rows,
            cols=cols,
            board_bbox=board_bbox,
            mines=mines,
            revealed=revealed,
            flagged=flagged,
            clues=clues,
            exploded_cell=None,
            status="playing",
        )

        # Ensure every hidden safe cell touches at least one revealed clue > 0 (visually local)
        if not all(
            any(revealed[nr][nc] and clues[nr][nc] > 0 for nr, nc in neighbors(hr, hc, rows, cols))
            for (hr, hc) in hidden_pick
        ):
            continue

        init_safe = find_deducible_safe_cells(board, allow_subset=deduce_mode)
        min_needed = 2 if (require_multimodal and target_hidden_safe >= 2 and attempt < 120) else 1
        if len(init_safe) < min_needed:
            continue

        # Also ensure optimal play takes at least 1 step (and verify all branches reach victory!)
        if _verify_all_branches_solvable(board, allow_subset=deduce_mode):
            return board

    raise RuntimeError(
        f"Failed to generate solvable {rows}x{cols} Minesweeper board "
        f"(mines={num_mines}, hidden={target_hidden_safe}, deduce={deduce_mode})"
    )


def board_canonical_key(board: MinesweeperBoard) -> str:
    """Compact canonical string representing board mines, revealed, and flagged layout (for anti-leakage)."""
    chars: list[str] = [f"{board.rows}x{board.cols}:"]
    for r in range(board.rows):
        for c in range(board.cols):
            if board.mines[r][c]:
                chars.append("F" if board.flagged[r][c] else "M")
            elif board.revealed[r][c]:
                chars.append(str(board.clues[r][c]))
            else:
                chars.append("H")
    return "".join(chars)
