"""Visual 2-Click Chess Environment & Calibrated Bradley-Terry Elo Harness (`960x576`).

Designed for strict zero-shot evaluation of computer-use agents:
  - Pure high-level prompt: "Play the best legal chess move for White." (NO move hints!)
  - Crisp 2x-supersampled Staunton vector pieces rendered on an 8x8 board with rank/file labels,
    selected-square highlight, last-move highlight, and clean side status panel (no legal-move dots).
  - Standard 2-click GUI interaction (click own White piece -> click destination square; switching
    selection to another movable White piece is allowed; pawn promotion defaults to Queen).
  - Per-move wall-clock budget + max consecutive illegal attempts -> graceful forfeit (0-1).
  - Calibrated built-in opponent tiers (`random ~400`, `greedy_capture ~750`,
    `alphabeta_d2 ~1050`, `alphabeta_d3 ~1300`) plus optional Stockfish UCI tiers if installed.
  - Exact MLE Bradley-Terry Elo with profile likelihood-ratio 95% CI and clean
    "unrated (<400 Elo)" reporting when zero-shot agents fail to score or make legal moves.
"""

from __future__ import annotations

import importlib
import math
import random
import shutil
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs

CHESS_PROMPT: str = "Play the best legal chess move for White."

# Board layout inside 960x576 canvas (square_px = 62 -> 8*62 = 496)
BOARD_X0: int = 56
BOARD_Y0: int = 40
SQUARE_PX: int = 62
BOARD_PX: int = SQUARE_PX * 8  # 496 -> x in [56, 552], y in [40, 536]

# Classic wooden palette (high visual contrast for VLM grounding)
COL_BG = (24, 28, 36)
COL_BOARD_FRAME = (52, 42, 34)
COL_LIGHT_SQ = (240, 217, 181)
COL_DARK_SQ = (181, 136, 99)
COL_LAST_LIGHT = (205, 210, 106)
COL_LAST_DARK = (170, 162, 58)
COL_SEL_SQ = (246, 232, 92)
COL_SEL_RING = (255, 210, 0)
COL_CHECK_RING = (225, 58, 58)
COL_PANEL_BG = (32, 37, 48)
COL_PANEL_BORDER = (62, 70, 86)
COL_TEXT = (238, 242, 248)
COL_TEXT_MUTED = (160, 170, 186)
COL_ACCENT = (96, 178, 255)
COL_DANGER = (239, 95, 95)
COL_GOOD = (86, 211, 132)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def square_to_grid_rc(sq: int) -> tuple[int, int]:
    """Return `(row, col)` on White-bottom board where row 0 = rank 8, col 0 = file a."""
    return (7 - chess.square_rank(sq), chess.square_file(sq))


def square_center_norm(sq: int) -> tuple[float, float]:
    """Return normalized `(x, y)` in `[0, 1]^2` for the center of `sq` on the `960x576` canvas."""
    row, col = square_to_grid_rc(sq)
    px = BOARD_X0 + (col + 0.5) * SQUARE_PX
    py = BOARD_Y0 + (row + 0.5) * SQUARE_PX
    return (px / float(ARENA_WIDTH), py / float(ARENA_HEIGHT))


def pixel_to_square(px: float, py: float) -> int | None:
    """Map canvas pixel `(px, py)` to a `chess.Square` (`0..63`), or `None` if outside the board."""
    dx = px - BOARD_X0
    dy = py - BOARD_Y0
    if dx < 0.0 or dy < 0.0 or dx >= BOARD_PX or dy >= BOARD_PX:
        return None
    col = int(dx // SQUARE_PX)
    row = int(dy // SQUARE_PX)
    if not (0 <= col < 8 and 0 <= row < 8):
        return None
    return chess.square(col, 7 - row)


def _poly(
    pts: Sequence[tuple[float, float]], x0: float, y0: float, s: float
) -> list[tuple[float, float]]:
    return [(x0 + ux * s, y0 + uy * s) for ux, uy in pts]


def _draw_staunton_piece(
    draw: ImageDraw.ImageDraw,
    piece: chess.Piece,
    x0: float,
    y0: float,
    s: float,
) -> None:
    """Draw a high-contrast Staunton vector silhouette inside `[x0, x0+s] x [y0, y0+s]`."""
    is_white = piece.color == chess.WHITE
    fill = (252, 252, 250) if is_white else (28, 31, 38)
    outline = (22, 24, 30) if is_white else (232, 236, 244)
    detail = (45, 50, 60) if is_white else (196, 204, 218)
    lw = max(2, int(round(s * 0.038)))

    def _p(pts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return _poly(pts, x0, y0, s)

    def _rect(ux0: float, uy0: float, ux1: float, uy1: float) -> list[float]:
        return [x0 + ux0 * s, y0 + uy0 * s, x0 + ux1 * s, y0 + uy1 * s]

    pt = piece.piece_type
    if pt == chess.PAWN:
        # Base + flared body + collar + round head
        draw.polygon(
            _p([(0.24, 0.87), (0.76, 0.87), (0.73, 0.78), (0.62, 0.72), (0.58, 0.50), (0.42, 0.50), (0.38, 0.72), (0.27, 0.78)]),
            fill=fill,
            outline=outline,
            width=lw,
        )
        draw.rounded_rectangle(_rect(0.34, 0.44, 0.66, 0.52), radius=int(s * 0.04), fill=fill, outline=outline, width=lw)
        draw.ellipse(_rect(0.35, 0.20, 0.65, 0.48), fill=fill, outline=outline, width=lw)
        draw.line(_p([(0.29, 0.80), (0.71, 0.80)]), fill=detail, width=max(1, lw - 1))

    elif pt == chess.ROOK:
        # Crenelated battlement tower
        draw.polygon(
            _p([
                (0.22, 0.87), (0.78, 0.87), (0.74, 0.77), (0.67, 0.73),
                (0.66, 0.38), (0.74, 0.32), (0.74, 0.17), (0.62, 0.17),
                (0.62, 0.25), (0.55, 0.25), (0.55, 0.17), (0.45, 0.17),
                (0.45, 0.25), (0.38, 0.25), (0.38, 0.17), (0.26, 0.17),
                (0.26, 0.32), (0.34, 0.38), (0.33, 0.73), (0.26, 0.77),
            ]),
            fill=fill,
            outline=outline,
            width=lw,
        )
        draw.line(_p([(0.34, 0.38), (0.66, 0.38)]), fill=detail, width=max(1, lw - 1))
        draw.line(_p([(0.29, 0.77), (0.71, 0.77)]), fill=detail, width=max(1, lw - 1))

    elif pt == chess.KNIGHT:
        # Classic horse-head silhouette facing left + solid base
        draw.polygon(
            _p([
                (0.22, 0.87), (0.78, 0.87), (0.75, 0.76), (0.73, 0.56),
                (0.71, 0.36), (0.62, 0.22), (0.52, 0.15), (0.46, 0.21),
                (0.39, 0.17), (0.38, 0.26), (0.24, 0.42), (0.21, 0.51),
                (0.30, 0.55), (0.42, 0.47), (0.44, 0.53), (0.32, 0.68),
                (0.25, 0.76),
            ]),
            fill=fill,
            outline=outline,
            width=lw,
        )
        # Eye dot + mane accent
        draw.ellipse(_rect(0.36, 0.32, 0.43, 0.39), fill=detail)
        draw.line(_p([(0.27, 0.78), (0.73, 0.78)]), fill=detail, width=max(1, lw - 1))

    elif pt == chess.BISHOP:
        # Base + tapered mitre + top finial + diagonal mitre slit
        draw.polygon(
            _p([
                (0.22, 0.87), (0.78, 0.87), (0.73, 0.77), (0.63, 0.71),
                (0.66, 0.48), (0.62, 0.31), (0.50, 0.20), (0.38, 0.31),
                (0.34, 0.48), (0.37, 0.71), (0.27, 0.77),
            ]),
            fill=fill,
            outline=outline,
            width=lw,
        )
        draw.ellipse(_rect(0.44, 0.11, 0.56, 0.23), fill=fill, outline=outline, width=lw)
        draw.line(_p([(0.44, 0.45), (0.57, 0.32)]), fill=detail, width=max(2, lw))
        draw.line(_p([(0.37, 0.71), (0.63, 0.71)]), fill=detail, width=max(1, lw - 1))
        draw.line(_p([(0.27, 0.79), (0.73, 0.79)]), fill=detail, width=max(1, lw - 1))

    elif pt == chess.QUEEN:
        # 5-point coronet + pearls + base
        draw.polygon(
            _p([
                (0.22, 0.87), (0.78, 0.87), (0.74, 0.75), (0.82, 0.33),
                (0.66, 0.53), (0.64, 0.26), (0.55, 0.49), (0.50, 0.22),
                (0.45, 0.49), (0.36, 0.26), (0.34, 0.53), (0.18, 0.33),
                (0.26, 0.75),
            ]),
            fill=fill,
            outline=outline,
            width=lw,
        )
        for cx, cy in [(0.18, 0.29), (0.36, 0.22), (0.50, 0.18), (0.64, 0.22), (0.82, 0.29)]:
            draw.ellipse(_rect(cx - 0.045, cy - 0.045, cx + 0.045, cy + 0.045), fill=fill, outline=outline, width=max(1, lw - 1))
        draw.line(_p([(0.27, 0.75), (0.73, 0.75)]), fill=detail, width=max(1, lw - 1))
        draw.line(_p([(0.25, 0.81), (0.75, 0.81)]), fill=detail, width=max(1, lw - 1))

    elif pt == chess.KING:
        # Cross on top + arched crown lobes + base
        draw.line(_p([(0.50, 0.10), (0.50, 0.27)]), fill=outline, width=max(3, int(s * 0.075)))
        draw.line(_p([(0.42, 0.17), (0.58, 0.17)]), fill=outline, width=max(3, int(s * 0.065)))
        draw.line(_p([(0.50, 0.11), (0.50, 0.26)]), fill=fill, width=max(2, int(s * 0.038)))
        draw.line(_p([(0.43, 0.17), (0.57, 0.17)]), fill=fill, width=max(2, int(s * 0.032)))
        draw.polygon(
            _p([
                (0.23, 0.87), (0.77, 0.87), (0.73, 0.75), (0.81, 0.44),
                (0.75, 0.30), (0.60, 0.27), (0.50, 0.34), (0.40, 0.27),
                (0.25, 0.30), (0.19, 0.44), (0.27, 0.75),
            ]),
            fill=fill,
            outline=outline,
            width=lw,
        )
        draw.line(_p([(0.50, 0.34), (0.50, 0.71)]), fill=detail, width=max(1, lw - 1))
        draw.line(_p([(0.27, 0.74), (0.73, 0.74)]), fill=detail, width=max(1, lw - 1))
        draw.line(_p([(0.25, 0.81), (0.75, 0.81)]), fill=detail, width=max(1, lw - 1))


def render_chess_board(
    board: chess.Board,
    *,
    selected_sq: int | None = None,
    last_move: chess.Move | None = None,
    opponent_label: str = "Random (~400 Elo)",
    san_history: Sequence[str] = (),
    status_text: str = "White to move",
    status_is_error: bool = False,
) -> np.ndarray:
    """Render a crisp `960x576` RGB chessboard with 2x supersampled Staunton pieces (zero hints)."""
    scale = 2
    W, H = ARENA_WIDTH * scale, ARENA_HEIGHT * scale
    img = Image.new("RGB", (W, H), COL_BG)
    draw = ImageDraw.Draw(img)

    bx0 = BOARD_X0 * scale
    by0 = BOARD_Y0 * scale
    sq_px = SQUARE_PX * scale
    bpx = BOARD_PX * scale

    # Outer board frame
    pad = 8 * scale
    draw.rounded_rectangle(
        [bx0 - pad, by0 - pad, bx0 + bpx + pad, by0 + bpx + pad],
        radius=6 * scale,
        fill=COL_BOARD_FRAME,
        outline=(92, 74, 58),
        width=2 * scale,
    )

    last_sqs = {last_move.from_square, last_move.to_square} if last_move is not None else set()
    check_sq = board.king(board.turn) if board.is_check() else None

    # Draw 8x8 squares + highlights + pieces
    for row in range(8):
        for col in range(8):
            sq = chess.square(col, 7 - row)
            sx0 = bx0 + col * sq_px
            sy0 = by0 + row * sq_px
            is_light = (row + col) % 2 == 0
            if sq == selected_sq:
                sq_col = COL_SEL_SQ
            elif sq in last_sqs:
                sq_col = COL_LAST_LIGHT if is_light else COL_LAST_DARK
            else:
                sq_col = COL_LIGHT_SQ if is_light else COL_DARK_SQ
            draw.rectangle([sx0, sy0, sx0 + sq_px, sy0 + sq_px], fill=sq_col)

            if sq == selected_sq:
                m = 3 * scale
                draw.rectangle(
                    [sx0 + m, sy0 + m, sx0 + sq_px - m, sy0 + sq_px - m],
                    outline=COL_SEL_RING,
                    width=4 * scale,
                )
            if sq == check_sq:
                m = 4 * scale
                draw.ellipse(
                    [sx0 + m, sy0 + m, sx0 + sq_px - m, sy0 + sq_px - m],
                    outline=COL_CHECK_RING,
                    width=5 * scale,
                )

            piece = board.piece_at(sq)
            if piece is not None:
                _draw_staunton_piece(draw, piece, sx0, sy0, sq_px)

    # Crisp rank (1-8) and file (a-h) labels
    font_coord = _load_font(16 * scale, bold=True)
    for row in range(8):
        label = str(8 - row)
        cy = by0 + row * sq_px + sq_px // 2
        draw.text((bx0 - 24 * scale, cy), label, fill=COL_TEXT_MUTED, font=font_coord, anchor="mm")
    for col in range(8):
        label = "abcdefgh"[col]
        cx = bx0 + col * sq_px + sq_px // 2
        draw.text((cx, by0 + bpx + 20 * scale), label, fill=COL_TEXT_MUTED, font=font_coord, anchor="mm")

    # Right-hand status & move-log sidebar (pure state info, zero hints!)
    px0 = 584 * scale
    py0 = 32 * scale
    px1 = 936 * scale
    py1 = 544 * scale
    draw.rounded_rectangle(
        [px0, py0, px1, py1],
        radius=12 * scale,
        fill=COL_PANEL_BG,
        outline=COL_PANEL_BORDER,
        width=2 * scale,
    )

    f_title = _load_font(22 * scale, bold=True)
    f_sub = _load_font(15 * scale, bold=True)
    f_body = _load_font(14 * scale, bold=False)
    f_mono = _load_font(14 * scale, bold=True)

    lx = px0 + 20 * scale
    draw.text((lx, py0 + 22 * scale), "CHESS ARENA", fill=COL_TEXT, font=f_title)
    draw.text((lx, py0 + 54 * scale), f"Opponent: {opponent_label}", fill=COL_ACCENT, font=f_sub)

    # Status pill
    pill_col = COL_DANGER if status_is_error else (COL_GOOD if "White" in status_text else COL_ACCENT)
    draw.rounded_rectangle(
        [lx, py0 + 88 * scale, px1 - 20 * scale, py0 + 126 * scale],
        radius=8 * scale,
        fill=(44, 50, 64),
        outline=pill_col,
        width=2 * scale,
    )
    draw.text((lx + 12 * scale, py0 + 107 * scale), status_text[:34], fill=COL_TEXT, font=f_sub, anchor="lm")

    # Turn / Selection / Material info
    turn_str = "White" if board.turn == chess.WHITE else "Black"
    sel_str = chess.square_name(selected_sq).upper() if selected_sq is not None else "None"
    draw.text(
        (lx, py0 + 146 * scale),
        f"Move {board.fullmove_number}  |  Turn: {turn_str}  |  Selected: {sel_str}",
        fill=COL_TEXT_MUTED,
        font=f_body,
    )

    # Material balance (White - Black)
    mat_vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    w_mat = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in mat_vals.items())
    b_mat = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in mat_vals.items())
    diff = w_mat - b_mat
    diff_str = f"+{diff}" if diff > 0 else str(diff)
    draw.text(
        (lx, py0 + 172 * scale),
        f"Material  White: {w_mat}   Black: {b_mat}   ({diff_str})",
        fill=COL_TEXT_MUTED,
        font=f_body,
    )

    # Divider
    draw.line([(lx, py0 + 204 * scale), (px1 - 20 * scale, py0 + 204 * scale)], fill=COL_PANEL_BORDER, width=scale)
    draw.text((lx, py0 + 216 * scale), "MOVE LOG", fill=COL_TEXT_MUTED, font=f_sub)

    # Show up to last 10 full moves cleanly in 2 columns
    pairs: list[str] = []
    for idx in range(0, len(san_history), 2):
        mnum = idx // 2 + 1
        w_san = san_history[idx]
        b_san = san_history[idx + 1] if idx + 1 < len(san_history) else ""
        pairs.append(f"{mnum:2d}. {w_san:<7s} {b_san}")
    visible = pairs[-10:]
    y_cursor = py0 + 246 * scale
    for line in visible:
        draw.text((lx, y_cursor), line, fill=COL_TEXT, font=f_mono)
        y_cursor += 23 * scale

    draw.text(
        (lx, py1 - 30 * scale),
        "2-click move: select piece -> destination",
        fill=COL_TEXT_MUTED,
        font=f_body,
    )

    out = img.resize((ARENA_WIDTH, ARENA_HEIGHT), Image.Resampling.LANCZOS)
    return np.ascontiguousarray(np.asarray(out, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Calibrated Chess Opponents (Built-in Python Tiers + Optional Stockfish UCI)
# ---------------------------------------------------------------------------

_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Standard simplified PeSTO / Michniewski piece-square tables (White perspective, rank 8 -> rank 1)
_PST_PAWN = (
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
)
_PST_KNIGHT = (
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
)
_PST_BISHOP = (
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
)
_PST_ROOK = (
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
)
_PST_QUEEN = (
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
)
_PST_KING = (
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
)

_PST_MAP: dict[int, tuple[int, ...]] = {
    chess.PAWN: _PST_PAWN,
    chess.KNIGHT: _PST_KNIGHT,
    chess.BISHOP: _PST_BISHOP,
    chess.ROOK: _PST_ROOK,
    chess.QUEEN: _PST_QUEEN,
    chess.KING: _PST_KING,
}


def evaluate_board_cp(board: chess.Board) -> int:
    """Static centipawn evaluation from the side-to-move perspective."""
    if board.is_checkmate():
        return -100000
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves():
        return 0
    score_white = 0
    for pt, val in _PIECE_VALUES.items():
        pst = _PST_MAP[pt]
        for sq in board.pieces(pt, chess.WHITE):
            idx = (7 - chess.square_rank(sq)) * 8 + chess.square_file(sq)
            score_white += val + pst[idx]
        for sq in board.pieces(pt, chess.BLACK):
            idx = chess.square_rank(sq) * 8 + chess.square_file(sq)
            score_white -= val + pst[idx]
    return score_white if board.turn == chess.WHITE else -score_white


def _move_order_score(board: chess.Board, move: chess.Move) -> int:
    score = 0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        v_val = _PIECE_VALUES.get(victim.piece_type, 100) if victim else 100
        a_val = _PIECE_VALUES.get(attacker.piece_type, 100) if attacker else 100
        score += 10000 + v_val * 10 - a_val
    if move.promotion:
        score += 9000 + _PIECE_VALUES.get(move.promotion, 0)
    return score


def _quiesce(board: chess.Board, alpha: int, beta: int, qdepth: int) -> int:
    stand_pat = evaluate_board_cp(board)
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat
    if qdepth <= 0:
        return alpha
    captures = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
    captures.sort(key=lambda m: _move_order_score(board, m), reverse=True)
    for move in captures:
        board.push(move)
        score = -_quiesce(board, -beta, -alpha, qdepth - 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def _negamax(board: chess.Board, depth: int, alpha: int, beta: int, quiesce_depth: int) -> int:
    if board.is_checkmate():
        return -90000 - depth * 100
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves():
        return 0
    if depth <= 0:
        return _quiesce(board, alpha, beta, quiesce_depth) if quiesce_depth > 0 else evaluate_board_cp(board)

    moves = sorted(board.legal_moves, key=lambda m: _move_order_score(board, m), reverse=True)
    best = -1000000
    for move in moves:
        board.push(move)
        val = -_negamax(board, depth - 1, -beta, -alpha, quiesce_depth)
        board.pop()
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


@dataclass(frozen=True)
class ChessOpponentTier:
    """Calibrated chess opponent tier specification."""

    tier_id: str
    display_name: str
    elo: float
    kind: str  # "random", "greedy_capture", "alphabeta", "stockfish"
    depth: int = 0
    quiesce_depth: int = 0
    noise_cp: int = 0
    stockfish_elo: int | None = None


BUILTIN_CHESS_TIERS: tuple[ChessOpponentTier, ...] = (
    ChessOpponentTier(
        tier_id="random",
        display_name="Random (~400 Elo)",
        elo=400.0,
        kind="random",
    ),
    ChessOpponentTier(
        tier_id="greedy_capture",
        display_name="GreedyCapture (~750 Elo)",
        elo=750.0,
        kind="greedy_capture",
    ),
    ChessOpponentTier(
        tier_id="alphabeta_d2",
        display_name="AlphaBeta-D2 (~1050 Elo)",
        elo=1050.0,
        kind="alphabeta",
        depth=2,
        quiesce_depth=0,
        noise_cp=12,
    ),
    ChessOpponentTier(
        tier_id="alphabeta_d3",
        display_name="AlphaBeta-D3 (~1300 Elo)",
        elo=1300.0,
        kind="alphabeta",
        depth=3,
        quiesce_depth=2,
        noise_cp=4,
    ),
)


def available_chess_tiers(*, include_stockfish: bool = True) -> list[ChessOpponentTier]:
    tiers = list(BUILTIN_CHESS_TIERS)
    if include_stockfish and shutil.which("stockfish"):
        for sf_elo in (1350, 1600, 1900):
            tiers.append(
                ChessOpponentTier(
                    tier_id=f"stockfish_{sf_elo}",
                    display_name=f"Stockfish-{sf_elo}",
                    elo=float(sf_elo),
                    kind="stockfish",
                    stockfish_elo=sf_elo,
                )
            )
    return tiers


class ChessOpponent:
    """Deterministic opponent wrapper for any `ChessOpponentTier`."""

    def __init__(self, tier: ChessOpponentTier, seed: int = 0) -> None:
        self.tier = tier
        self.rng = random.Random(int(seed))
        self._sf_engine: Any = None
        if tier.kind == "stockfish":
            sf_bin = shutil.which("stockfish")
            if sf_bin:
                chess_engine = importlib.import_module("chess.engine")
                self._sf_engine = chess_engine.SimpleEngine.popen_uci(sf_bin)
                if tier.stockfish_elo is not None:
                    self._sf_engine.configure(
                        {"UCI_LimitStrength": True, "UCI_Elo": int(tier.stockfish_elo)}
                    )

    def choose_move(self, board: chess.Board) -> chess.Move:
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("No legal moves available")
        if len(legal) == 1:
            return legal[0]

        if self.tier.kind == "random":
            return self.rng.choice(legal)

        if self.tier.kind == "greedy_capture":
            # Mate-in-1 first, then best MVV-LVA capture/promotion, else center-biased move
            best_score = -10**9
            best_moves: list[chess.Move] = []
            for m in legal:
                board.push(m)
                is_mate = board.is_checkmate()
                gives_check = board.is_check()
                board.pop()
                if is_mate:
                    return m
                sc = _move_order_score(board, m)
                if gives_check:
                    sc += 180
                # Mild preference for central destination squares
                f = chess.square_file(m.to_square)
                r = chess.square_rank(m.to_square)
                sc += int(20 - 4 * (abs(f - 3.5) + abs(r - 3.5)))
                sc += self.rng.randint(-15, 15)
                if sc > best_score:
                    best_score = sc
                    best_moves = [m]
                elif sc == best_score:
                    best_moves.append(m)
            return self.rng.choice(best_moves)

        if self.tier.kind == "alphabeta":
            # Shuffle before stable sort so equal-score moves vary naturally without corrupting alpha-beta!
            shuffled = list(legal)
            self.rng.shuffle(shuffled)
            moves = sorted(shuffled, key=lambda m: _move_order_score(board, m), reverse=True)
            best_val = -10**9
            best_raw = -10**9
            best_move = moves[0]
            margin = max(0, int(self.tier.noise_cp))
            beta = 10**9
            for m in moves:
                # Keep root search window wide enough (`best_raw - 2*margin - 1`) that only true
                # fail-low blunders prune, and NEVER add noise to a fail-low cutoff!
                search_alpha = max(-10**9, best_raw - 2 * margin - 1) if best_raw > -10**8 else -10**9
                board.push(m)
                raw_val = -_negamax(
                    board, self.tier.depth - 1, -beta, -search_alpha, self.tier.quiesce_depth
                )
                board.pop()
                if raw_val <= search_alpha:
                    continue
                if raw_val > best_raw:
                    best_raw = raw_val
                noisy_val = raw_val + (self.rng.randint(-margin, margin) if margin > 0 else 0)
                if noisy_val > best_val:
                    best_val = noisy_val
                    best_move = m
            return best_move

        if self.tier.kind == "stockfish" and self._sf_engine is not None:
            chess_engine = importlib.import_module("chess.engine")
            res = self._sf_engine.play(board, chess_engine.Limit(time=0.05))
            if res.move is not None and res.move in legal:
                return res.move

        return self.rng.choice(legal)

    def close(self) -> None:
        if self._sf_engine is not None:
            try:
                self._sf_engine.quit()
            except Exception:
                pass
            self._sf_engine = None


# ---------------------------------------------------------------------------
# MLE Bradley-Terry Elo Estimator with Profile Likelihood-Ratio 95% CI
# ---------------------------------------------------------------------------

def _bt_win_prob(agent_elo: float, opp_elo: float) -> float:
    x = (opp_elo - agent_elo) * (math.log(10.0) / 400.0)
    if x >= 60.0:
        return 1e-26
    if x <= -60.0:
        return 1.0 - 1e-26
    return 1.0 / (1.0 + math.exp(x))


def _bt_log_lik(agent_elo: float, records: Sequence[tuple[float, float, int]]) -> float:
    ll = 0.0
    for opp_elo, score, n in records:
        p = _bt_win_prob(agent_elo, opp_elo)
        p = min(max(p, 1e-15), 1.0 - 1e-15)
        ll += score * math.log(p) + (float(n) - score) * math.log(1.0 - p)
    return ll


def estimate_bradley_terry_elo(
    tier_results: Sequence[dict[str, Any]],
    *,
    legal_move_rate: float | None = None,
) -> dict[str, Any]:
    """Compute MLE Bradley-Terry Elo + profile likelihood-ratio 95% CI across opponent tiers.

    Each item in `tier_results` has `{"elo": float, "wins": int, "draws": int, "losses": int}`.
    Cleanly returns `status="unrated"` and `label="unrated (<400 Elo)"` when score is zero or
    the agent cannot legally play moves.
    """
    records: list[tuple[float, float, int]] = []
    tot_w = tot_d = tot_l = 0
    for item in tier_results:
        w = int(item.get("wins", 0))
        d = int(item.get("draws", 0))
        l = int(item.get("losses", 0))
        n = w + d + l
        if n <= 0:
            continue
        opp_elo = float(item["elo"])
        records.append((opp_elo, float(w) + 0.5 * float(d), n))
        tot_w += w
        tot_d += d
        tot_l += l

    total_games = tot_w + tot_d + tot_l
    total_score = float(tot_w) + 0.5 * float(tot_d)

    if total_games == 0:
        return {
            "status": "unrated",
            "label": "unrated (no games)",
            "elo": None,
            "ci_low_95": None,
            "ci_high_95": None,
            "total_games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "score_pct": 0.0,
        }

    min_opp = min(r[0] for r in records)
    max_opp = max(r[0] for r in records)
    score_pct = total_score / float(total_games)

    # Chi-square(df=1, 0.95) / 2 = 1.92072941 for profile likelihood-ratio 95% CI
    lr_drop = 0.5 * 3.84145882

    # Boundary case 1: zero points scored (all losses / forfeits) -> MLE = -inf
    if total_score <= 0.0:
        # Exact one-sided 95% upper bound: log L(R) >= log(0.05) = -2.99573
        target_ll = math.log(0.05)
        lo, hi = min_opp - 1200.0, max_opp + 400.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _bt_log_lik(mid, records) >= target_ll:
                lo = mid
            else:
                hi = mid
        upper_95 = round(0.5 * (lo + hi), 1)
        floor_tag = int(round(min_opp))
        return {
            "status": "unrated",
            "label": f"unrated (<{floor_tag} Elo)",
            "elo": None,
            "ci_low_95": None,
            "ci_high_95": upper_95,
            "total_games": total_games,
            "wins": tot_w,
            "draws": tot_d,
            "losses": tot_l,
            "score_pct": 0.0,
            "legal_move_rate": legal_move_rate,
        }

    # Boundary case 2: perfect score (100% wins) -> MLE = +inf
    if total_score >= float(total_games):
        target_ll = math.log(0.05)
        lo, hi = min_opp - 400.0, max_opp + 1200.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _bt_log_lik(mid, records) >= target_ll:
                hi = mid
            else:
                lo = mid
        lower_95 = round(0.5 * (lo + hi), 1)
        ceil_tag = int(round(max_opp))
        return {
            "status": "above_ceiling",
            "label": f">{ceil_tag} Elo (95% LB {lower_95:.0f})",
            "elo": None,
            "ci_low_95": lower_95,
            "ci_high_95": None,
            "total_games": total_games,
            "wins": tot_w,
            "draws": tot_d,
            "losses": tot_l,
            "score_pct": 1.0,
            "legal_move_rate": legal_move_rate,
        }

    # Interior strictly concave case: unique MLE via bisection on d/dR log L(R) = 0
    def _d_ll(r: float) -> float:
        return sum(s - float(n) * _bt_win_prob(r, opp) for opp, s, n in records)

    lo, hi = min_opp - 1200.0, max_opp + 1200.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _d_ll(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    elo_mle = 0.5 * (lo + hi)
    max_ll = _bt_log_lik(elo_mle, records)
    thresh_ll = max_ll - lr_drop

    # Lower 95% profile LR bound
    l_lo, l_hi = elo_mle - 1600.0, elo_mle
    for _ in range(80):
        mid = 0.5 * (l_lo + l_hi)
        if _bt_log_lik(mid, records) >= thresh_ll:
            l_hi = mid
        else:
            l_lo = mid
    ci_low = 0.5 * (l_lo + l_hi)

    # Upper 95% profile LR bound
    u_lo, u_hi = elo_mle, elo_mle + 1600.0
    for _ in range(80):
        mid = 0.5 * (u_lo + u_hi)
        if _bt_log_lik(mid, records) >= thresh_ll:
            u_lo = mid
        else:
            u_hi = mid
    ci_high = 0.5 * (u_lo + u_hi)

    if legal_move_rate is not None and legal_move_rate < 0.05 and elo_mle < min_opp:
        status = "unrated"
        label = f"unrated (<{int(round(min_opp))} Elo)"
    else:
        status = "rated"
        label = f"{elo_mle:.0f} Elo (95% CI [{ci_low:.0f}, {ci_high:.0f}])"

    return {
        "status": status,
        "label": label,
        "elo": round(elo_mle, 1),
        "ci_low_95": round(ci_low, 1),
        "ci_high_95": round(ci_high, 1),
        "total_games": total_games,
        "wins": tot_w,
        "draws": tot_d,
        "losses": tot_l,
        "score_pct": round(score_pct, 4),
        "legal_move_rate": round(float(legal_move_rate), 4) if legal_move_rate is not None else None,
    }


# ---------------------------------------------------------------------------
# Visual 2-Click Chess `ArenaEnv`
# ---------------------------------------------------------------------------

class VisualChessEnv:
    """Visual 2-click Chess environment (`960x576`) implementing `ArenaEnv`."""

    suite_name: str = "chess"

    def __init__(
        self,
        *,
        tier: ChessOpponentTier = BUILTIN_CHESS_TIERS[0],
        max_steps: int = 160,
        max_plies: int = 100,
        max_consec_illegal: int = 6,
        max_clicks_per_move: int = 10,
        move_time_budget_sec: float = 30.0,
    ) -> None:
        self.tier = tier
        self.max_steps = int(max_steps)
        self.max_plies = int(max_plies)
        self.max_consec_illegal = max(1, int(max_consec_illegal))
        self.max_clicks_per_move = max(2, int(max_clicks_per_move))
        self.move_time_budget_sec = float(move_time_budget_sec)

        self.board = chess.Board()
        self.opponent: ChessOpponent | None = None
        self.selected_sq: int | None = None
        self.last_move: chess.Move | None = None
        self.san_history: list[str] = []
        self.status_text: str = "White to move"
        self.status_is_error: bool = False

        # Per-game diagnostic counters
        self.step_count: int = 0
        self.total_clicks: int = 0
        self.board_clicks: int = 0
        self.select_attempts: int = 0
        self.own_piece_selects: int = 0
        self.move_attempts: int = 0
        self.legal_moves_played: int = 0
        self.illegal_actions: int = 0
        self.consec_illegal: int = 0
        self.clicks_this_move: int = 0
        self.move_start_t: float = 0.0
        self.game_result: str = "*"  # "1-0", "1/2-1/2", "0-1"
        self.forfeit: bool = False
        self.termination_reason: str = ""

    def reset(self, seed: int = 0) -> ArenaObs:
        if self.opponent is not None:
            self.opponent.close()
        self.board = chess.Board()
        self.opponent = ChessOpponent(self.tier, seed=seed)
        self.selected_sq = None
        self.last_move = None
        self.san_history = []
        self.status_text = "White to move"
        self.status_is_error = False

        self.step_count = 0
        self.total_clicks = 0
        self.board_clicks = 0
        self.select_attempts = 0
        self.own_piece_selects = 0
        self.move_attempts = 0
        self.legal_moves_played = 0
        self.illegal_actions = 0
        self.consec_illegal = 0
        self.clicks_this_move = 0
        self.move_start_t = time.perf_counter()
        self.game_result = "*"
        self.forfeit = False
        self.termination_reason = ""
        return self._make_obs()

    def _movable_white_squares(self) -> set[int]:
        return {m.from_square for m in self.board.legal_moves}

    def _hud_stats(self) -> dict[str, Any]:
        return {
            "tier": self.tier.tier_id,
            "opp_elo": int(round(self.tier.elo)),
            "plies": self.board.ply(),
            "moves": self.legal_moves_played,
            "illegal": f"{self.consec_illegal}/{self.max_consec_illegal}",
            "result": self.game_result,
        }

    def _make_obs(self) -> ArenaObs:
        frame = render_chess_board(
            self.board,
            selected_sq=self.selected_sq,
            last_move=self.last_move,
            opponent_label=self.tier.display_name,
            san_history=self.san_history,
            status_text=self.status_text,
            status_is_error=self.status_is_error,
        )
        return ArenaObs(
            image_rgb=frame,
            instruction=CHESS_PROMPT,
            meta={
                "fen": self.board.fen(),
                "selected_sq": chess.square_name(self.selected_sq) if self.selected_sq is not None else None,
                "ply": self.board.ply(),
                "tier": self.tier.tier_id,
                "opp_elo": self.tier.elo,
                "hud_stats": self._hud_stats(),
            },
        )

    def _finish_from_board_state(self) -> bool:
        if self.board.is_checkmate():
            if self.board.turn == chess.BLACK:
                self.game_result = "1-0"
                self.termination_reason = "white_checkmate"
                self.status_text = "Checkmate! White wins!"
                self.status_is_error = False
            else:
                self.game_result = "0-1"
                self.termination_reason = "black_checkmate"
                self.status_text = "Checkmate — Black wins"
                self.status_is_error = True
            return True
        if (
            self.board.is_stalemate()
            or self.board.is_insufficient_material()
            or self.board.can_claim_fifty_moves()
            or self.board.can_claim_threefold_repetition()
        ):
            self.game_result = "1/2-1/2"
            self.termination_reason = "draw_rules"
            self.status_text = "Draw"
            self.status_is_error = False
            return True
        if self.board.ply() >= self.max_plies:
            self.game_result = "1/2-1/2"
            self.termination_reason = "max_plies_draw"
            self.status_text = "Draw (move limit)"
            self.status_is_error = False
            return True
        return False

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        self.step_count += 1
        self.clicks_this_move += 1
        legal = False
        hit = False
        badge = ""
        done = False

        now = time.perf_counter()
        if (now - self.move_start_t) > self.move_time_budget_sec:
            self.forfeit = True
            self.game_result = "0-1"
            self.termination_reason = "forfeit_timeout"
            self.status_text = "Forfeit (move clock expired)"
            self.status_is_error = True
            return self._make_obs(), True, {
                "legal": False,
                "hit": False,
                "badge": "FORFEIT CLOCK",
                "hud_stats": self._hud_stats(),
                "termination_reason": self.termination_reason,
            }

        if action.type != "click":
            self.illegal_actions += 1
            self.consec_illegal += 1
            if self.selected_sq is not None:
                self.move_attempts += 1
                self.selected_sq = None
            else:
                self.select_attempts += 1
            badge = f"NON-CLICK ({action.type.upper()})"
            self.status_text = f"Illegal: expected click ({self.consec_illegal}/{self.max_consec_illegal})"
            self.status_is_error = True
        else:
            self.total_clicks += 1
            px, py = action.pixel_xy(ARENA_WIDTH, ARENA_HEIGHT)
            sq = pixel_to_square(px, py)
            if sq is None:
                self.illegal_actions += 1
                self.consec_illegal += 1
                if self.selected_sq is not None:
                    self.move_attempts += 1
                    self.selected_sq = None
                else:
                    self.select_attempts += 1
                badge = "OFF-BOARD"
                self.status_text = f"Off-board click ({self.consec_illegal}/{self.max_consec_illegal})"
                self.status_is_error = True
            else:
                self.board_clicks += 1
                movable = self._movable_white_squares()
                sq_name = chess.square_name(sq)

                if self.selected_sq is None:
                    self.select_attempts += 1
                    if sq in movable:
                        self.selected_sq = sq
                        self.own_piece_selects += 1
                        legal = True
                        hit = True
                        badge = f"SEL {sq_name}"
                        self.status_text = f"Selected {sq_name.upper()} — click destination"
                        self.status_is_error = False
                    else:
                        self.illegal_actions += 1
                        self.consec_illegal += 1
                        piece = self.board.piece_at(sq)
                        if piece is not None and piece.color == chess.WHITE:
                            badge = f"IMMOBILE {sq_name}"
                        else:
                            badge = f"BAD SEL {sq_name}"
                        self.status_text = f"No movable White piece at {sq_name} ({self.consec_illegal}/{self.max_consec_illegal})"
                        self.status_is_error = True
                else:
                    # Second click: try legal move from selected_sq -> sq
                    cand_move = chess.Move(self.selected_sq, sq)
                    promo_move = chess.Move(self.selected_sq, sq, promotion=chess.QUEEN)
                    chosen_move: chess.Move | None = None
                    if cand_move in self.board.legal_moves:
                        chosen_move = cand_move
                    elif promo_move in self.board.legal_moves:
                        chosen_move = promo_move

                    if chosen_move is not None:
                        self.move_attempts += 1
                        self.legal_moves_played += 1
                        san = self.board.san(chosen_move)
                        self.board.push(chosen_move)
                        self.san_history.append(san)
                        self.last_move = chosen_move
                        self.selected_sq = None
                        self.consec_illegal = 0
                        self.clicks_this_move = 0
                        self.move_start_t = time.perf_counter()
                        legal = True
                        hit = True
                        badge = f"MOVE {san}"
                        self.status_is_error = False

                        if self._finish_from_board_state():
                            done = True
                        else:
                            # Opponent immediate reply
                            assert self.opponent is not None
                            opp_move = self.opponent.choose_move(self.board)
                            opp_san = self.board.san(opp_move)
                            self.board.push(opp_move)
                            self.san_history.append(opp_san)
                            self.last_move = opp_move
                            self.status_text = f"Black played {opp_san} — White to move"
                            if self._finish_from_board_state():
                                done = True
                    elif sq != self.selected_sq and sq in movable:
                        # Switch selection to another movable White piece
                        self.select_attempts += 1
                        self.own_piece_selects += 1
                        self.selected_sq = sq
                        legal = True
                        hit = False
                        badge = f"RESEL {sq_name}"
                        self.status_text = f"Selected {sq_name.upper()} — click destination"
                        self.status_is_error = False
                    else:
                        self.move_attempts += 1
                        self.illegal_actions += 1
                        self.consec_illegal += 1
                        from_name = chess.square_name(self.selected_sq)
                        self.selected_sq = None
                        badge = f"ILLEGAL {from_name}->{sq_name}"
                        self.status_text = f"Illegal move {from_name}->{sq_name} ({self.consec_illegal}/{self.max_consec_illegal})"
                        self.status_is_error = True

        # Check forfeit or step limit
        if not done:
            if self.consec_illegal >= self.max_consec_illegal:
                self.forfeit = True
                self.game_result = "0-1"
                self.termination_reason = "forfeit_illegal"
                self.status_text = f"Forfeit ({self.max_consec_illegal} illegal actions)"
                self.status_is_error = True
                badge = "FORFEIT ILLEGAL"
                done = True
            elif self.clicks_this_move >= self.max_clicks_per_move:
                self.forfeit = True
                self.game_result = "0-1"
                self.termination_reason = "forfeit_stall"
                self.status_text = "Forfeit (stalled on move)"
                self.status_is_error = True
                badge = "FORFEIT STALL"
                done = True
            elif self.step_count >= self.max_steps:
                if self.legal_moves_played == 0:
                    self.forfeit = True
                    self.game_result = "0-1"
                    self.termination_reason = "forfeit_max_steps"
                else:
                    self.game_result = "1/2-1/2"
                    self.termination_reason = "max_steps_draw"
                done = True

        obs = self._make_obs()
        info = {
            "legal": legal,
            "hit": hit,
            "badge": badge,
            "hud_stats": self._hud_stats(),
            "termination_reason": self.termination_reason,
            "game_result": self.game_result,
        }
        return obs, done, info

    def episode_metrics(self) -> dict[str, Any]:
        board_click_rate = (
            float(self.board_clicks) / float(self.step_count) if self.step_count > 0 else 0.0
        )
        own_sel_rate = (
            float(self.own_piece_selects) / float(self.select_attempts)
            if self.select_attempts > 0
            else 0.0
        )
        # Legal move rate counts completed legal moves over all failed-selection + destination attempts
        # so an agent that never even selects a White piece cleanly gets legal_move_rate = 0.0!
        effective_attempts = max(self.move_attempts, self.legal_moves_played + self.illegal_actions)
        legal_move_rate = (
            float(self.legal_moves_played) / float(effective_attempts)
            if effective_attempts > 0
            else 0.0
        )
        score = 1.0 if self.game_result == "1-0" else (0.5 if self.game_result == "1/2-1/2" else 0.0)
        return {
            "won": self.game_result == "1-0",
            "draw": self.game_result == "1/2-1/2",
            "loss": self.game_result == "0-1",
            "score": score,
            "game_result": self.game_result,
            "tier": self.tier.tier_id,
            "opp_elo": self.tier.elo,
            "plies_survived": int(self.board.ply()),
            "white_moves_played": int(self.legal_moves_played),
            "board_click_rate": round(board_click_rate, 4),
            "own_piece_select_rate": round(own_sel_rate, 4),
            "legal_move_rate": round(legal_move_rate, 4),
            "forfeit": bool(self.forfeit),
            "termination_reason": self.termination_reason,
            "final_fen": self.board.fen(),
        }

    def close(self) -> None:
        if self.opponent is not None:
            self.opponent.close()
            self.opponent = None


def make_visual_oracle_chess_policy(
    tier: ChessOpponentTier = BUILTIN_CHESS_TIERS[2],
    seed: int = 0,
) -> Callable[[ArenaObs, np.random.Generator], ArenaAction]:
    """2-click visual chess policy driven by a built-in engine (for tests & Elo sanity checks)."""
    engine = ChessOpponent(tier, seed=seed)
    pending_dest: list[int | None] = [None]

    def _policy(obs: ArenaObs, _rng: np.random.Generator) -> ArenaAction:
        fen = str(obs.meta.get("fen", chess.STARTING_FEN))
        board = chess.Board(fen)
        sel_name = obs.meta.get("selected_sq")
        if sel_name is not None and pending_dest[0] is not None:
            dest = pending_dest[0]
            pending_dest[0] = None
            x, y = square_center_norm(dest)
            return ArenaAction(type="click", x=x, y=y, particle_xy=[(x, y)], particle_types=["click"])
        move = engine.choose_move(board)
        pending_dest[0] = move.to_square
        x, y = square_center_norm(move.from_square)
        return ArenaAction(type="click", x=x, y=y, particle_xy=[(x, y)], particle_types=["click"])

    return _policy
