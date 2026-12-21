"""Deterministic MineOS simulator, Markov oracle, and episode generator for all 5 task families."""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass
from typing import Any

from unjev.env.minesweeper import (
    board_canonical_key,
    find_deducible_safe_cells,
    generate_solvable_board,
    reveal_cell,
)
from unjev.env.schema import (
    BBox,
    CORE_WORDS,
    EpisodeSpec,
    GoalSpec,
    OOD_FONTS,
    OOD_THEMES,
    OOD_WORDS,
    TRAIN_FONTS,
    TRAIN_THEMES,
    Action,
    UIState,
    ValidAction,
    Widget,
    point_in_bbox,
    sanitize_text,
)

# Field label catalogs
INPUT_LABELS: tuple[str, ...] = ("Code", "Seed", "Name", "Player", "Search", "Tag")
CHECKBOX_LABELS: tuple[str, ...] = ("Sound", "Music", "Timer", "Hints", "Marks", "Autosave")


@dataclass
class StepInfo:
    """Diagnostic metadata returned by simulator.step()."""

    event: str  # "revealed" | "won" | "mine_hit" | "focused" | "toggled" | "clicked_button" | "typed" | "done" | "missed_bbox" | "unfocused_type" | "noop"
    hit_widget_id: str = ""
    hit_cell: tuple[int, int] | None = None
    goal_satisfied: bool = False
    terminated: bool = False


# ---------------------------------------------------------------------------
# Goal Satisfaction & Pure-Markov Oracle
# ---------------------------------------------------------------------------
def is_goal_satisfied(state: UIState, goal: GoalSpec) -> bool:
    """Pure Markov check: has the UIState reached the episode's target goal?"""
    if goal.family == "minesweeper_clear":
        return state.board is not None and state.board.status == "won"

    if goal.family in ("direct_type", "click_then_type"):
        w = state.get_widget(goal.target_input_id)
        return w is not None and sanitize_text(w.text) == sanitize_text(goal.target_text)

    if goal.family == "dialog_workflow":
        w = state.get_widget(goal.target_input_id)
        text_ok = w is not None and sanitize_text(w.text) == sanitize_text(goal.target_text)
        btn_ok = goal.submit_widget_id in state.clicked_widgets
        return text_ok and btn_ok

    if goal.family == "settings_multitarget":
        if goal.subtype == "multi_button":
            return any(wid in state.clicked_widgets for wid in goal.any_click_widget_ids)
        if goal.subtype == "multi_checkbox":
            checks_ok = all(
                (w := state.get_widget(cid)) is not None and w.checked
                for cid in goal.required_checked_ids
            )
            if goal.submit_widget_id:
                return checks_ok and (goal.submit_widget_id in state.clicked_widgets)
            return checks_ok

    return False


def is_terminal_failure(state: UIState) -> bool:
    """Return True if the state entered an unrecoverable failure (e.g. exploded mine)."""
    return state.board is not None and state.board.status == "lost"


def get_valid_actions(state: UIState, goal: GoalSpec) -> list[ValidAction]:
    """Return ALL optimal valid action modes for the current Markov UIState."""
    if is_terminal_failure(state):
        return []

    if is_goal_satisfied(state, goal):
        return [ValidAction(type="done", mode_id="done")]

    if goal.family == "minesweeper_clear":
        assert state.board is not None
        allow_subset = goal.subtype == "deduce"
        safe_cells = find_deducible_safe_cells(state.board, allow_subset=allow_subset)
        # Fallback to subset solver if needed
        if not safe_cells and not allow_subset:
            safe_cells = find_deducible_safe_cells(state.board, allow_subset=True)
        return [
            ValidAction(
                type="click",
                mode_id=f"cell_{r}_{c}",
                widget_id=f"cell_{r}_{c}",
                widget_label=f"Tile ({r},{c})",
                bbox=state.board.cell_bbox(r, c),
            )
            for (r, c) in safe_cells
        ]

    if goal.family in ("direct_type", "click_then_type"):
        target = state.get_widget(goal.target_input_id)
        assert target is not None
        if target.focused:
            return [
                ValidAction(
                    type="type",
                    mode_id=f"type_{target.id}",
                    widget_id=target.id,
                    widget_label=target.label,
                    bbox=target.bbox,
                    text=goal.target_text,
                )
            ]
        return [
            ValidAction(
                type="click",
                mode_id=f"focus_{target.id}",
                widget_id=target.id,
                widget_label=target.label,
                bbox=target.bbox,
            )
        ]

    if goal.family == "dialog_workflow":
        target = state.get_widget(goal.target_input_id)
        submit = state.get_widget(goal.submit_widget_id)
        assert target is not None and submit is not None
        if sanitize_text(target.text) != sanitize_text(goal.target_text):
            if target.focused:
                return [
                    ValidAction(
                        type="type",
                        mode_id=f"type_{target.id}",
                        widget_id=target.id,
                        widget_label=target.label,
                        bbox=target.bbox,
                        text=goal.target_text,
                    )
                ]
            return [
                ValidAction(
                    type="click",
                    mode_id=f"focus_{target.id}",
                    widget_id=target.id,
                    widget_label=target.label,
                    bbox=target.bbox,
                )
            ]
        return [
            ValidAction(
                type="click",
                mode_id=f"click_{submit.id}",
                widget_id=submit.id,
                widget_label=submit.label,
                bbox=submit.bbox,
            )
        ]

    if goal.family == "settings_multitarget":
        if goal.subtype == "multi_button":
            out: list[ValidAction] = []
            for wid in goal.any_click_widget_ids:
                w = state.get_widget(wid)
                if w is not None:
                    out.append(
                        ValidAction(
                            type="click",
                            mode_id=f"click_{w.id}",
                            widget_id=w.id,
                            widget_label=w.label,
                            bbox=w.bbox,
                        )
                    )
            return out

        if goal.subtype == "multi_checkbox":
            remaining: list[ValidAction] = []
            for cid in goal.required_checked_ids:
                w = state.get_widget(cid)
                if w is not None and not w.checked:
                    remaining.append(
                        ValidAction(
                            type="click",
                            mode_id=f"check_{w.id}",
                            widget_id=w.id,
                            widget_label=w.label,
                            bbox=w.bbox,
                        )
                    )
            if remaining:
                return remaining
            if goal.submit_widget_id:
                sub = state.get_widget(goal.submit_widget_id)
                if sub is not None:
                    return [
                        ValidAction(
                            type="click",
                            mode_id=f"click_{sub.id}",
                            widget_id=sub.id,
                            widget_label=sub.label,
                            bbox=sub.bbox,
                        )
                    ]
    return []


# ---------------------------------------------------------------------------
# Pure Deterministic Simulator Transition
# ---------------------------------------------------------------------------
def _update_banners(state: UIState, goal: GoalSpec) -> None:
    """Keep visual HUD / completion banners strictly synced with state."""
    if state.board is not None:
        if state.board.status == "lost":
            state.status_banner = "BOOM! MINE HIT"
            state.status_kind = "error"
            state.prompt_banner = f"Mines: {state.board.mine_count()}  |  EXPLODED"
            return
        safe_left = state.board.remaining_safe_count()
        state.prompt_banner = (
            f"Mines: {state.board.mine_count()}  |  Flags: {state.board.flag_count()}  |  Safe: {safe_left}"
        )

    if is_goal_satisfied(state, goal):
        state.status_banner = goal.success_banner
        state.status_kind = "success"
    elif state.status_kind != "error":
        state.status_banner = ""
        state.status_kind = "none"


def step_state(state: UIState, goal: GoalSpec, action: Action) -> tuple[UIState, StepInfo]:
    """Execute an interpretable Action on UIState and return (next_state, StepInfo)."""
    ns = copy.deepcopy(state)

    if action.type == "done":
        ns.done_called = True
        sat = is_goal_satisfied(ns, goal)
        return ns, StepInfo(event="done", goal_satisfied=sat, terminated=True)

    if is_terminal_failure(ns):
        return ns, StepInfo(event="noop", goal_satisfied=False, terminated=True)

    if action.type == "type":
        focused = ns.focused_widget()
        if focused is None:
            return ns, StepInfo(event="unfocused_type", goal_satisfied=is_goal_satisfied(ns, goal), terminated=False)
        focused.text = sanitize_text(action.text)
        # Reset premature submit clicks if text was changed
        if goal.family == "dialog_workflow" and goal.submit_widget_id in ns.clicked_widgets:
            if sanitize_text(focused.text) != sanitize_text(goal.target_text):
                ns.clicked_widgets = [w for w in ns.clicked_widgets if w != goal.submit_widget_id]
        _update_banners(ns, goal)
        return ns, StepInfo(
            event="typed",
            hit_widget_id=focused.id,
            goal_satisfied=is_goal_satisfied(ns, goal),
            terminated=False,
        )

    # action.type == "click"
    x, y = action.x, action.y

    # 1. Hit-test widgets (reverse order so top-most wins)
    for w in reversed(ns.widgets):
        if point_in_bbox(x, y, w.bbox):
            if w.kind == "text_input":
                for other in ns.widgets:
                    if other.kind == "text_input":
                        other.focused = other.id == w.id
                _update_banners(ns, goal)
                return ns, StepInfo(
                    event="focused",
                    hit_widget_id=w.id,
                    goal_satisfied=is_goal_satisfied(ns, goal),
                    terminated=False,
                )

            if w.kind == "checkbox":
                w.checked = not w.checked
                _update_banners(ns, goal)
                return ns, StepInfo(
                    event="toggled",
                    hit_widget_id=w.id,
                    goal_satisfied=is_goal_satisfied(ns, goal),
                    terminated=False,
                )

            if w.kind in ("button", "close_btn"):
                # Clear focus when clicking a button
                for other in ns.widgets:
                    if other.kind == "text_input":
                        other.focused = False

                # Special behavior for "Clear" / "Reset" distractor buttons: clear text inputs
                if w.label.lower() in ("clear", "reset") and w.id != goal.submit_widget_id and w.id not in goal.any_click_widget_ids:
                    for other in ns.widgets:
                        if other.kind == "text_input":
                            other.text = ""
                    ns.clicked_widgets = [cid for cid in ns.clicked_widgets if cid != goal.submit_widget_id]
                else:
                    # For dialog_workflow, only record submit click if target text already matches
                    if goal.family == "dialog_workflow" and w.id == goal.submit_widget_id:
                        inp = ns.get_widget(goal.target_input_id)
                        if inp is not None and sanitize_text(inp.text) == sanitize_text(goal.target_text):
                            if w.id not in ns.clicked_widgets:
                                ns.clicked_widgets.append(w.id)
                    else:
                        if w.id not in ns.clicked_widgets:
                            ns.clicked_widgets.append(w.id)

                _update_banners(ns, goal)
                return ns, StepInfo(
                    event="clicked_button",
                    hit_widget_id=w.id,
                    goal_satisfied=is_goal_satisfied(ns, goal),
                    terminated=False,
                )

    # 2. Hit-test Minesweeper board cells
    if ns.board is not None and point_in_bbox(x, y, ns.board.board_bbox):
        bx0, by0, bx1, by1 = ns.board.board_bbox
        c = int((x - bx0) / max(1e-9, (bx1 - bx0)) * ns.board.cols)
        r = int((y - by0) / max(1e-9, (by1 - by0)) * ns.board.rows)
        r = max(0, min(ns.board.rows - 1, r))
        c = max(0, min(ns.board.cols - 1, c))
        new_board, outcome = reveal_cell(ns.board, r, c)
        ns.board = new_board
        _update_banners(ns, goal)
        return ns, StepInfo(
            event=outcome,
            hit_widget_id=f"cell_{r}_{c}",
            hit_cell=(r, c),
            goal_satisfied=is_goal_satisfied(ns, goal),
            terminated=(outcome == "mine_hit"),
        )

    # 3. Clicked empty background -> unfocus text inputs
    for other in ns.widgets:
        if other.kind == "text_input":
            other.focused = False
    _update_banners(ns, goal)
    return ns, StepInfo(event="missed_bbox", goal_satisfied=is_goal_satisfied(ns, goal), terminated=False)


# ---------------------------------------------------------------------------
# Spatial Sampling & Compositional Split Partitioning
# ---------------------------------------------------------------------------
def sample_point_in_bbox(rng: random.Random, bbox: BBox, inset_frac: float = 0.14) -> tuple[float, float]:
    """Sample a click (x, y) uniformly from the inset interior of a valid bbox."""
    x0, y0, x1, y1 = bbox
    w = x1 - x0
    h = y1 - y0
    ix = w * inset_frac
    iy = h * inset_frac
    x = rng.uniform(x0 + ix, x1 - ix)
    y = rng.uniform(y0 + iy, y1 - iy)
    return (x, y)


def sample_action_from_valid(rng: random.Random, valid: ValidAction, inset_frac: float = 0.14) -> Action:
    if valid.type == "click":
        x, y = sample_point_in_bbox(rng, valid.bbox, inset_frac=inset_frac)
        return Action(type="click", x=x, y=y)
    if valid.type == "type":
        return Action(type="type", text=valid.text)
    return Action(type="done")


def _select_word_for_label(
    rng: random.Random,
    label: str,
    split: str,
    holdout_bucket: str,
) -> str:
    """Strictly partition (label, word) pairs across train / val / test_holdout.

    - holdout_ood_text uses strictly unseen OOD_WORDS.
    - Otherwise uses CORE_WORDS partitioned deterministically by (word_idx + 3 * label_idx) % 10:
        train -> {0..7} (51-52 words/label; all 64 CORE_WORDS appear across labels in train!)
        val   -> {8}    (6-7 unseen (label, word) combos)
        test_holdout -> {9} (6-7 strictly unseen (label, word) combos)
    """
    if holdout_bucket == "ood_text":
        return rng.choice(OOD_WORDS)

    label_idx = INPUT_LABELS.index(label) if label in INPUT_LABELS else 0
    if split == "train":
        allowed = [w for i, w in enumerate(CORE_WORDS) if (i + 3 * label_idx) % 10 <= 7]
    elif split == "val":
        allowed = [w for i, w in enumerate(CORE_WORDS) if (i + 3 * label_idx) % 10 == 8]
    else:
        allowed = [w for i, w in enumerate(CORE_WORDS) if (i + 3 * label_idx) % 10 == 9]
    return rng.choice(allowed)


def _sample_window_rect(rng: random.Random, min_w: float = 0.80, max_w: float = 0.90, min_h: float = 0.82, max_h: float = 0.91) -> BBox:
    w = rng.uniform(min_w, max_w)
    h = rng.uniform(min_h, max_h)
    margin = 0.035
    x0 = rng.uniform(margin, 1.0 - w - margin)
    y0 = rng.uniform(margin, 1.0 - h - margin)
    return (x0, y0, x0 + w, y0 + h)


def _make_close_button(win: BBox, layout_variant: str) -> Widget:
    wx0, wy0, wx1, _ = win
    title_h = 0.092
    btn_s = 0.068
    pad = (title_h - btn_s) * 0.5
    if layout_variant == "flipped_hud":
        bx0 = wx0 + pad + 0.008
    else:
        bx0 = wx1 - pad - btn_s - 0.008
    by0 = wy0 + pad
    return Widget(
        id="btn_close_x",
        kind="close_btn",
        label="X",
        bbox=(bx0, by0, bx0 + btn_s, by0 + btn_s),
        style="danger",
    )


def _compute_episode_signature(state: UIState, goal: GoalSpec, instruction: str) -> str:
    """Deterministic canonical signature used for strict cross-split anti-leakage checks."""
    parts: list[str] = [
        goal.family,
        goal.subtype,
        instruction,
        state.layout_variant,
        state.theme,
        state.font,
    ]
    if state.board is not None:
        parts.append(board_canonical_key(state.board))
    for w in state.widgets:
        qbox = tuple(round(v, 2) for v in w.bbox)
        parts.append(f"{w.id}:{w.kind}:{w.label}:{w.focused}:{w.checked}:{qbox}")
    raw = "|".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


# ---------------------------------------------------------------------------
# Episode Builders for All 5 Task Families
# ---------------------------------------------------------------------------
def _build_minesweeper_episode(
    rng: random.Random,
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    theme: str,
    font: str,
    layout_variant: str,
) -> EpisodeSpec:
    win = _sample_window_rect(rng, min_w=0.82, max_w=0.90, min_h=0.84, max_h=0.92)
    wx0, wy0, wx1, wy1 = win
    win_w = wx1 - wx0
    win_h = wy1 - wy0

    # 6x6 generalization grid for half of ood_visual; crisp 5x5 otherwise
    is_6x6 = (holdout_bucket == "ood_visual") and (rng.random() < 0.50)
    rows = cols = 6 if is_6x6 else 5
    num_mines = rng.choice([6, 7]) if is_6x6 else rng.choice([4, 5])
    target_hidden = rng.choice([2, 3, 4])
    # ~20% deduce_mode (1 unflagged mine -> forced/subset deduction)
    deduce_mode = rng.random() < 0.20

    # Compute crisp square board_bbox inside content area below title + HUD banner
    content_y0 = wy0 + 0.092 + 0.088 + 0.015
    content_y1 = wy1 - 0.088  # leave clean room for victory/boom banner
    avail_h = content_y1 - content_y0
    avail_w = win_w - 0.07
    side = min(avail_h, avail_w) * rng.uniform(0.92, 0.98)
    if layout_variant == "flipped_hud":
        bx0 = wx0 + 0.035 + rng.uniform(0.0, max(0.001, avail_w - side))
    else:
        bx0 = wx0 + (win_w - side) * 0.5 + rng.uniform(-0.018, 0.018)
        bx0 = max(wx0 + 0.03, min(wx1 - side - 0.03, bx0))
    by0 = content_y0 + (avail_h - side) * 0.5
    board_bbox: BBox = (bx0, by0, bx0 + side, by0 + side)

    board = generate_solvable_board(
        rng=rng,
        rows=rows,
        cols=cols,
        num_mines=num_mines,
        target_hidden_safe=target_hidden,
        board_bbox=board_bbox,
        require_multimodal=True,
        deduce_mode=deduce_mode,
    )

    widgets = [_make_close_button(win, layout_variant)]
    goal = GoalSpec(
        family="minesweeper_clear",
        subtype="deduce" if deduce_mode else "flagged",
        success_banner="YOU WIN!",
    )
    state = UIState(
        screen_kind="minesweeper",
        window_title="MineOS — Minesweeper",
        window_bbox=win,
        theme=theme,
        font=font,
        layout_variant=layout_variant,
        widgets=widgets,
        board=board,
    )
    _update_banners(state, goal)

    instruction = rng.choice(
        [
            "Click safe tiles to clear the Minesweeper board.",
            "Reveal all safe Minesweeper cells without hitting a mine.",
        ]
    )
    init_valid = get_valid_actions(state, goal)
    # Count exact steps on greedy branch (+1 for DONE)
    sim_s = copy.deepcopy(state)
    clicks_needed = 0
    while not is_goal_satisfied(sim_s, goal) and clicks_needed < 12:
        va = get_valid_actions(sim_s, goal)
        if not va:
            break
        sim_s, _ = step_state(sim_s, goal, sample_action_from_valid(rng, va[0]))
        clicks_needed += 1

    sig = _compute_episode_signature(state, goal, instruction)
    return EpisodeSpec(
        episode_id=episode_id,
        split=split,
        holdout_bucket=holdout_bucket,
        seed=seed,
        task_family="minesweeper_clear",
        instruction=instruction,
        optimal_steps=clicks_needed + 1,
        is_multimodal_discrete=len(init_valid) >= 2,
        canonical_signature=sig,
        initial_state=state,
        goal=goal,
    )


def _bboxes_overlap(a: BBox, b: BBox, eps: float = 1e-4) -> bool:
    return (a[0] + eps < b[2]) and (b[0] + eps < a[2]) and (a[1] + eps < b[3]) and (b[1] + eps < a[3])


def _assert_no_widget_overlap(widgets: list[Widget]) -> None:
    for i in range(len(widgets)):
        for j in range(i + 1, len(widgets)):
            if _bboxes_overlap(widgets[i].bbox, widgets[j].bbox):
                raise AssertionError(
                    f"Overlapping widgets {widgets[i].id} {widgets[i].bbox} vs {widgets[j].id} {widgets[j].bbox}"
                )


def _layout_input_dialog(
    rng: random.Random,
    win: BBox,
    layout_variant: str,
    input_labels: list[str],
    button_specs: list[tuple[str, str, str]],  # (id, label, style)
    focused_idx: int | None,
) -> list[Widget]:
    """Build non-overlapping labeled text inputs + bottom button row inside window."""
    wx0, wy0, wx1, wy1 = win
    widgets: list[Widget] = [_make_close_button(win, layout_variant)]

    pad_x = 0.055
    content_x0 = wx0 + pad_x
    content_x1 = wx1 - pad_x
    content_w = content_x1 - content_x0

    # Bottom button row (strictly above status banner area)
    btn_h = 0.082
    btn_y1 = wy1 - 0.096
    btn_y0 = btn_y1 - btn_h

    # Strictly bounded vertical band between prompt banner and bottom buttons
    band_y0 = wy0 + 0.192
    band_y1 = btn_y0 - 0.022
    band_h = band_y1 - band_y0

    n_inputs = len(input_labels)
    if n_inputs == 3:
        lbl_h = 0.036
        box_h = min(0.082, (band_h - 3 * lbl_h - 0.036) / 3.0)
        row_gap = max(0.014, (band_h - 3 * (lbl_h + box_h)) / 3.0)
    elif n_inputs == 2:
        lbl_h = 0.040
        box_h = 0.092
        row_gap = 0.036
    else:
        lbl_h = 0.042
        box_h = 0.098
        row_gap = 0.020

    total_in_h = n_inputs * (lbl_h + box_h) + max(0, n_inputs - 1) * row_gap
    slack = max(0.0, band_h - total_in_h)
    y_cursor = band_y0 + rng.uniform(0.10, 0.70) * slack

    for idx, label in enumerate(input_labels):
        in_w = content_w * rng.uniform(0.90, 1.0)
        if layout_variant == "flipped_hud":
            ix0 = content_x1 - in_w
        else:
            ix0 = content_x0 + rng.uniform(0.0, content_w - in_w)
        iy0 = y_cursor + lbl_h
        iy1 = iy0 + box_h
        widgets.append(
            Widget(
                id=f"input_{label.lower()}",
                kind="text_input",
                label=label,
                bbox=(ix0, iy0, ix0 + in_w, iy1),
                text="",
                focused=(focused_idx == idx),
            )
        )
        y_cursor = iy1 + row_gap

    n_btns = len(button_specs)
    gap = 0.030
    btn_w = min(0.28, (content_w - gap * (n_btns - 1)) / max(1, n_btns))
    total_bw = n_btns * btn_w + (n_btns - 1) * gap
    if layout_variant == "flipped_hud":
        start_x = content_x0
    else:
        start_x = content_x0 + (content_w - total_bw) * rng.uniform(0.15, 0.85)

    for bi, (bid, blabel, bstyle) in enumerate(button_specs):
        bx0 = start_x + bi * (btn_w + gap)
        widgets.append(
            Widget(
                id=bid,
                kind="button",
                label=blabel,
                bbox=(bx0, btn_y0, bx0 + btn_w, btn_y1),
                style=bstyle,
            )
        )
    _assert_no_widget_overlap(widgets)
    return widgets


def _build_direct_type_episode(
    rng: random.Random,
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    theme: str,
    font: str,
    layout_variant: str,
) -> EpisodeSpec:
    win = _sample_window_rect(rng, min_w=0.80, max_w=0.90, min_h=0.78, max_h=0.88)
    n_inputs = rng.choice([1, 2])
    labels = rng.sample(list(INPUT_LABELS), n_inputs)
    target_idx = rng.randrange(n_inputs)
    target_label = labels[target_idx]
    word = _select_word_for_label(rng, target_label, split, holdout_bucket)

    buttons = [("btn_clear", "Clear", "secondary"), ("btn_cancel", "Cancel", "secondary")]
    rng.shuffle(buttons)
    widgets = _layout_input_dialog(rng, win, layout_variant, labels, buttons, focused_idx=target_idx)

    goal = GoalSpec(
        family="direct_type",
        subtype="active_input",
        target_input_id=f"input_{target_label.lower()}",
        target_text=word,
        success_banner="ACCEPTED!",
    )
    state = UIState(
        screen_kind="dialog_input",
        window_title="MineOS — Quick Input",
        window_bbox=win,
        theme=theme,
        font=font,
        layout_variant=layout_variant,
        prompt_banner=f"Active Field: {target_label}",
        widgets=widgets,
    )
    instruction = rng.choice(
        [
            f"Type '{word}' into the active {target_label} box.",
            f"Enter '{word}' in the focused {target_label} field.",
        ]
    )
    sig = _compute_episode_signature(state, goal, instruction)
    return EpisodeSpec(
        episode_id=episode_id,
        split=split,
        holdout_bucket=holdout_bucket,
        seed=seed,
        task_family="direct_type",
        instruction=instruction,
        optimal_steps=2,  # TYPE -> DONE
        is_multimodal_discrete=False,
        canonical_signature=sig,
        initial_state=state,
        goal=goal,
    )


def _build_click_then_type_episode(
    rng: random.Random,
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    theme: str,
    font: str,
    layout_variant: str,
) -> EpisodeSpec:
    win = _sample_window_rect(rng, min_w=0.82, max_w=0.90, min_h=0.84, max_h=0.91)
    n_inputs = rng.choice([2, 3])
    labels = rng.sample(list(INPUT_LABELS), n_inputs)
    target_idx = rng.randrange(n_inputs)
    target_label = labels[target_idx]
    word = _select_word_for_label(rng, target_label, split, holdout_bucket)

    # Half the time NO box is focused; half the time a DISTRACTOR box is focused!
    distractor_indices = [i for i in range(n_inputs) if i != target_idx]
    focused_idx = rng.choice(distractor_indices) if rng.random() < 0.5 else None

    buttons = [("btn_clear", "Clear", "secondary"), ("btn_cancel", "Cancel", "secondary")]
    rng.shuffle(buttons)
    widgets = _layout_input_dialog(rng, win, layout_variant, labels, buttons, focused_idx=focused_idx)

    goal = GoalSpec(
        family="click_then_type",
        subtype="distractor_focused" if focused_idx is not None else "unfocused",
        target_input_id=f"input_{target_label.lower()}",
        target_text=word,
        success_banner="ACCEPTED!",
    )
    state = UIState(
        screen_kind="dialog_input",
        window_title="MineOS — Game Console",
        window_bbox=win,
        theme=theme,
        font=font,
        layout_variant=layout_variant,
        prompt_banner="Select a field and enter value",
        widgets=widgets,
    )
    instruction = rng.choice(
        [
            f"Type '{word}' into the {target_label} box.",
            f"Click {target_label} and enter '{word}'.",
        ]
    )
    sig = _compute_episode_signature(state, goal, instruction)
    return EpisodeSpec(
        episode_id=episode_id,
        split=split,
        holdout_bucket=holdout_bucket,
        seed=seed,
        task_family="click_then_type",
        instruction=instruction,
        optimal_steps=3,  # CLICK -> TYPE -> DONE
        is_multimodal_discrete=False,
        canonical_signature=sig,
        initial_state=state,
        goal=goal,
    )


def _build_dialog_workflow_episode(
    rng: random.Random,
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    theme: str,
    font: str,
    layout_variant: str,
) -> EpisodeSpec:
    win = _sample_window_rect(rng, min_w=0.80, max_w=0.90, min_h=0.82, max_h=0.90)
    archetype = rng.choice(["defuse", "highscore", "setup"])

    if archetype == "defuse":
        win_title = "MineOS — Bomb Defusal"
        primary_label = "Code"
        extra_label = rng.choice([l for l in INPUT_LABELS if l != primary_label])
        labels = [primary_label, extra_label]
        submit_spec = ("btn_defuse", "Defuse", "primary")
        other_btns = [("btn_cancel", "Cancel", "secondary")]
        banner = "BOMB ARMED — ENTER DEFUSAL CODE"
        success_banner = "DEFUSED!"
    elif archetype == "highscore":
        win_title = "MineOS — High Scores"
        primary_label = "Name"
        extra_label = rng.choice([l for l in INPUT_LABELS if l != primary_label])
        labels = [primary_label, extra_label]
        submit_spec = ("btn_save", "Save", "primary")
        other_btns = [("btn_clear", "Clear", "secondary"), ("btn_cancel", "Cancel", "secondary")]
        banner = "NEW HIGH SCORE! SAVE CALLSIGN"
        success_banner = "SAVED!"
    else:
        win_title = "MineOS — Custom Game"
        primary_label = rng.choice(["Seed", "Player"])
        extra_label = rng.choice([l for l in INPUT_LABELS if l != primary_label])
        labels = [primary_label, extra_label]
        submit_spec = ("btn_play", "Play", "primary")
        other_btns = [("btn_cancel", "Cancel", "secondary")]
        banner = "CONFIGURE NEW MINEOS MATCH"
        success_banner = "STARTED!"

    rng.shuffle(labels)
    target_idx = labels.index(primary_label)
    word = _select_word_for_label(rng, primary_label, split, holdout_bucket)

    # Target input starts unfocused (50% distractor focused, 50% none focused)
    other_idx = 1 - target_idx
    focused_idx = other_idx if rng.random() < 0.45 else None

    buttons = [submit_spec] + other_btns
    rng.shuffle(buttons)
    widgets = _layout_input_dialog(rng, win, layout_variant, labels, buttons, focused_idx=focused_idx)

    goal = GoalSpec(
        family="dialog_workflow",
        subtype=archetype,
        target_input_id=f"input_{primary_label.lower()}",
        target_text=word,
        submit_widget_id=submit_spec[0],
        success_banner=success_banner,
    )
    state = UIState(
        screen_kind="dialog_input",
        window_title=win_title,
        window_bbox=win,
        theme=theme,
        font=font,
        layout_variant=layout_variant,
        prompt_banner=banner,
        widgets=widgets,
    )
    if archetype == "defuse":
        instruction = f"Defuse bomb: type '{word}' into {primary_label} and click {submit_spec[1]}."
    elif archetype == "highscore":
        instruction = f"Enter '{word}' in {primary_label} and click {submit_spec[1]}."
    else:
        instruction = f"Type '{word}' into {primary_label}, then click {submit_spec[1]}."

    sig = _compute_episode_signature(state, goal, instruction)
    return EpisodeSpec(
        episode_id=episode_id,
        split=split,
        holdout_bucket=holdout_bucket,
        seed=seed,
        task_family="dialog_workflow",
        instruction=instruction,
        optimal_steps=4,  # CLICK(input) -> TYPE(word) -> CLICK(submit) -> DONE
        is_multimodal_discrete=False,
        canonical_signature=sig,
        initial_state=state,
        goal=goal,
    )


def _build_settings_multitarget_episode(
    rng: random.Random,
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    theme: str,
    font: str,
    layout_variant: str,
) -> EpisodeSpec:
    win = _sample_window_rect(rng, min_w=0.82, max_w=0.90, min_h=0.84, max_h=0.91)
    wx0, wy0, wx1, wy1 = win
    pad_x = 0.055
    content_x0 = wx0 + pad_x
    content_x1 = wx1 - pad_x
    content_w = content_x1 - content_x0

    subtype = rng.choice(["multi_button", "multi_checkbox"])
    widgets: list[Widget] = [_make_close_button(win, layout_variant)]

    # 4 checkboxes laid out cleanly in 1 column (or 2x2 grid in flipped_hud!)
    chosen_checks = rng.sample(list(CHECKBOX_LABELS), 4)
    y_top = wy0 + 0.196

    if subtype == "multi_checkbox":
        target_pair = rng.sample(chosen_checks, 2)
        distractor_checked = rng.choice([c for c in chosen_checks if c not in target_pair]) if rng.random() < 0.5 else None
    else:
        target_pair = []
        distractor_checked = rng.choice(chosen_checks) if rng.random() < 0.5 else None

    if layout_variant == "flipped_hud":
        # 2x2 checkbox grid for visual layout generalization
        cell_w = (content_w - 0.03) * 0.5
        cell_h = 0.095
        for idx, clabel in enumerate(chosen_checks):
            row = idx // 2
            col = idx % 2
            cx0 = content_x0 + col * (cell_w + 0.03)
            cy0 = y_top + row * (cell_h + 0.045)
            widgets.append(
                Widget(
                    id=f"chk_{clabel.lower()}",
                    kind="checkbox",
                    label=clabel,
                    bbox=(cx0, cy0, cx0 + cell_w, cy0 + cell_h),
                    checked=(clabel == distractor_checked),
                )
            )
    else:
        row_h = 0.080
        row_gap = 0.020
        for idx, clabel in enumerate(chosen_checks):
            cy0 = y_top + idx * (row_h + row_gap)
            cw = content_w * rng.uniform(0.75, 0.92)
            cx0 = content_x0 + rng.uniform(0.0, content_w - cw)
            widgets.append(
                Widget(
                    id=f"chk_{clabel.lower()}",
                    kind="checkbox",
                    label=clabel,
                    bbox=(cx0, cy0, cx0 + cw, cy0 + row_h),
                    checked=(clabel == distractor_checked),
                )
            )

    # Bottom action buttons
    btn_h = 0.082
    btn_y1 = wy1 - 0.096
    btn_y0 = btn_y1 - btn_h
    if subtype == "multi_button":
        mode_pair = rng.choice(["cancel_or_x", "save_or_apply"])
        if mode_pair == "cancel_or_x":
            btn_specs = [
                ("btn_save", "Save", "primary"),
                ("btn_cancel", "Cancel", "secondary"),
                ("btn_reset", "Reset", "secondary"),
            ]
            any_ids = ["btn_cancel", "btn_close_x"]
            instruction = "Click either Cancel or the X close button."
            success_banner = "CLOSED!"
        else:
            btn_specs = [
                ("btn_save", "Save", "primary"),
                ("btn_apply", "Apply", "primary"),
                ("btn_cancel", "Cancel", "secondary"),
            ]
            any_ids = ["btn_save", "btn_apply"]
            instruction = "Click either Save or Apply."
            success_banner = "APPLIED!"
        rng.shuffle(btn_specs)
        gap = 0.025
        btn_w = (content_w - gap * (len(btn_specs) - 1)) / len(btn_specs)
        for bi, (bid, blabel, bstyle) in enumerate(btn_specs):
            bx0 = content_x0 + bi * (btn_w + gap)
            widgets.append(
                Widget(id=bid, kind="button", label=blabel, bbox=(bx0, btn_y0, bx0 + btn_w, btn_y1), style=bstyle)
            )
        goal = GoalSpec(
            family="settings_multitarget",
            subtype="multi_button",
            any_click_widget_ids=any_ids,
            success_banner=success_banner,
        )
        optimal_steps = 2  # CLICK(either) -> DONE
    else:
        btn_specs = [("btn_apply", "Apply", "primary"), ("btn_cancel", "Cancel", "secondary")]
        rng.shuffle(btn_specs)
        gap = 0.032
        btn_w = min(0.30, (content_w - gap) * 0.5)
        start_x = content_x0 + (content_w - (2 * btn_w + gap)) * 0.5
        for bi, (bid, blabel, bstyle) in enumerate(btn_specs):
            bx0 = start_x + bi * (btn_w + gap)
            widgets.append(
                Widget(id=bid, kind="button", label=blabel, bbox=(bx0, btn_y0, bx0 + btn_w, btn_y1), style=bstyle)
            )
        req_ids = [f"chk_{lbl.lower()}" for lbl in target_pair]
        goal = GoalSpec(
            family="settings_multitarget",
            subtype="multi_checkbox",
            required_checked_ids=req_ids,
            success_banner="APPLIED!",
        )
        instruction = f"Enable both {target_pair[0]} and {target_pair[1]}."
        optimal_steps = 3  # CLICK(A or B) -> CLICK(remaining) -> DONE

    _assert_no_widget_overlap(widgets)
    state = UIState(
        screen_kind="dialog_settings",
        window_title="MineOS — Settings",
        window_bbox=win,
        theme=theme,
        font=font,
        layout_variant=layout_variant,
        prompt_banner="Game Preferences & Controls",
        widgets=widgets,
    )
    sig = _compute_episode_signature(state, goal, instruction)
    return EpisodeSpec(
        episode_id=episode_id,
        split=split,
        holdout_bucket=holdout_bucket,
        seed=seed,
        task_family="settings_multitarget",
        instruction=instruction,
        optimal_steps=optimal_steps,
        is_multimodal_discrete=True,
        canonical_signature=sig,
        initial_state=state,
        goal=goal,
    )


def generate_episode(
    episode_id: str,
    split: str,
    holdout_bucket: str,
    seed: int,
    task_family: str,
) -> EpisodeSpec:
    """Deterministically generate a single MineOS EpisodeSpec for the given family/split/bucket."""
    rng = random.Random(seed)

    if holdout_bucket == "ood_visual":
        theme = rng.choice(OOD_THEMES)
        font = rng.choice(OOD_FONTS)
        layout_variant = "flipped_hud" if rng.random() < 0.75 else "standard"
    else:
        theme = rng.choice(TRAIN_THEMES)
        font = rng.choice(TRAIN_FONTS)
        layout_variant = "standard"

    if task_family == "minesweeper_clear":
        return _build_minesweeper_episode(rng, episode_id, split, holdout_bucket, seed, theme, font, layout_variant)
    if task_family == "direct_type":
        return _build_direct_type_episode(rng, episode_id, split, holdout_bucket, seed, theme, font, layout_variant)
    if task_family == "click_then_type":
        return _build_click_then_type_episode(rng, episode_id, split, holdout_bucket, seed, theme, font, layout_variant)
    if task_family == "dialog_workflow":
        return _build_dialog_workflow_episode(rng, episode_id, split, holdout_bucket, seed, theme, font, layout_variant)
    if task_family == "settings_multitarget":
        return _build_settings_multitarget_episode(rng, episode_id, split, holdout_bucket, seed, theme, font, layout_variant)
    raise ValueError(f"Unknown task_family: {task_family!r}")
