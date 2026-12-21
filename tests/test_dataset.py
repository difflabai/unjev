"""Comprehensive unit & integration tests for MineOS environment, dataset, integrity, and eval harness."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from unjev.data import (
    DatasetBuildConfig,
    MineOSEpisodeDataset,
    MineOSStepDataset,
    build_dataset,
    verify_dataset_integrity,
)
from unjev.env import (
    ACTION_DIM_CHAR,
    ACTION_DIM_VOCAB,
    ALL_FONTS,
    ALL_THEMES,
    CORE_WORDS,
    HOLDOUT_BUCKETS,
    MAX_TEXT_LEN,
    OOD_WORDS,
    TASK_FAMILIES,
    Action,
    ValidAction,
    decode_action_vector,
    decode_text_chars,
    decode_text_vocab,
    encode_action_vector,
    encode_text_chars,
    encode_text_vocab,
    find_deducible_safe_cells,
    find_instruction_span,
    generate_episode,
    generate_solvable_board,
    get_valid_actions,
    is_goal_satisfied,
    parse_canonical_action,
    pil_to_hypergan_tensor,
    render_action_overlay,
    render_state,
    reveal_cell,
    sample_action_from_valid,
    step_state,
)
from unjev.eval import (
    RandomPolicy,
    StatefulOraclePolicy,
    evaluate_closed_loop,
    evaluate_offline,
    evaluate_offline_predictions,
    make_unimodal_centroid_predictions,
    run_oracle_closed_loop,
)


def test_action_and_text_codecs_roundtrip() -> None:
    # Char codec roundtrip on both core and OOD words
    for word in CORE_WORDS[:8] + OOD_WORDS[:4]:
        cids = encode_text_chars(word)
        assert len(cids) == MAX_TEXT_LEN
        assert decode_text_chars(cids) == word

    # Vocab codec: core in 1..64, empty -> 0, OOD -> -1
    assert encode_text_vocab("") == 0
    assert encode_text_vocab(CORE_WORDS[0]) == 1
    assert decode_text_vocab(1) == CORE_WORDS[0]
    assert encode_text_vocab(OOD_WORDS[0]) == -1

    # Instruction span
    instr = "Defuse bomb: type 'zebra' into Code and click Defuse."
    s, e = find_instruction_span(instr, "zebra")
    assert instr[s:e] == "zebra"

    # Canonical string & vector codecs
    actions = [
        Action(type="click", x=0.25, y=0.75),
        Action(type="type", text="alpha"),
        Action(type="type", text="zebra"),  # OOD word
        Action(type="done"),
    ]
    for act in actions:
        parsed = parse_canonical_action(act.canonical_str())
        assert parsed.type == act.type
        assert parsed.text == act.text
        if act.type == "click":
            assert abs(parsed.x - act.x) < 1e-3 and abs(parsed.y - act.y) < 1e-3

        v_char = encode_action_vector(act, text_head="char")
        assert v_char.shape == (ACTION_DIM_CHAR,)
        assert np.isclose(v_char[0:3].sum(), 1.0)
        # Non-click must zero xy
        if act.type != "click":
            assert np.allclose(v_char[3:5], 0.0)
        # Non-type must put exact <PAD> one-hot on all 8 slots
        if act.type != "type":
            slots = v_char[5:].reshape(MAX_TEXT_LEN, -1)
            assert np.allclose(slots[:, 0], 1.0)
        dec_char = decode_action_vector(v_char, text_head="char")
        assert dec_char.type == act.type and dec_char.text == act.text
        if act.type == "click":
            assert abs(dec_char.x - act.x) < 1e-5 and abs(dec_char.y - act.y) < 1e-5

        v_vocab = encode_action_vector(act, text_head="vocab")
        assert v_vocab.shape == (ACTION_DIM_VOCAB,)
        if act.text != "zebra":
            dec_vocab = decode_action_vector(v_vocab, text_head="vocab")
            assert dec_vocab.type == act.type and dec_vocab.text == act.text


def test_minesweeper_solver_and_mine_explosion() -> None:
    rng = random.Random(1234)
    for rows, mines, deduce in [(5, 4, False), (5, 5, True), (6, 6, False)]:
        board = generate_solvable_board(
            rng=rng,
            rows=rows,
            cols=cols if (cols := rows) else rows,
            num_mines=mines,
            target_hidden_safe=3,
            board_bbox=(0.15, 0.25, 0.85, 0.85),
            require_multimodal=True,
            deduce_mode=deduce,
        )
        safe = find_deducible_safe_cells(board, allow_subset=deduce)
        assert len(safe) >= 1
        # Verify clicking an actual mine transitions to 'lost'
        mine_pos = next((r, c) for r in range(rows) for c in range(rows) if board.mines[r][c] and not board.flagged[r][c]) if deduce else None
        if mine_pos is not None:
            lost_b, outcome = reveal_cell(board, *mine_pos)
            assert outcome == "mine_hit" and lost_b.status == "lost"

        # Play to victory using safe clicks
        cur = board
        steps = 0
        while cur.status == "playing" and steps < 10:
            s = find_deducible_safe_cells(cur, allow_subset=deduce)
            assert s
            cur, outcome = reveal_cell(cur, *s[0])
            assert outcome in ("revealed", "won")
            steps += 1
        assert cur.status == "won"


def test_simulator_semantics_and_edge_cases() -> None:
    # Unfocused TYPE should produce unfocused_type event and not change text
    ep = generate_episode("edge_0", "train", "in_dist", seed=42, task_family="dialog_workflow")
    st = ep.initial_state
    # Force all inputs unfocused
    for w in st.widgets:
        if w.kind == "text_input":
            w.focused = False
    st2, info = step_state(st, ep.goal, Action(type="type", text=ep.goal.target_text))
    assert info.event == "unfocused_type"
    assert not info.goal_satisfied

    # Clicking submit BEFORE typing should NOT satisfy dialog_workflow goal
    sub = st.get_widget(ep.goal.submit_widget_id)
    assert sub is not None
    cx = 0.5 * (sub.bbox[0] + sub.bbox[2])
    cy = 0.5 * (sub.bbox[1] + sub.bbox[3])
    st3, info3 = step_state(st, ep.goal, Action(type="click", x=cx, y=cy))
    assert not info3.goal_satisfied
    assert ep.goal.submit_widget_id not in st3.clicked_widgets

    # Now complete with oracle and verify exact completion
    rng = random.Random(7)
    cur = st
    for _ in range(ep.optimal_steps + 1):
        va = get_valid_actions(cur, ep.goal)
        act = sample_action_from_valid(rng, va[0])
        cur, inf = step_state(cur, ep.goal, act)
        if inf.terminated:
            assert inf.goal_satisfied
            break
    assert is_goal_satisfied(cur, ep.goal)


def test_renderer_and_overlay_all_themes_and_sizes() -> None:
    for idx, theme in enumerate(ALL_THEMES):
        font = ALL_FONTS[idx % len(ALL_FONTS)]
        fam = TASK_FAMILIES[idx % len(TASK_FAMILIES)]
        ep = generate_episode(f"vis_{idx}", "train", "in_dist", seed=500 + idx, task_family=fam)
        ep.initial_state.theme = theme
        ep.initial_state.font = font
        img = render_state(ep.initial_state, size=384)
        assert img.mode == "RGB" and img.size == (384, 384)

        valids = get_valid_actions(ep.initial_state, ep.goal)
        act = sample_action_from_valid(random.Random(idx), valids[0])
        ov384 = render_action_overlay(img, ep.instruction, act, valid_actions=valids, extra_particles=[act])
        assert ov384.size == (384, 384)

        ov256 = render_action_overlay(img, ep.instruction, act, valid_actions=valids, output_size=256)
        assert ov256.size == (256, 256)
        arr = pil_to_hypergan_tensor(ov256)
        assert arr.shape == (3, 256, 256)
        assert arr.min() >= -1.001 and arr.max() <= 1.001


def test_smoke_build_integrity_loader_and_eval(tmp_path: Path) -> None:
    root = tmp_path / "mineos_smoke"
    cfg = DatasetBuildConfig(
        root_dir=root,
        image_size=384,
        train_episodes=40,
        val_episodes=15,
        test_in_dist_episodes=12,
        test_ood_visual_episodes=8,
        test_ood_text_episodes=5,
        workers=2,
        generate_previews=True,
    )
    manifest = build_dataset(cfg)
    assert manifest["splits"]["train"]["episodes"] == 40
    assert manifest["splits"]["val"]["episodes"] == 15
    assert manifest["splits"]["test_holdout"]["episodes"] == 25
    assert len(manifest["previews"]) == 5

    # Full image + zero-leakage integrity verification
    audit = verify_dataset_integrity(root, check_all_images=True)
    assert audit["cross_split_leakage"] == 0
    assert audit["images_checked"] == audit["unique_images"]

    # PyTorch Step Dataset & DataLoader (char & vocab heads, with and without images)
    ds_train = MineOSStepDataset(root, split="train", text_head="char", load_images=True)
    assert len(ds_train) == manifest["splits"]["train"]["steps"]
    assert "step_file_sha256" in ds_train.resume_identity()
    batch = next(iter(DataLoader(ds_train, batch_size=8, shuffle=True)))
    assert batch["image"].shape == (8, 3, 384, 384)
    assert batch["action_vec"].shape == (8, ACTION_DIM_CHAR)
    assert batch["text_char_ids"].shape == (8, MAX_TEXT_LEN)

    ds_vocab_noimg = MineOSStepDataset(root, split="val", text_head="vocab", load_images=False)
    sample = ds_vocab_noimg[0]
    assert "image" not in sample
    assert sample["action_vec"].shape == (ACTION_DIM_VOCAB,)

    # Offline evaluation: Oracle K=16 vs Unimodal Centroid Collapse vs Random
    ds_test = MineOSStepDataset(root, split="test_holdout", include_alt_modes=False, load_images=False)
    oracle = StatefulOraclePolicy(seed=11)
    oracle_preds = []
    oracle_parts = []
    valids_all = []
    for rec in ds_test.rows:
        vs = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
        valids_all.append(vs)
        parts = oracle.act_on_valids(vs, n_particles=16)
        oracle_preds.append(parts[0])
        oracle_parts.append(parts)

    res_oracle = evaluate_offline_predictions(ds_test, oracle_preds, particles_list=oracle_parts)
    assert res_oracle["overall"]["exact_step_match"] == 1.0
    assert res_oracle["overall"]["precision_at_k"] == 1.0
    assert res_oracle["overall"]["discrete_mode_coverage"] == 1.0
    assert res_oracle["overall"].get("offline_mine_hit_rate", 0.0) == 0.0
    assert res_oracle["overall"]["within_bbox_spatial_std"] > 0.0

    # Unimodal centroid mean-predictor should lose precision on multimodal clicks!
    centroid_preds = make_unimodal_centroid_predictions(valids_all)
    res_centroid = evaluate_offline_predictions(ds_test, centroid_preds)
    assert res_centroid["overall"]["click_in_bbox"] < 1.0

    # Offline policy callback evaluation with RandomPolicy
    res_rand_off = evaluate_offline(ds_test, RandomPolicy(seed=0), n_particles=4, max_steps=15)
    assert 0.0 <= res_rand_off["overall"]["exact_step_match"] <= 1.0

    # Closed-loop rollout: Oracle reaches 100% strict completion; Random runs cleanly & saves filmstrips
    eps_test = MineOSEpisodeDataset(root, split="test_holdout")
    assert len(eps_test) == 25
    oracle_cl = run_oracle_closed_loop(eps_test, seed=99)
    assert oracle_cl["overall"]["strict_completion_rate"] == 1.0

    film_dir = tmp_path / "filmstrips"
    rand_cl = evaluate_closed_loop(
        eps_test.episodes[:8],
        RandomPolicy(seed=3),
        n_particles=4,
        save_filmstrips_dir=film_dir,
        max_filmstrips=4,
    )
    assert rand_cl["overall"]["episodes"] == 8
    assert len(rand_cl["filmstrips"]) >= 1
    assert Path(rand_cl["filmstrips"][0]).is_file()

    # Negative integrity check: tampering with steps JSONL must fail SHA-256 verification
    step_file = root / "steps" / "val.jsonl"
    step_file.write_text(step_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        verify_dataset_integrity(root)


def test_closed_loop_failure_taxonomy_missed_bbox_vs_wrong_widget() -> None:
    eps = [
        generate_episode(f"tax_{i}", "val", "in_dist", seed=9000 + i, task_family="dialog_workflow")
        for i in range(6)
    ]

    # Clicking empty background corner must classify as 'missed_bbox', NOT 'wrong_widget'
    bg_policy = lambda img, instr, n_particles=1: [Action(type="click", x=0.001, y=0.001)]
    res_bg = evaluate_closed_loop(eps, bg_policy, n_particles=1)
    assert res_bg["overall"]["failure_taxonomy"] == {"missed_bbox": 6}

    # Clicking a real distractor widget (the title-bar close X button on dialog_workflow) must classify as 'wrong_widget'
    def wrong_widget_policy(ep_idx_holder):
        def _fn(img, instr, n_particles=1):
            ep = eps[ep_idx_holder[0]]
            close_btn = ep.initial_state.get_widget("btn_close_x")
            assert close_btn is not None
            cx = 0.5 * (close_btn.bbox[0] + close_btn.bbox[2])
            cy = 0.5 * (close_btn.bbox[1] + close_btn.bbox[3])
            return [Action(type="click", x=cx, y=cy)]

        return _fn

    res_ww = evaluate_closed_loop([eps[0]], wrong_widget_policy([0]), n_particles=1)
    assert res_ww["overall"]["failure_taxonomy"] == {"wrong_widget": 1}

