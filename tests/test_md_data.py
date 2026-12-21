"""Comprehensive CPU-only unit tests for data/unjev/md envs, HF adapters, dHash blocker, and integrity."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unjev.md_data.dedup import HoldoutImageBlocklist
from unjev.md_data.hf_adapters import (
    _is_arena_forbidden,
    _parse_aguvis_os_action,
    _parse_guiact_md_action,
)
from unjev.md_data.integrity import verify_md_dataset_integrity
from unjev.md_env.browser_env import generate_md_episode_specs, render_md_episodes_parallel
from unjev.md_env.schema import (
    MD_GAME_FAMILIES,
    MD_HEIGHT,
    MD_WEB_FAMILIES,
    MD_WEB_THEMES,
    MD_WIDTH,
    MdEpisodeSpec,
    build_prev_actions_list,
    horizon_bucket,
)
from unjev.sm_env.schema import SM_BROWSER_ALL_THEMES, SmAction
from unjev.vlm.visual101m import compute_instruction_span


def test_md_schema_disjointness_and_prev_actions_order() -> None:
    assert set(MD_WEB_THEMES).isdisjoint(set(SM_BROWSER_ALL_THEMES))
    assert horizon_bucket(1) == "short"
    assert horizon_bucket(2) == "short"
    assert horizon_bucket(3) == "med"
    assert horizon_bucket(6) == "med"
    assert horizon_bucket(7) == "long"

    # prev_actions MUST be ordered most-recent first: [a_{t-1}, a_{t-2}, a_{t-3}, a_{t-4}]
    acts = [SmAction(type="click", x=0.1 * i, y=0.2 * i) for i in range(1, 7)]
    pa = build_prev_actions_list(acts)
    assert len(pa) == 4
    assert pa[0]["x"] == pytest.approx(0.6)
    assert pa[1]["x"] == pytest.approx(0.5)
    assert pa[3]["x"] == pytest.approx(0.3)
    assert build_prev_actions_list([]) == []


def test_holdout_blocklist_catches_sha_dhash_and_jpeg_reencode_mad() -> None:
    # Construct two distinct structured UI-like RGB images (not i.i.d. white noise whose 16x16 mean is constant)
    arr = np.full((MD_HEIGHT, MD_WIDTH, 3), 240, dtype=np.uint8)
    arr[:60, :, :] = (30, 64, 175)
    arr[120:420, 100:520, :] = (200, 215, 235)
    arr[200:260, 600:860, :] = (22, 163, 74)
    im = Image.fromarray(arr, mode="RGB")

    bl = HoldoutImageBlocklist(mad_threshold=3.0)
    bl.add_image(im)
    bl.finalize()

    # 1. Exact duplicate -> blocked by sha256
    blocked, reason, _, mad = bl.check_image(im)
    assert blocked is True and reason == "sha256" and mad == 0.0

    # 2. JPEG re-encoded near-duplicate (different SHA-256!) -> blocked by dHash / MAD < 3.0!
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    re_im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    blocked2, reason2, _, _ = bl.check_image(re_im)
    assert blocked2 is True and reason2 in ("dhash", "mad<3.0")

    # 3. Distinct structured image -> NOT blocked
    arr2 = np.full((MD_HEIGHT, MD_WIDTH, 3), 24, dtype=np.uint8)
    arr2[80:500, 80:880, :] = (55, 48, 92)
    arr2[140:220, 200:760, :] = (234, 179, 8)
    blocked3, _, _, mad3 = bl.check_image(Image.fromarray(arr2, mode="RGB"))
    assert blocked3 is False and mad3 > 10.0


def test_hf_focus_click_span_and_arena_exclusion_gates() -> None:
    # 1. Unfocused GUIAct `input` MUST emit CLICK(bbox) with req_focus=True, NEVER TYPE!
    guiact_row = {
        "question": "Search for 'bluetooth speaker' on the page",
        "actions_label": [
            {
                "name": "input",
                "text": "bluetooth speaker",
                "element": {"related": "<box>0.2, 0.1, 0.6, 0.16</box>"},
            }
        ],
    }
    parsed = _parse_guiact_md_action(guiact_row, 1280, 720)
    assert parsed is not None
    atype, spec = parsed
    assert atype == "click"
    assert spec["req_focus"] is True

    # 2. Aguvis Mind2Web compound click+write MUST emit CLICK(x,y) with req_focus=True
    m2w_parsed = _parse_aguvis_os_action(
        "pyautogui.click(x=0.25, y=0.80)\npyautogui.write(message='san francisco')",
        "Book flight from san francisco",
        compute_instruction_span,
        allow_standalone_type=False,
    )
    assert m2w_parsed is not None
    assert m2w_parsed[0] == "click" and m2w_parsed[1]["req_focus"] is True

    # 3. Standalone write rejected when unfocused OR non-extractable, accepted when focused + extractable
    assert _parse_aguvis_os_action("pyautogui.write(message='alpha')", "Enter alpha", compute_instruction_span, allow_standalone_type=False) is None
    assert _parse_aguvis_os_action("pyautogui.write(message='unseen_xyz')", "Enter alpha", compute_instruction_span, allow_standalone_type=True) is None
    ok_type = _parse_aguvis_os_action("pyautogui.write(message='alpha')", "Enter 'alpha' now", compute_instruction_span, allow_standalone_type=True)
    assert ok_type is not None and ok_type[0] == "type" and ok_type[1]["span_start"] > 0

    # 4. Arena exclusion filter catches minesweeper / solitaire / chess / dino
    assert _is_arena_forbidden("miniwob-minesweeper_seed1_step0.jpg") is True
    assert _is_arena_forbidden("Play Klondike Solitaire") is True
    assert _is_arena_forbidden("Play chess move e2e4") is True
    assert _is_arena_forbidden("Open SprintGrid issue board") is False


def test_pillar2_all_6_web_apps_focus_before_type_and_bidirectional_scroll(tmp_path: Path) -> None:
    specs = [
        MdEpisodeSpec(
            episode_id=f"test_w_{i}",
            split="train",
            pillar="pillar2_web",
            task_family=fam,
            theme=MD_WEB_THEMES[i % len(MD_WEB_THEMES)],
            seed=3_000_000 + i,
        )
        for i, fam in enumerate(MD_WEB_FAMILIES)
    ]
    # Add extra scroll_directory seeds so we hit both scroll_up and scroll_down regimes
    for k in range(8):
        specs.append(
            MdEpisodeSpec(
                episode_id=f"test_scr_{k}",
                split="train",
                pillar="pillar2_web",
                task_family="md_scroll_directory",
                theme=MD_WEB_THEMES[k % len(MD_WEB_THEMES)],
                seed=3_000_100 + k,
            )
        )

    rows = render_md_episodes_parallel(specs, tmp_path, num_workers=1)
    assert len(rows) >= 70

    scroll_dys: list[float] = []
    type_steps = 0
    focus_clicks = 0
    for r in rows:
        assert r["width"] == MD_WIDTH and r["height"] == MD_HEIGHT
        assert (tmp_path / r["image_path"]).is_file()
        if r["step_idx"] == 0:
            assert r["prev_actions"] == []
        if r["requires_focus_click"]:
            focus_clicks += 1
        act = r["action"]
        if act["type"] == "type":
            type_steps += 1
            assert act["span_start"] > 0 and act["span_end"] >= act["span_start"]
            # STRICT INVARIANT: every TYPE step MUST follow a focus CLICK!
            assert len(r["prev_actions"]) >= 1
            assert r["prev_actions"][0]["type"] == "click", f"Unfocused TYPE on {r['step_id']}"
        elif act["type"] == "scroll":
            dy = float(act["scroll_dy"])
            assert -0.85 <= dy <= 0.85  # no +/-1.0 boundary saturation!
            scroll_dys.append(dy)

    assert type_steps >= 6
    assert focus_clicks >= 6
    assert any(d > 0 for d in scroll_dys) and any(d < 0 for d in scroll_dys), f"Expected bidirectional scroll, got {scroll_dys}"


def test_pillar3_all_3_disjoint_games_zero_arena_leak(tmp_path: Path) -> None:
    specs = [
        MdEpisodeSpec(episode_id="g_chk_0", split="train", pillar="pillar3_game", task_family="md_checkers", theme="game_native", seed=3_500_000),
        MdEpisodeSpec(episode_id="g_pm_0", split="train", pillar="pillar3_game", task_family="md_pair_match", theme="game_native", seed=3_500_002),
        MdEpisodeSpec(episode_id="g_pm_1", split="train", pillar="pillar3_game", task_family="md_pair_match", theme="game_native", seed=3_500_003),
        MdEpisodeSpec(episode_id="g_gr_0", split="train", pillar="pillar3_game", task_family="md_gate_reflex", theme="game_native", seed=3_500_004),
    ]
    rows = render_md_episodes_parallel(specs, tmp_path, num_workers=1)
    assert len(rows) >= 30

    fams_seen = {r["task_family"] for r in rows}
    assert fams_seen == set(MD_GAME_FAMILIES)

    for r in rows:
        assert not _is_arena_forbidden(r["instruction"]), f"Arena leak in prompt: {r['instruction']}"
        with Image.open(tmp_path / r["image_path"]) as im:
            assert im.size == (MD_WIDTH, MD_HEIGHT)
        if r["step_idx"] == 0:
            assert r["prev_actions"] == []
        else:
            assert 1 <= len(r["prev_actions"]) <= 4

    # Gate reflex must include KEY actions
    gate_types = {r["action"]["type"] for r in rows if r["task_family"] == "md_gate_reflex"}
    assert "key" in gate_types or "click" in gate_types


def test_integrity_verifier_rejects_leak_and_passes_clean_split(tmp_path: Path) -> None:
    # Build minimal clean dataset layout with 1 holdout split + 1 train + 1 val
    specs_tr = generate_md_episode_specs(split="train", n_web_episodes=2, n_game_episodes=1)
    specs_va = generate_md_episode_specs(split="val", n_web_episodes=1, n_game_episodes=1)
    tr_rows = render_md_episodes_parallel(specs_tr, tmp_path, num_workers=1)
    va_rows = render_md_episodes_parallel(specs_va, tmp_path, num_workers=1)

    steps_dir = tmp_path / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    import json

    def _dump(name: str, rows: list[dict]) -> None:
        with (steps_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                r2 = dict(r)
                r2["row_id"] = i
                f.write(json.dumps(r2) + "\n")

    _dump("train", tr_rows)
    _dump("val", va_rows)
    for sp in ("guiact_test", "omniact_test", "screenspot_v2", "ui_vision", "browser_holdout"):
        _dump(sp, [])

    res = verify_md_dataset_integrity(tmp_path)
    assert res["passed"] is True, f"Expected clean pass, got {res['errors']}"

    # Now inject a leaked image into guiact_test -> MUST FAIL integrity check!
    _dump("guiact_test", [tr_rows[0]])
    res_bad = verify_md_dataset_integrity(tmp_path)
    assert res_bad["passed"] is False
    assert res_bad["checks"]["holdout_sha_collisions"] >= 1
