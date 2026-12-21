"""Comprehensive CPU-only tests for all 4 Playwright 960x576 Arena envs + 1280x720 MP4 video renderer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from unjev.arena.envs import (
    ArenaBrowserHost,
    DinoRunnerEnv,
    MinesweeperFullEnv,
    SolitaireEnv,
    UnseenWebEnv,
    make_env,
)
from unjev.arena.types import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    ArenaAction,
    ArenaEnv,
    ArenaEpisodeResult,
    ArenaStepRecord,
    VideoRenderConfig,
)
from unjev.arena.video import render_episode_video, render_suite_reel


@pytest.fixture(scope="module")
def shared_browser():
    host = ArenaBrowserHost(ARENA_WIDTH, ARENA_HEIGHT).start()
    yield host
    host.close()


def _run_oracle(env: ArenaEnv, seed: int, max_steps: int | None = None) -> ArenaEpisodeResult:
    obs = env.reset(seed=seed)
    assert obs.image_rgb.shape == (ARENA_HEIGHT, ARENA_WIDTH, 3)
    assert obs.image_rgb.dtype == np.uint8
    assert obs.instruction.strip()

    steps: list[ArenaStepRecord] = []
    limit = max_steps or env.max_steps
    done = False
    reason = ""
    for i in range(limit):
        act = env.oracle_action()  # type: ignore[attr-defined]
        # Attach synthetic 16-particle cloud on clicks to exercise video overlay path too
        if act.type == "click":
            act.particle_xy = [
                (float(np.clip(act.x + 0.01 * ((k % 4) - 1.5), 0.0, 1.0)),
                 float(np.clip(act.y + 0.01 * ((k // 4) - 1.5), 0.0, 1.0)))
                for k in range(16)
            ]
        next_obs, done, info = env.step(act)
        steps.append(
            ArenaStepRecord(
                step_idx=i,
                frame_rgb=obs.image_rgb,
                action=act,
                instruction=obs.instruction,
                legal=bool(info.get("legal", True)),
                hit=bool(info.get("hit", False)),
                badge=str(info.get("badge", "")),
                hud_stats=dict(info.get("hud_stats") or {}),
                done=done,
                info=info,
                after_frame_rgb=next_obs.image_rgb,
            )
        )
        obs = next_obs
        reason = str(info.get("termination_reason", ""))
        if done:
            break

    metrics = env.episode_metrics()
    return ArenaEpisodeResult(
        suite=env.suite_name,
        episode_id=f"{env.suite_name}_s{seed}",
        seed=seed,
        success=bool(metrics.get("success", False)),
        num_steps=len(steps),
        metrics=metrics,
        termination_reason=reason,
        steps=steps,
        final_frame_rgb=obs.image_rgb,
    )


def test_minesweeper_full_oracle_and_mine_hit(shared_browser: ArenaBrowserHost) -> None:
    env = make_env("minesweeper", browser=shared_browser)
    assert isinstance(env, ArenaEnv)

    # Seed 0 (5x5) and Seed 1 (6x6) must both be 100% solvable start-to-finish
    for seed in (0, 1):
        res = _run_oracle(env, seed=seed)
        assert res.success is True, f"Minesweeper seed={seed} failed: {res.metrics}"
        assert res.metrics["won"] is True
        assert res.metrics["mine_hit"] is False
        assert res.metrics["cells_cleared_pct"] == pytest.approx(100.0)
        assert res.num_steps >= 2

    # Determinism check
    o1 = env.reset(seed=2)
    o2 = env.reset(seed=2)
    assert np.array_equal(o1.image_rgb, o2.image_rgb)

    # Deliberately click a mine cell -> immediate loss
    assert env._board is not None
    mine_rc = next(
        (r, c)
        for r in range(env._board.rows)
        for c in range(env._board.cols)
        if env._board.mines[r][c] and not env._board.flagged[r][c]
    )
    pt = shared_browser.get_element_center_norm(f"cell_{mine_rc[0]}_{mine_rc[1]}")
    assert pt is not None
    _, done, info = env.step(ArenaAction(type="click", x=pt[0], y=pt[1]))
    assert done is True
    assert info["termination_reason"] == "mine_hit"
    m = env.episode_metrics()
    assert m["mine_hit"] is True and m["won"] is False


def test_solitaire_oracle_and_stuck_loop(shared_browser: ArenaBrowserHost) -> None:
    env = make_env("solitaire", max_steps=18, browser=shared_browser)
    assert isinstance(env, ArenaEnv)

    res = _run_oracle(env, seed=0, max_steps=18)
    assert res.metrics["legal_click_rate"] >= 0.85
    assert res.metrics["cards_moved"] >= 1 or res.metrics["stock_draws"] >= 1
    assert res.metrics["foundation_cards"] >= 1
    assert res.metrics["valid_move_rate"] > 0.0

    # Stuck loop diagnostic on repeated off-card click
    env.reset(seed=0)
    for _ in range(4):
        env.step(ArenaAction(type="click", x=0.01, y=0.01))
    m = env.episode_metrics()
    assert m["stuck_loop_rate"] > 0.0
    assert m["legal_click_rate"] == 0.0


def test_dino_runner_oracle_collision_and_click_jump(shared_browser: ArenaBrowserHost) -> None:
    env = make_env("dino", max_steps=32, browser=shared_browser)
    assert isinstance(env, ArenaEnv)

    # Oracle clears obstacles cleanly via KEY(enter)
    res = _run_oracle(env, seed=0, max_steps=32)
    assert res.success is True, f"Dino oracle failed: {res.metrics}"
    assert res.metrics["collided"] is False
    assert res.metrics["obstacles_cleared"] >= 2
    assert res.metrics["jump_key_rate"] > 0.0
    assert res.metrics["score"] >= 500

    # Passive runner (never jumps) must collide deterministically
    env.reset(seed=0)
    done = False
    for _ in range(25):
        _, done, _ = env.step(ArenaAction(type="scroll", scroll_dy=0.2))
        if done:
            break
    assert done is True
    assert env.episode_metrics()["collided"] is True
    assert env.episode_metrics()["won"] is False

    # Clicking the visible JUMP button triggers jump_click_rate > 0
    env.reset(seed=0)
    pt = shared_browser.get_element_center_norm("btn_jump")
    assert pt is not None
    _, _, info = env.step(ArenaAction(type="click", x=pt[0], y=pt[1]))
    assert info["legal"] is True
    assert env.episode_metrics()["jump_click_rate"] > 0.0


def test_unseen_web_full_checkout_and_video_render(
    shared_browser: ArenaBrowserHost, tmp_path: Path
) -> None:
    env = make_env("unseen_web", max_steps=16, browser=shared_browser)
    assert isinstance(env, ArenaEnv)

    eps: list[ArenaEpisodeResult] = []
    for seed in (0, 1):
        res = _run_oracle(env, seed=seed)
        assert res.success is True, f"UnseenWeb seed={seed} failed: {res.metrics}"
        assert res.metrics["goal_complete"] is True
        assert res.metrics["strict_complete"] is True
        assert res.metrics["milestones_completed"] == 6
        eps.append(res)

    # Premature DONE fails cleanly
    env.reset(seed=2)
    _, done, info = env.step(ArenaAction(type="done"))
    assert done is True
    assert info["termination_reason"] == "premature_done"
    assert env.episode_metrics()["strict_complete"] is False

    # Render single episode MP4 + suite reel MP4 and verify with ffprobe
    cfg = VideoRenderConfig(
        width=1280,
        height=720,
        fps=12,
        step_duration_sec=0.25,
        title_sec=0.5,
        summary_sec=0.5,
        show_particles=True,
        model_label="oracle-test",
    )
    ep_mp4 = render_episode_video(eps[0], tmp_path / "unseen_ep0.mp4", config=cfg)
    reel_mp4 = render_suite_reel(
        eps,
        tmp_path / "unseen_reel.mp4",
        title="Unseen Web Test Reel",
        summary_lines=["Strict Complete: 2/2 (100%)", "Milestones: 6/6"],
        config=cfg,
    )
    for mp4 in (ep_mp4, reel_mp4):
        assert mp4.is_file() and mp4.stat().st_size > 10_000
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(mp4),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        info_j = json.loads(probe.stdout)
        st = info_j["streams"][0]
        assert st["codec_name"] == "h264"
        assert int(st["width"]) == 1280
        assert int(st["height"]) == 720
        assert st["pix_fmt"] == "yuv420p"
        assert float(info_j["format"]["duration"]) > 1.0
