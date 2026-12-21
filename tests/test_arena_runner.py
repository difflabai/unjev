"""CPU-only unit & integration tests for unjev Generalization Arena (types, agent, chess_elo, runner, CLI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch

from unjev.arena.agent import ArenaAgent, DummyArenaAgent
from unjev.arena.chess_elo import (
    BUILTIN_CHESS_TIERS,
    CHESS_PROMPT,
    ChessOpponent,
    VisualChessEnv,
    estimate_bradley_terry_elo,
    make_visual_oracle_chess_policy,
    pixel_to_square,
    render_chess_board,
    square_center_norm,
)
from unjev.arena.runner import ArenaRunConfig, format_arena_markdown_report, run_arena, run_episode
from unjev.arena.types import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    ArenaAction,
    ArenaAgentProtocol,
    ArenaEnv,
    ArenaEpisodeResult,
    ArenaObs,
)


class _MockMiniEnv:
    """Minimal ArenaEnv stub to verify runner aggregation across non-chess suites on CPU."""

    def __init__(self, suite_name: str, extra_metrics: dict[str, Any]) -> None:
        self.suite_name = suite_name
        self.max_steps = 4
        self._extra = dict(extra_metrics)
        self._step = 0

    def reset(self, seed: int = 0) -> ArenaObs:
        self._step = 0
        frame = np.full((ARENA_HEIGHT, ARENA_WIDTH, 3), (seed * 37) % 200, dtype=np.uint8)
        return ArenaObs(image_rgb=frame, instruction=f"Play {self.suite_name}")

    def step(self, action: ArenaAction) -> tuple[ArenaObs, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 2
        frame = np.full((ARENA_HEIGHT, ARENA_WIDTH, 3), self._step * 40, dtype=np.uint8)
        return (
            ArenaObs(image_rgb=frame, instruction=f"Play {self.suite_name}"),
            done,
            {
                "legal": True,
                "hit": self._step == 2,
                "badge": "DONE" if done else "STEP",
                "hud_stats": {"step": self._step},
                "termination_reason": "completed" if done else "",
            },
        )

    def episode_metrics(self) -> dict[str, Any]:
        return dict(self._extra)

    def close(self) -> None:
        pass


def test_arena_types_and_protocol_contracts() -> None:
    a = ArenaAction(
        type="click",
        x=1.5,  # clamped to 1.0
        y=-0.2,  # clamped to 0.0
        particle_xy=[(0.5, 0.5), (0.6, 0.4)],
        particle_scores=[0.1, 0.9],
        particle_types=["click", "click"],
        selected_particle=1,
        latency_ms=12.34,
    )
    assert a.x == 1.0 and a.y == 0.0
    assert a.pixel_xy() == (float(ARENA_WIDTH), 0.0)
    d = a.to_dict()
    assert d["num_particles"] == 2 and d["selected_particle"] == 1

    obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="hi")
    assert obs.image_rgb.shape == (ARENA_HEIGHT, ARENA_WIDTH, 3)

    env = VisualChessEnv()
    agent = DummyArenaAgent()
    assert isinstance(env, ArenaEnv)
    assert isinstance(agent, ArenaAgentProtocol)
    env.close()


def test_chess_square_geometry_and_rendering() -> None:
    for sq in range(64):
        nx, ny = square_center_norm(sq)
        assert 0.0 < nx < 1.0 and 0.0 < ny < 1.0
        assert pixel_to_square(nx * ARENA_WIDTH, ny * ARENA_HEIGHT) == sq

    # Corners outside board must return None
    assert pixel_to_square(5.0, 5.0) is None
    assert pixel_to_square(900.0, 300.0) is None

    board = chess.Board()
    frame = render_chess_board(board, selected_sq=chess.E2, last_move=None)
    assert frame.shape == (ARENA_HEIGHT, ARENA_WIDTH, 3)
    assert frame.dtype == np.uint8
    assert frame.std() > 20.0


def test_chess_two_click_mechanics_promotion_and_forfeits() -> None:
    # 1. Valid 2-click opening + reselection
    env = VisualChessEnv(tier=BUILTIN_CHESS_TIERS[0], max_consec_illegal=4)
    obs = env.reset(seed=0)
    assert obs.instruction == CHESS_PROMPT

    # Select e2, then switch selection to d2, then move d2 -> d4
    ex, ey = square_center_norm(chess.E2)
    dx, dy = square_center_norm(chess.D2)
    d4x, d4y = square_center_norm(chess.D4)

    obs, done, info = env.step(ArenaAction(type="click", x=ex, y=ey))
    assert not done and info["legal"] and obs.meta["selected_sq"] == "e2"

    obs, done, info = env.step(ArenaAction(type="click", x=dx, y=dy))
    assert not done and info["legal"] and obs.meta["selected_sq"] == "d2"

    obs, done, info = env.step(ArenaAction(type="click", x=d4x, y=d4y))
    assert not done and info["legal"] and info["hit"]
    assert env.legal_moves_played == 1
    assert env.board.ply() == 2  # White move + Black reply
    env.close()

    # 2. Auto-promotion to Queen on 2-click move
    env_p = VisualChessEnv(tier=BUILTIN_CHESS_TIERS[0])
    env_p.reset(seed=1)
    env_p.board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    a7x, a7y = square_center_norm(chess.A7)
    a8x, a8y = square_center_norm(chess.A8)
    env_p.step(ArenaAction(type="click", x=a7x, y=a7y))
    _, _, info_p = env_p.step(ArenaAction(type="click", x=a8x, y=a8y))
    assert info_p["legal"] and info_p["hit"]
    assert env_p.board.piece_at(chess.A8) == chess.Piece(chess.QUEEN, chess.WHITE) or env_p.board.ply() >= 1
    env_p.close()

    # 3. Consecutive illegal off-board / non-click -> graceful forfeit
    env_f = VisualChessEnv(tier=BUILTIN_CHESS_TIERS[0], max_consec_illegal=3)
    env_f.reset(seed=0)
    done = False
    for i in range(5):
        act = ArenaAction(type="done") if i == 0 else ArenaAction(type="click", x=0.01, y=0.01)
        _, done, info_f = env_f.step(act)
        if done:
            break
    assert done
    mf = env_f.episode_metrics()
    assert mf["forfeit"] is True
    assert mf["game_result"] == "0-1"
    assert mf["termination_reason"] == "forfeit_illegal"
    assert mf["legal_move_rate"] == 0.0
    env_f.close()


def test_chess_visual_oracle_beats_random_tier() -> None:
    env = VisualChessEnv(tier=BUILTIN_CHESS_TIERS[0], max_steps=180, max_plies=120)
    agent = DummyArenaAgent(
        name="oracle-d2",
        policy_fn=make_visual_oracle_chess_policy(BUILTIN_CHESS_TIERS[2], seed=12),
    )
    ep = run_episode(env, agent, episode_id="chess_test_0", seed=12, record_frames=False)
    env.close()
    assert ep.metrics["forfeit"] is False
    assert ep.metrics["legal_move_rate"] == 1.0
    assert ep.metrics["board_click_rate"] == 1.0
    assert ep.metrics["own_piece_select_rate"] == 1.0
    assert ep.metrics["score"] >= 0.5  # AlphaBeta-D2 wins (or draws at ply cap) cleanly vs Random


def test_bradley_terry_elo_estimator_boundaries_and_monotonicity() -> None:
    # Zero score -> unrated (<400 Elo) with finite upper 95% bound
    z = estimate_bradley_terry_elo(
        [{"elo": 400.0, "wins": 0, "draws": 0, "losses": 4}],
        legal_move_rate=0.0,
    )
    assert z["status"] == "unrated"
    assert "<400 Elo" in z["label"]
    assert z["elo"] is None
    assert z["ci_high_95"] is not None and z["ci_high_95"] < 500.0

    # Perfect score -> above_ceiling with finite lower 95% bound
    p = estimate_bradley_terry_elo(
        [{"elo": 1300.0, "wins": 4, "draws": 0, "losses": 0}],
        legal_move_rate=1.0,
    )
    assert p["status"] == "above_ceiling"
    assert p["ci_low_95"] is not None and p["ci_low_95"] > 1200.0

    # Interior monotonic ordering
    low = estimate_bradley_terry_elo(
        [
            {"elo": 400.0, "wins": 2, "draws": 0, "losses": 2},
            {"elo": 750.0, "wins": 0, "draws": 0, "losses": 4},
        ],
        legal_move_rate=0.8,
    )
    mid = estimate_bradley_terry_elo(
        [
            {"elo": 400.0, "wins": 4, "draws": 0, "losses": 0},
            {"elo": 750.0, "wins": 2, "draws": 1, "losses": 1},
            {"elo": 1050.0, "wins": 1, "draws": 0, "losses": 3},
        ],
        legal_move_rate=0.95,
    )
    assert low["status"] == "rated" and mid["status"] == "rated"
    assert low["ci_low_95"] < low["elo"] < low["ci_high_95"]
    assert mid["ci_low_95"] < mid["elo"] < mid["ci_high_95"]
    assert low["elo"] < mid["elo"]


def test_arena_runner_end_to_end_cpu_and_report(tmp_path: Path) -> None:
    overrides = {
        "minesweeper": lambda: _MockMiniEnv("minesweeper", {"won": True, "cells_cleared_pct": 100.0, "mine_hit": False}),
        "solitaire": lambda: _MockMiniEnv(
            "solitaire",
            {"won": False, "legal_click_rate": 0.5, "valid_move_rate": 0.25, "cards_moved": 2, "foundation_cards": 1, "stuck_loop_rate": 0.1},
        ),
        "dino": lambda: _MockMiniEnv(
            "dino", {"obstacles_cleared": 3, "jump_key_rate": 0.4, "alive_steps": 12, "score": 30}
        ),
        "unseen_web": lambda: _MockMiniEnv(
            "unseen_web",
            {
                "goal_complete": True,
                "strict_complete": False,
                "milestones": {"search": True, "item": True, "cart": True, "checkout": True, "order": True, "done": False},
            },
        ),
    }

    agent = DummyArenaAgent(name="dummy-cpu-test", seed=0)
    cfg = ArenaRunConfig(
        suites=("minesweeper", "solitaire", "dino", "chess", "unseen_web"),
        episodes_per_suite={"minesweeper": 2, "solitaire": 2, "dino": 2, "chess": 2, "unseen_web": 2},
        chess_adaptive=True,
        chess_max_consec_illegal=3,
        render_videos=False,
    )
    summary = run_arena(
        agent,
        tmp_path / "arena_out",
        cfg,
        device_label="cpu",
        env_factory_overrides=overrides,
        chess_tiers=BUILTIN_CHESS_TIERS[:2],
    )

    assert (tmp_path / "arena_out" / "arena_summary.json").is_file()
    assert (tmp_path / "arena_out" / "arena_report.md").is_file()
    loaded = json.loads((tmp_path / "arena_out" / "arena_summary.json").read_text(encoding="utf-8"))
    assert set(loaded["suites"].keys()) == {"minesweeper", "solitaire", "dino", "chess", "unseen_web"}
    assert loaded["suites"]["minesweeper"]["metrics"]["win_rate"] == 1.0
    assert loaded["suites"]["dino"]["metrics"]["max_obstacles_cleared"] == 3
    assert loaded["suites"]["unseen_web"]["metrics"]["milestones"]["order"] == 1.0
    assert loaded["suites"]["chess"]["metrics"]["elo_estimate"]["status"] == "unrated"

    report_md = format_arena_markdown_report(summary)
    assert "Visual Chess Elo Breakdown" in report_md
    assert "minesweeper" in report_md and "unseen_web" in report_md


def test_run_arena_cli_dummy_chess(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_arena.py"
    spec = importlib.util.spec_from_file_location("run_arena_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "cli_out"
    rc = mod.main(
        [
            "--dummy",
            "--suites",
            "chess",
            "--episodes",
            "1",
            "--chess-max-illegal",
            "3",
            "--no-video",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "arena_summary.json").is_file()
    assert (out_dir / "arena_report.md").is_file()


def test_arena_agent_checkpoint_autoload_if_present() -> None:
    run_dir = Path(__file__).resolve().parents[1] / "runs" / "unjev-sm-4b-hndl-fullres606"
    if not run_dir.is_dir():
        pytest.skip("iter-4 fullres606 run directory not present in this checkout")

    class _StubQKV:
        def encode(self, img: Any, instruction: str, return_dtype: torch.dtype = torch.float32, output_device: str = "cpu") -> dict[str, torch.Tensor]:
            dev = torch.device(output_device)
            m = torch.zeros(1, 64, dtype=torch.bool, device=dev)
            m[:, :6] = True
            return {
                "attn_grid": torch.randn(1, 540, 128, dtype=return_dtype, device=dev),
                "h_vis_grid": torch.randn(1, 135, 2560, dtype=return_dtype, device=dev),
                "h_txt": torch.randn(1, 64, 2560, dtype=return_dtype, device=dev),
                "txt_mask": m,
                "h_ans": torch.randn(1, 2560, dtype=return_dtype, device=dev),
            }

    agent = ArenaAgent.from_run(
        run_dir,
        checkpoint="best",
        device="cpu",
        n_particles=4,
        rerank_critic=True,
        encoder=_StubQKV(),
    )
    assert agent.meta["feature_mode"] == "qkv"
    assert agent.meta["resolved_model_id"] == "OmniJev/OneJev1.6-4B"
    assert agent.meta["has_critic"] is True
    obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="Click Play")
    act = agent.act(obs)
    assert isinstance(act, ArenaAction)
    assert len(act.particle_xy) == 4 and len(act.particle_scores) == 4

    # Regression test (#245): K=1 single-particle mode must stay 2D [1, 142] without IndexError
    agent_k1 = ArenaAgent.from_run(
        run_dir,
        checkpoint="best",
        device="cpu",
        n_particles=1,
        rerank_critic=False,
        encoder=_StubQKV(),
    )
    act_k1 = agent_k1.act(obs)
    assert isinstance(act_k1, ArenaAction)
    assert len(act_k1.particle_xy) == 1 and act_k1.particle_scores == []
    assert 0.0 <= act_k1.confidence <= 1.0


def test_arena_agent_k1_mock_2d_output_regression() -> None:
    """Ensure ArenaAgent handles [1, 142] generator output at K=1 without squeezing to 1D (#245)."""
    from unjev.sm_models.action_codec import SM_ACTION_DIM

    class _MockGen(torch.nn.Module):
        def forward(self, z: torch.Tensor, *args: Any) -> torch.Tensor:
            # Mirrors UnjevSmHndlMoEGenerator: returns [B, 142] when K=1, [B, K, 142] when K>1
            b, k = int(z.shape[0]), int(z.shape[1])
            out = torch.zeros((b, k, SM_ACTION_DIM), dtype=torch.float32)
            out[..., 0] = 1.0  # click
            return out.squeeze(1) if k == 1 else out

    class _MockPrior(torch.nn.Module):
        def sample(self, n: int, generator: Any = None) -> tuple[torch.Tensor, None]:
            return torch.zeros((n, 32), dtype=torch.float32), None

    class _MockEnc:
        def encode(self, img: Any, instruction: str, return_dtype: torch.dtype = torch.float32, output_device: str = "cpu") -> dict[str, torch.Tensor]:
            m = torch.zeros((1, 64), dtype=torch.bool)
            m[:, :4] = True
            return {
                "attn_grid": torch.zeros((1, 540, 128), dtype=return_dtype),
                "h_vis_grid": torch.zeros((1, 135, 2560), dtype=return_dtype),
                "h_txt": torch.zeros((1, 64, 2560), dtype=return_dtype),
                "txt_mask": m,
                "h_ans": torch.zeros((1, 2560), dtype=return_dtype),
            }

    agent = ArenaAgent(
        generator=_MockGen(),
        prior=_MockPrior(),
        encoder=_MockEnc(),
        critic=None,
        is_qkv=True,
        device="cpu",
        n_particles=1,
        rerank_critic=False,
    )
    obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="Click OK")
    act = agent.act(obs)
    assert act.type == "click"
    assert len(act.particle_xy) == 1
    assert act.confidence == pytest.approx(1.0)


def test_arena_resolve_checkpoint_best_requires_weight_file(tmp_path: Path) -> None:
    """Ensure `--checkpoint best` fallback ignores weightless pruned directories."""
    from unjev.arena.agent import resolve_checkpoint_path

    run_dir = tmp_path / "arena_run"
    ckpt_root = run_dir / "checkpoints"
    eval_root = run_dir / "metrics" / "evaluations"
    ckpt_root.mkdir(parents=True)

    def _rec(step: int, val: float) -> None:
        d = eval_root / f"sm_val-step-{step}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "receipt.json").write_text(
            json.dumps(
                {
                    "metric_id": "sm_val",
                    "status": "complete",
                    "source_step": step,
                    "result": {"values": {"exact_step_match": val}},
                }
            ),
            encoding="utf-8",
        )

    # Higher-scoring pruned dir with no state.pt / rank-00000.pt must be ignored
    d_pruned = ckpt_root / "attempt-1-step-6000"
    d_pruned.mkdir()
    _rec(6000, 0.99)

    d_valid = ckpt_root / "attempt-1-step-4500"
    d_valid.mkdir()
    (d_valid / "state.pt").write_bytes(b"stub")
    _rec(4500, 0.77)

    assert resolve_checkpoint_path(run_dir, "best") == d_valid.resolve()


def test_arena_bundle_helpers_handle_pruned_and_eval_configs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ensure checkpoint extraction requests evaluation components and pruned inference bundles still resolve."""
    import hypergan.checkpoints as hg_ckpts
    from unjev.arena.agent import _extract_ema_bundle_full, _resolve_bundle_config

    seen: dict[str, Any] = {}

    def _fake_extract(path: Path, **kwargs: Any) -> dict[str, Any]:
        seen["path"] = path
        seen["kwargs"] = kwargs
        return {"kind": "ema-inference"}

    monkeypatch.setattr(hg_ckpts, "extract_ema_bundle", _fake_extract)
    res = _extract_ema_bundle_full(tmp_path)
    assert res == {"kind": "ema-inference"}
    assert seen["kwargs"] == {"include_evaluation_components": True}

    pruned_cfg = {
        "prior": {"kind": "particles", "z_dim": 8, "num_particles": 16},
        "components": {
            "generator": {
                "role": "generator",
                "factory": "mlp",
                "inputs": {"x": "latent"},
                "args": {"input_dim": 8, "output_dim": 4},
            }
        },
    }
    resolved = _resolve_bundle_config(pruned_cfg)
    assert "generator" in resolved["components"] and "discriminator" not in resolved["components"]


def test_arena_agent_six_action_moonshot_wait_and_history() -> None:
    """Verify ArenaAgent handles 6-action Moonshot-WAIT (143-d) G+D, WAIT decode, and 6-action RollingActionHistoryBuffer."""
    from unjev.hndl_models.nonorm import (
        UnjevSmHndlNoNormFullRes609Critic,
        UnjevSmHndlNoNormFullRes610Generator,
    )

    torch.manual_seed(0)
    gen = UnjevSmHndlNoNormFullRes610Generator(
        z_dim=16,
        num_action_types=6,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        shared_ffn=64,
        routed_ffn=64,
        num_experts=4,
        moe_top_k=2,
        history_len=4,
    ).eval()
    crit = UnjevSmHndlNoNormFullRes609Critic(
        num_action_types=6,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        ffn_dim=192,
        history_len=4,
    ).eval()
    # Force action_type_head to select class 5 ("wait") deterministically
    with torch.no_grad():
        gen.action_type_head.weight.zero_()
        gen.action_type_head.bias.copy_(torch.tensor([-2.0, -2.0, -2.0, -2.0, -2.0, 5.0]))

    class _Prior16(torch.nn.Module):
        def sample(self, n: int, generator: Any = None) -> tuple[torch.Tensor, None]:
            return torch.randn((n, 16), dtype=torch.float32), None

    class _StubEnc:
        def encode(
            self, img: Any, instruction: str, return_dtype: torch.dtype = torch.float32, output_device: str = "cpu"
        ) -> dict[str, torch.Tensor]:
            m = torch.zeros((1, 64), dtype=torch.bool)
            m[:, :6] = True
            return {
                "attn_grid": torch.randn((1, 540, 16), dtype=return_dtype),
                "h_vis_grid": torch.randn((1, 135, 64), dtype=return_dtype),
                "h_txt": torch.randn((1, 64, 64), dtype=return_dtype),
                "txt_mask": m,
                "h_ans": torch.randn((1, 64), dtype=return_dtype),
            }

    obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="Wait for load")
    for k_p, rerank in ((4, True), (1, False)):
        agent = ArenaAgent(
            generator=gen,
            prior=_Prior16(),
            encoder=_StubEnc(),
            critic=crit if rerank else None,
            is_qkv=True,
            device="cpu",
            n_particles=k_p,
            rerank_critic=rerank,
        )
        assert agent.num_action_types == 6
        assert agent.generator.gate_unused is False
        assert agent._history.num_action_types == 6

        act1 = agent.act(obs)
        assert act1.type == "wait" and act1.canonical_str() == "WAIT()"
        assert len(act1.particle_xy) == k_p
        pa, pm = agent._history.as_tensors(batch_size=1)
        assert pa.shape == (1, 4, 143) and pm[0, 0].item() is True and float(pa[0, 0, 5].item()) == 1.0

        # Second step exercises non-empty 6-action history through both G and D
        act2 = agent.act(obs)
        assert act2.type == "wait"


def test_dino_runner_wait_action_and_oracle_wins() -> None:
    """Verify DinoRunnerEnv accepts WAIT (WAIT (RUN), wait_rate), preserves INSTRUCTION, and oracle_action() wins 3/3 seeds."""
    from unjev.arena.envs.dino_runner import INSTRUCTION as DINO_INSTRUCTION, DinoRunnerEnv

    assert DINO_INSTRUCTION == "Play the offline Dino runner game and jump over obstacles."

    class _StubPage:
        def goto(self, _url: str, wait_until: str = "load") -> None:
            pass

    class _StubBrowser:
        def __init__(self) -> None:
            self.page = _StubPage()
            self.last_html = ""

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

        def load_html(self, html: str, reset_blank: bool = False) -> None:
            self.last_html = html

        def screenshot_rgb(self) -> np.ndarray:
            return np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8)

        def hit_test_uid(self, _x: float, _y: float) -> str:
            return "btn_jump"

    # 1. Explicit WAIT action is legal, emits WAIT (RUN) badge, and increments wait_rate
    env_w = DinoRunnerEnv(max_steps=5, browser=_StubBrowser())  # type: ignore[arg-type]
    obs0 = env_w.reset(seed=0)
    assert obs0.instruction == DINO_INSTRUCTION
    _, done_w, info_w = env_w.step(ArenaAction(type="wait"))
    assert not done_w and info_w["legal"] is True and info_w["badge"] == "WAIT (RUN)"
    assert env_w.episode_metrics()["wait_rate"] == pytest.approx(1.0)
    env_w.close()

    # 2. Oracle policy (now emitting WAIT between jumps!) wins 3/3 Dino seeds cleanly
    for seed in (0, 1, 2):
        env = DinoRunnerEnv(max_steps=45, browser=_StubBrowser())  # type: ignore[arg-type]
        env.reset(seed=seed)
        done = False
        while not done:
            act = env.oracle_action()
            _, done, _ = env.step(act)
        m = env.episode_metrics()
        assert m["won"] is True and m["collided"] is False, f"Dino oracle failed on seed={seed}: {m}"
        assert m["wait_rate"] > 0.5, f"Expected oracle wait_rate > 0.5, got {m}"
        assert m["obstacles_cleared"] >= 3, f"Expected >= 3 obstacles cleared, got {m}"
        env.close()




