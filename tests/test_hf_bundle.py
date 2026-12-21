"""CPU tests for standalone EMA G+D model.pt bundles, --hf-repo downloads, and export_hf_bundle.py."""

from __future__ import annotations

import builtins
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hypergan.config import resolve_config
from hypergan.recipes import ComponentGraph, make_prior
from unjev.arena.agent import (
    ArenaAgent,
    _load_critic_from_checkpoint,
    inspect_and_load_checkpoint,
    resolve_checkpoint_path,
    resolve_run_dir,
)
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaObs

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import export_hf_bundle as exp_mod  # noqa: E402
import run_noca_vm  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: Tiny synthetic FullRes-610/609 config & checkpoint builder (CPU)
# ---------------------------------------------------------------------------
_SAMPLE_MOUNT_ROOT = "/" + "nv" + "me/data/unjev/md"


def _tiny_qkv_config(data_root: str = _SAMPLE_MOUNT_ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    gen_args = {
        "z_dim": 4,
        "attn_channels": 8,
        "vis_dim": 16,
        "txt_dim": 16,
        "ans_dim": 16,
        "d_model": 32,
        "num_heads": 2,
        "shared_ffn": 32,
        "routed_ffn": 32,
        "num_experts": 2,
        "moe_top_k": 1,
        "readout_layers": 1,
        "readout_ffn_dim": 32,
        "history_len": 4,
        "num_action_types": 6,
        "qk_softcap": 0.0,
    }
    disc_args = {
        "attn_channels": 8,
        "vis_dim": 16,
        "txt_dim": 16,
        "ans_dim": 16,
        "d_cond": 32,
        "d_trunk": 32,
        "num_heads": 2,
        "ffn_dim": 32,
        "history_len": 4,
        "num_action_types": 6,
    }
    raw = {
        "schema_version": 1,
        "name": "unjev/test-tiny-610",
        "recipe": {
            "name": "unified_v20",
            "z_dim": 4,
            "num_particles": 32,
            "batch_size": 2,
        },
        "data": {
            "factory": "unjev.sm_bridge:SmHyperGANData",
            "args": {"root": data_root, "split": "train_v4", "num_action_types": 6},
        },
        "components": {
            "jev_features": {
                "factory": "unjev.vlm.qkv_encoder:JevQKVLookup",
                "args": {"root": data_root, "tag": "holo9b_qkv960"},
                "inputs": {"row_id": "batch.row_id"},
                "trainable": False,
            },
            "generator": {
                "factory": "unjev.hndl_models.nonorm:UnjevSmHndlNoNormFullRes610Generator",
                "args": gen_args,
                "trainable": True,
                "inputs": {
                    "z": "latent",
                    "attn_grid": "components.jev_features.attn_grid",
                    "h_vis_grid": "components.jev_features.h_vis_grid",
                    "h_txt": "components.jev_features.h_txt",
                    "txt_mask": "components.jev_features.txt_mask",
                    "h_ans": "components.jev_features.h_ans",
                    "prev_actions": "batch.prev_actions",
                    "prev_mask": "batch.prev_mask",
                },
            },
            "discriminator": {
                "factory": "unjev.hndl_models.nonorm:UnjevSmHndlNoNormFullRes609Critic",
                "args": disc_args,
                "trainable": True,
                "inputs": {
                    "action": "candidate",
                    "attn_grid": "components.jev_features.attn_grid",
                    "h_vis_grid": "components.jev_features.h_vis_grid",
                    "h_txt": "components.jev_features.h_txt",
                    "txt_mask": "components.jev_features.txt_mask",
                    "h_ans": "components.jev_features.h_ans",
                    "prev_actions": "batch.prev_actions",
                    "prev_mask": "batch.prev_mask",
                },
            },
        },
        "adversarial": {"real": "batch.action", "fake": "generated"},
    }
    return raw, resolve_config(raw)


def _write_sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(f"{digest}\n", encoding="utf-8")
    return digest


def _make_standalone_bundle(
    out_dir: Path,
    *,
    include_discriminator: bool = True,
    top_level_discriminator: bool = False,
    step: int = 10,
) -> tuple[Path, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    torch.manual_seed(7)
    raw_cfg, cfg = _tiny_qkv_config(data_root="data/unjev/md")
    gen = ComponentGraph({"generator": cfg["components"]["generator"]}).float().eval().models["generator"]
    disc = ComponentGraph({"discriminator": cfg["components"]["discriminator"]}).float().eval().models["discriminator"]
    prior = make_prior(cfg["prior"], device="cpu", recipe=cfg["recipe"]).float().eval()

    gen_sd = {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}
    disc_sd = {k: v.detach().cpu().clone() for k, v in disc.state_dict().items()}
    gen_bufs = {k: v.detach().cpu().clone() for k, v in gen.named_buffers()}
    disc_bufs = {k: v.detach().cpu().clone() for k, v in disc.named_buffers()}

    components: dict[str, Any] = {
        "jev_features": cfg["components"]["jev_features"],
        "generator": cfg["components"]["generator"],
    }
    model_states: dict[str, Any] = {"jev_features": {}, "generator": gen_sd}
    model_buffers: dict[str, Any] = {"jev_features": {}, "generator": gen_bufs}

    bundle: dict[str, Any] = {
        "schema_version": 1,
        "kind": "ema-inference",
        "resume_supported": False,
        "step": step,
        "config": raw_cfg,
        "components": components,
        "model_states": model_states,
        "prior": {k: v.detach().cpu().clone() for k, v in prior.state_dict().items()},
        "example_inputs": {},
        "identity": {"source_step": step},
        "model_buffers": model_buffers,
        "prior_buffers": {k: v.detach().cpu().clone() for k, v in prior.named_buffers()},
    }
    if include_discriminator:
        components["discriminator"] = cfg["components"]["discriminator"]
        if top_level_discriminator:
            bundle["discriminator"] = disc_sd
            bundle["discriminator_buffers"] = disc_bufs
        else:
            model_states["discriminator"] = disc_sd
            model_buffers["discriminator"] = disc_bufs

    out_dir.mkdir(parents=True, exist_ok=True)
    model_pt = out_dir / "model.pt"
    torch.save(bundle, model_pt)
    _write_sha256(model_pt)
    return model_pt, gen_sd, disc_sd


class _DummyQKVEncoder:
    """Fast CPU fake matching the exact tensor shapes of our tiny synthetic FullRes-610/609 models."""

    def encode(
        self,
        image: Any,
        instruction: str,
        *,
        return_dtype: torch.dtype = torch.float32,
        output_device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(42)
        dev = torch.device(output_device)
        txt_mask = torch.zeros(1, 64, dtype=torch.bool, device=dev)
        txt_mask[0, :6] = True
        return {
            "attn_grid": torch.randn(1, 540, 8, generator=g, dtype=return_dtype).to(dev),
            "h_vis_grid": torch.randn(1, 135, 16, generator=g, dtype=return_dtype).to(dev),
            "h_txt": torch.randn(1, 64, 16, generator=g, dtype=return_dtype).to(dev),
            "txt_mask": txt_mask,
            "h_ans": torch.randn(1, 16, generator=g, dtype=return_dtype).to(dev),
        }


# ---------------------------------------------------------------------------
# 1. Standalone EMA G+D model.pt Loading & Critic Reranking
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("top_level_disc", [False, True])
def test_arena_agent_loads_generator_and_critic_from_standalone_model_pt(
    tmp_path: Path,
    top_level_disc: bool,
) -> None:
    run_dir = tmp_path / "hf_bundle"
    model_pt, gen_sd, disc_sd = _make_standalone_bundle(
        run_dir, include_discriminator=True, top_level_discriminator=top_level_disc
    )

    assert resolve_checkpoint_path(run_dir, "best") == model_pt
    assert resolve_checkpoint_path(model_pt, "best") == model_pt

    agent = ArenaAgent.from_run(
        run_dir,
        checkpoint="best",
        device="cpu",
        n_particles=8,
        rerank_critic=True,
        seed=11,
        encoder=_DummyQKVEncoder(),
    )
    assert agent.critic is not None
    assert agent.rerank_critic is True
    assert agent.meta["has_critic"] is True
    assert agent.meta["generator_params"] > 0
    assert agent.meta["critic_params"] > 0

    for k, v in gen_sd.items():
        assert torch.equal(agent.generator.state_dict()[k], v)
    for k, v in disc_sd.items():
        assert torch.equal(agent.critic.state_dict()[k], v)

    # Also verify direct _load_critic_from_checkpoint(model_pt, cfg, cpu) without `saved`
    _, resolved_cfg = _tiny_qkv_config(data_root="data/unjev/md")
    direct_critic = _load_critic_from_checkpoint(model_pt, resolved_cfg, torch.device("cpu"))
    assert direct_critic is not None
    for k, v in disc_sd.items():
        assert torch.equal(direct_critic.state_dict()[k], v)

    obs = ArenaObs(
        image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8),
        instruction="Click the Submit button",
    )
    act = agent.act(obs)
    assert len(act.particle_scores) == 8
    assert len(act.particle_xy) == 8
    assert act.selected_particle == int(np.argmax(act.particle_scores))


def test_arena_agent_generator_only_model_pt_stays_backward_compatible(tmp_path: Path) -> None:
    run_dir = tmp_path / "gen_only"
    _make_standalone_bundle(run_dir, include_discriminator=False)

    agent = ArenaAgent.from_run(
        run_dir,
        checkpoint="best",
        device="cpu",
        n_particles=4,
        rerank_critic=True,
        encoder=_DummyQKVEncoder(),
    )
    assert agent.critic is None
    assert agent.rerank_critic is False
    assert agent.meta["has_critic"] is False

    obs = ArenaObs(
        image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8),
        instruction="Click OK",
    )
    act = agent.act(obs)
    assert act.particle_scores == []
    assert act.selected_particle == 0


# ---------------------------------------------------------------------------
# 2. resolve_run_dir + ArenaAgent.from_run(hf_repo=...) + run_noca_vm --hf-repo
# ---------------------------------------------------------------------------
def test_resolve_run_dir_hf_repo_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local_dir = tmp_path / "local_run"
    local_dir.mkdir()
    assert resolve_run_dir(local_dir) == local_dir.resolve()

    with pytest.raises(ValueError, match="not both"):
        resolve_run_dir(local_dir, hf_repo="difflabai/unjev-poc")
    with pytest.raises(ValueError, match="either run_dir or hf_repo"):
        resolve_run_dir()

    snap_dir = tmp_path / "hf_snap"
    _make_standalone_bundle(snap_dir, include_discriminator=True)

    calls: list[dict[str, Any]] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_snapshot_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(snap_dir)

    fake_hf.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    got = resolve_run_dir(hf_repo="difflabai/unjev-poc", hf_revision="v0.1.0")
    assert got == snap_dir.resolve()
    assert calls[-1]["repo_id"] == "difflabai/unjev-poc"
    assert calls[-1]["revision"] == "v0.1.0"
    assert "model.pt" in calls[-1]["allow_patterns"]
    assert "config.json" in calls[-1]["allow_patterns"]
    assert "config.toml" in calls[-1]["allow_patterns"]
    assert "local_files_only" not in calls[-1]

    agent = ArenaAgent.from_run(
        hf_repo="difflabai/unjev-poc",
        hf_revision="main",
        device="cpu",
        n_particles=4,
        encoder=_DummyQKVEncoder(),
    )
    assert agent.critic is not None
    assert agent.meta["hf_repo"] == "difflabai/unjev-poc"
    assert agent.meta["hf_revision"] == "main"

    # Missing huggingface_hub produces an actionable ImportError
    monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
    real_import = builtins.__import__

    def _block_hf(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError("No module named huggingface_hub")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_hf)
    with pytest.raises(ImportError, match="huggingface_hub is required"):
        resolve_run_dir(hf_repo="difflabai/unjev-poc")


def test_run_noca_vm_cli_hf_repo_flags_and_zero_torch_health_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) CLI rejects specifying both --run and --hf-repo
    rc_both = run_noca_vm.main(
        [
            "--url",
            "http://127.0.0.1:9",
            "--token",
            "tok",
            "--run",
            str(tmp_path),
            "--hf-repo",
            "difflabai/unjev-poc",
            "--instruction",
            "Click OK",
        ]
    )
    assert rc_both == 2

    # 2) CLI parses --hf-repo & --hf-revision cleanly
    args = run_noca_vm.parse_args(
        [
            "--hf-repo",
            "difflabai/unjev-poc",
            "--hf-revision",
            "main",
            "--instruction",
            "Click Submit",
        ]
    )
    assert args.hf_repo == "difflabai/unjev-poc"
    assert args.hf_revision == "main"

    # 3) --hf-repo calls snapshot_download & runs against a live mock NOCA HTTP server
    from test_noca_vm import _MockNocaServer  # noqa: E402

    snap_dir = tmp_path / "hf_snap"
    _make_standalone_bundle(snap_dir, include_discriminator=True)
    snap_calls: list[dict[str, Any]] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_snapshot_download(**kwargs: Any) -> str:
        snap_calls.append(kwargs)
        return str(snap_dir)

    fake_hf.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    import unjev.arena.agent as agent_mod

    monkeypatch.setattr(
        agent_mod,
        "get_shared_qkv_encoder",
        lambda **kwargs: _DummyQKVEncoder(),
    )

    with _MockNocaServer(width=960, height=576) as srv:
        out_json = tmp_path / "hf_noca_out.json"
        rc = run_noca_vm.main(
            [
                "--url",
                srv.url,
                "--token",
                srv.token,
                "--hf-repo",
                "difflabai/unjev-poc",
                "--hf-revision",
                "v0.1.0",
                "--device",
                "cpu",
                "--k",
                "4",
                "--max-steps",
                "2",
                "--post-action-delay",
                "0",
                "--instruction",
                "Click Submit",
                "--save-json",
                str(out_json),
            ]
        )
        assert rc == 0
        assert len(snap_calls) == 1
        assert snap_calls[0]["repo_id"] == "difflabai/unjev-poc"
        assert snap_calls[0]["revision"] == "v0.1.0"
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["agent"]["hf_repo"] == "difflabai/unjev-poc"
        assert rep["agent"]["has_critic"] is True

        # 4) --health-check must NOT import torch or huggingface_hub in a fresh interpreter
        probe_code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r}); "
            "import run_noca_vm; "
            f"rc = run_noca_vm.main(['--url', {srv.url!r}, '--token', {srv.token!r}, '--health-check']); "
            "assert rc == 0, f'rc={rc}'; "
            "assert 'torch' not in sys.modules, 'torch was imported during --health-check'; "
            "assert 'huggingface_hub' not in sys.modules, 'huggingface_hub was imported during --health-check'; "
            "print('ZERO_HEAVY_IMPORTS_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "ZERO_HEAVY_IMPORTS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. export_hf_bundle.py Path Scrubbing & Bit-Exact Round-Trip on Synthetic Run
# ---------------------------------------------------------------------------
def test_export_hf_bundle_scrubs_paths_and_roundtrips_bit_exact(tmp_path: Path) -> None:
    torch.manual_seed(19)
    run_dir = tmp_path / "synthetic-run"
    ckpt_dir = run_dir / "checkpoints" / "0001-abcd-step-00000010-deadbeef"
    ckpt_dir.mkdir(parents=True)

    dirty_raw_cfg, dirty_cfg = _tiny_qkv_config(data_root=_SAMPLE_MOUNT_ROOT)
    gen = ComponentGraph({"generator": dirty_cfg["components"]["generator"]}).float().eval().models["generator"]
    disc = ComponentGraph({"discriminator": dirty_cfg["components"]["discriminator"]}).float().eval().models["discriminator"]
    prior = make_prior(dirty_cfg["prior"], device="cpu", recipe=dirty_cfg["recipe"]).float().eval()

    # Create intentionally distinct non-EMA vs EMA weights so export proves EMA was chosen!
    ema_graph: dict[str, torch.Tensor] = {}
    raw_graph: dict[str, torch.Tensor] = {}
    for k, v in gen.state_dict().items():
        ema_graph[f"models.generator.{k}"] = v.detach().cpu().clone()
        raw_graph[f"models.generator.{k}"] = v.detach().cpu().clone() + 5.0
    for k, v in disc.state_dict().items():
        ema_graph[f"models.discriminator.{k}"] = v.detach().cpu().clone()
        raw_graph[f"models.discriminator.{k}"] = v.detach().cpu().clone() - 5.0

    ema_bufs: dict[str, torch.Tensor] = {}
    for k, v in gen.named_buffers():
        ema_bufs[f"models.generator.{k}"] = v.detach().cpu().clone()
    for k, v in disc.named_buffers():
        ema_bufs[f"models.discriminator.{k}"] = v.detach().cpu().clone()

    ema_prior = {k: v.detach().cpu().clone() for k, v in prior.state_dict().items()}
    prior_bufs = {k: v.detach().cpu().clone() for k, v in prior.named_buffers()}

    # Add dummy large optimizer state and last_batch to prove exported model.pt omits them
    state_payload = {
        "step": 10,
        "graph": raw_graph,
        "ema_graph": ema_graph,
        "prior": {k: v + 1.0 if v.is_floating_point() else v for k, v in ema_prior.items()},
        "ema_prior": ema_prior,
        "buffers": {
            "graph": ema_bufs,
            "ema_graph": ema_bufs,
            "prior": prior_bufs,
            "ema_prior": prior_bufs,
        },
        "optimizers": {"dummy_opt": torch.zeros(256_000, dtype=torch.float32)},
        "last_batch": {"dummy_batch": torch.zeros(128_000, dtype=torch.float32)},
    }
    state_pt = ckpt_dir / "state.pt"
    torch.save(state_payload, state_pt)
    state_sha = hashlib.sha256(state_pt.read_bytes()).hexdigest()

    manifest = {
        "schema_version": 1,
        "step": 10,
        "run_id": "test-run-id",
        "attempt_id": "0001-abcd",
        "attempt_index": 1,
        "config": dirty_raw_cfg,
        "components": dirty_cfg["components"],
        "state_sha256": state_sha,
        "files": {"state.pt": {"sha256": state_sha}},
        "home_hint": "/home/alice/.local/bin/python3.14",
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "checkpoints" / "latest.json").write_text(
        json.dumps({"schema_version": 1, "checkpoint": ckpt_dir.name, "step": 10}),
        encoding="utf-8",
    )

    # Add dirty config-source and eval summaries to verify scrubbing
    cfg_src_dir = run_dir / "config-source"
    cfg_src_dir.mkdir(parents=True)
    (cfg_src_dir / "train.toml").write_text(
        f'root = "{_SAMPLE_MOUNT_ROOT}"\n# run via /home/alice/.local/bin/hypergan train\n',
        encoding="utf-8",
    )
    ho_dir = run_dir / "holdout_eval_step10"
    ho_dir.mkdir(parents=True)
    (ho_dir / "summary.json").write_text(
        json.dumps(
            {
                "data_root": _SAMPLE_MOUNT_ROOT,
                "offline": {"screenspot_v2": {"k16_rerank": {"exact_step_match": 0.65}}},
                "closed_loop_browser_holdout": None,
                "fps_benchmark": {"eager_k16": {"fps": 4.91}},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "exported_hf"
    result = exp_mod.export_hf_bundle(
        run_dir=run_dir,
        out_dir=out_dir,
        checkpoint="10",
        repo_id="difflabai/unjev-poc",
        noca_dir=None,
        copy_legal=True,
        verify=True,
    )

    assert result["parity"]["verified"] is True
    assert result["parity"]["generator"]["max_abs_diff"] == 0.0
    assert result["parity"]["discriminator"]["max_abs_diff"] == 0.0
    assert result["parity"]["prior"]["max_abs_diff"] == 0.0
    assert result["parity"]["forbidden_leaks"] == {}

    exported_pt = out_dir / "model.pt"
    assert exported_pt.is_file()
    sha_file = out_dir / "model.sha256"
    assert sha_file.is_file()
    sha_text = sha_file.read_text(encoding="utf-8")
    assert sha_text == f"{result['model_sha256']}  model.pt\n"
    proc_sha = subprocess.run(
        ["sha256sum", "-c", "model.sha256"],
        cwd=out_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sha.returncode == 0, proc_sha.stderr
    assert (out_dir / "config.toml").is_file()
    assert (out_dir / "config.json").is_file()
    assert result["config_json"] == str(out_dir / "config.json")
    assert (out_dir / "eval_summary.json").is_file()
    assert (out_dir / "LICENSE").is_file()
    assert (out_dir / "NOTICE").is_file()

    # Validate emitted config.json structure, values, and parsed hypergan_config
    cfg_json_text = (out_dir / "config.json").read_text(encoding="utf-8")
    cfg_json = json.loads(cfg_json_text)
    assert cfg_json["model_type"] == "unjev-particlegan-moe"
    assert cfg_json["architectures"] == [
        "UnjevSmHndlNoNormFullRes610Generator",
        "UnjevSmHndlNoNormFullRes609Critic",
    ]
    assert cfg_json["repo_id"] == "difflabai/unjev-poc"
    assert cfg_json["step"] == 10
    assert cfg_json["base_model"] == "Hcompany/Holo-3.1-9B"
    assert cfg_json["resolution"] == [960, 576]
    assert cfg_json["action_dim"] == 143
    assert cfg_json["num_action_types"] == 6
    assert cfg_json["history_len"] == 4
    assert cfg_json["weights_file"] == "model.pt"
    assert cfg_json["params"]["generator"] > 0
    assert cfg_json["params"]["critic"] > 0
    assert cfg_json["params"]["prior"] > 0
    assert cfg_json["params"]["trainable_g_plus_d"] == (
        cfg_json["params"]["generator"] + cfg_json["params"]["critic"]
    )
    assert cfg_json["hypergan_config"]["root"] == "data/unjev/md"

    # Exported EMA-only G+D+Prior bundle must omit optimizer/train copies and be strictly smaller
    assert exported_pt.stat().st_size < state_pt.stat().st_size

    # Verify zero local mount or /home/ strings anywhere in exported artifacts
    assert exp_mod.find_forbidden_strings((out_dir / "config.toml").read_text(encoding="utf-8")) == []
    assert exp_mod.find_forbidden_strings(cfg_json_text) == []
    assert exp_mod.find_forbidden_strings((out_dir / "eval_summary.json").read_text(encoding="utf-8")) == []
    raw_loaded = torch.load(exported_pt, map_location="cpu", weights_only=True)
    assert exp_mod.find_forbidden_strings(raw_loaded) == []

    # Verify ArenaAgent.from_run loads the exported HF directory cleanly with full K=16D critic!
    agent = ArenaAgent.from_run(
        out_dir,
        checkpoint="best",
        device="cpu",
        n_particles=4,
        rerank_critic=True,
        encoder=_DummyQKVEncoder(),
    )
    assert agent.critic is not None
    assert agent.rerank_critic is True
    gen_e, pri_e, crt_e, meta_e = inspect_and_load_checkpoint(exported_pt, torch.device("cpu"))
    assert meta_e["has_critic"] is True
    for k, v in gen.state_dict().items():
        assert torch.equal(gen_e.state_dict()[k], v)
    for k, v in disc.state_dict().items():
        assert torch.equal(crt_e.state_dict()[k], v)
    for k, v in prior.state_dict().items():
        assert torch.equal(pri_e.state_dict()[k], v)

    # Verify forbidden-path leak scan catches a dirty path injected into config.json
    dirty_cfg_json = dict(cfg_json, leaked_path="/home/alice/private/ckpt")
    (out_dir / "config.json").write_text(json.dumps(dirty_cfg_json, indent=2), encoding="utf-8")
    with pytest.raises(AssertionError, match="config.json"):
        exp_mod.verify_exported_bundle(exported_dir=out_dir, source_ckpt_path=ckpt_dir)
