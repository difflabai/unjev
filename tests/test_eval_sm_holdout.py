"""CPU-only unit tests for eval_sm_holdout VRAM cleanup, checkpoint fallback, and SmValEvaluator md sources."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from hypergan.metric_plugins import scalar_outputs, scalar_values
from unjev.sm_bridge.data import SmHyperGANData, clear_sm_metadata_stores
from unjev.sm_bridge.evaluation import SmValEvaluator
from unjev.sm_models.action_codec import SM_ACTION_DIM, SmAction, encode_sm_action_vector
from unjev.vlm.qkv_encoder import (
    QKV_SHARDED_LAYOUT,
    _QKV_CACHE_STORES,
    clear_qkv_cache_stores,
)
from unjev.vlm.visual101m import _SM_CACHE_STORES, clear_sm_cache_stores

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_sm_holdout_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "eval_sm_holdout.py"
    spec = importlib.util.spec_from_file_location("eval_sm_holdout_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_receipt(eval_root: Path, step: int, exact: float) -> None:
    d = eval_root / f"sm_val-step-{step}"
    d.mkdir(parents=True, exist_ok=True)
    rec = {
        "metric_id": "sm_val",
        "status": "complete",
        "source_step": step,
        "result": {"values": {"exact_step_match": exact}},
    }
    (d / "receipt.json").write_text(json.dumps(rec), encoding="utf-8")


def test_eval_sm_holdout_best_checkpoint_requires_weight_file(tmp_path: Path) -> None:
    mod = _load_eval_sm_holdout_module()
    run_dir = tmp_path / "run_demo"
    ckpt_root = run_dir / "checkpoints"
    eval_root = run_dir / "metrics" / "evaluations"
    ckpt_root.mkdir(parents=True)

    # Step 5000 has highest score but is a weightless pruned directory (must be skipped!)
    d5000 = ckpt_root / "attempt-1-step-5000"
    d5000.mkdir()
    (d5000 / "meta.json").write_text("{}", encoding="utf-8")
    _write_receipt(eval_root, 5000, 0.95)

    # Step 4000 has rank-00000.pt (second highest -> must be selected)
    d4000 = ckpt_root / "attempt-1-step-4000"
    d4000.mkdir()
    (d4000 / "rank-00000.pt").write_bytes(b"stub")
    _write_receipt(eval_root, 4000, 0.82)

    # Step 3000 has state.pt (lower score)
    d3000 = ckpt_root / "attempt-1-step-3000"
    d3000.mkdir()
    (d3000 / "state.pt").write_bytes(b"stub")
    _write_receipt(eval_root, 3000, 0.71)

    resolved = mod.resolve_checkpoint_path(run_dir, "best")
    assert resolved == d4000.resolve()

    # If step 4000 loses its weights too, fallback selects step 3000 (state.pt)
    (d4000 / "rank-00000.pt").unlink()
    resolved2 = mod.resolve_checkpoint_path(run_dir, "best")
    assert resolved2 == d3000.resolve()


def test_should_use_cuda_resident_cache_policy(tmp_path: Path) -> None:
    mod = _load_eval_sm_holdout_module()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cuda_dev = torch.device("cuda:0")
    cpu_dev = torch.device("cpu")

    # 1. CPU always False
    assert mod._should_use_cuda_resident_cache(
        cache_dir, "val", device=cpu_dev, is_qkv=True, cache_tag="holo9b_qkv960"
    ) is False

    # 2. Small single-file QKV split -> True on CUDA
    (cache_dir / "holo9b_qkv960_browser_holdout.json").write_text(
        json.dumps({"layout": "single_v1", "size_bytes": 512 * 1024 * 1024}),
        encoding="utf-8",
    )
    (cache_dir / "holo9b_qkv960_browser_holdout.safetensors").write_bytes(b"\x00" * 16)
    assert mod._should_use_cuda_resident_cache(
        cache_dir, "browser_holdout", device=cuda_dev, is_qkv=True, cache_tag="holo9b_qkv960"
    ) is True

    # 3. sharded_v2 QKV split -> False on CUDA (even if size_bytes is small!)
    (cache_dir / "holo9b_qkv960_val.json").write_text(
        json.dumps({"layout": QKV_SHARDED_LAYOUT, "size_bytes": 128 * 1024 * 1024}),
        encoding="utf-8",
    )
    assert mod._should_use_cuda_resident_cache(
        cache_dir, "val", device=cuda_dev, is_qkv=True, cache_tag="holo9b_qkv960"
    ) is False

    # 4. Large single-file QKV split (> max_resident_bytes) -> False on CUDA
    (cache_dir / "holo9b_qkv960_guiact_test.json").write_text(
        json.dumps({"layout": "single_v1", "size_bytes": 10 * (1024**3)}),
        encoding="utf-8",
    )
    assert mod._should_use_cuda_resident_cache(
        cache_dir, "guiact_test", device=cuda_dev, is_qkv=True, cache_tag="holo9b_qkv960"
    ) is False

    # 5. Visual101M small -> True; large -> False (via max_resident_bytes override)
    v_path = cache_dir / "jev_visual101m_640x384_val.safetensors"
    v_path.write_bytes(b"\x00" * 1024)
    assert mod._should_use_cuda_resident_cache(
        cache_dir, "val", device=cuda_dev, is_qkv=False, max_resident_bytes=2048
    ) is True
    assert mod._should_use_cuda_resident_cache(
        cache_dir, "val", device=cuda_dev, is_qkv=False, max_resident_bytes=512
    ) is False


def test_run_cached_offline_split_clears_qkv_and_sm_stores(tmp_path: Path) -> None:
    mod = _load_eval_sm_holdout_module()
    clear_qkv_cache_stores()
    clear_sm_cache_stores()

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    tag = "holo9b_qkv960"
    n_rows = 4
    c_attn, d_hid = 8, 16

    # Build a synthetic sharded_v2 QKV split with txt_dedup=True
    shards_dir = cache_dir / f"{tag}_val_shards"
    shards_dir.mkdir()
    save_file(
        {
            "attn_grid": torch.zeros((n_rows, 540, c_attn), dtype=torch.float16),
            "h_ans": torch.zeros((n_rows, d_hid), dtype=torch.float16),
            "row_to_img": torch.arange(n_rows, dtype=torch.int32),
            "row_to_txt": torch.zeros((n_rows,), dtype=torch.int32),
        },
        str(shards_dir / "rows_0000.safetensors"),
    )
    save_file(
        {"h_vis_grid": torch.zeros((n_rows, 135, d_hid), dtype=torch.float16)},
        str(shards_dir / "vis_0000.safetensors"),
    )
    txt_mask = torch.zeros((1, 64), dtype=torch.bool)
    txt_mask[:, :4] = True
    save_file(
        {
            "h_txt": torch.zeros((1, 64, d_hid), dtype=torch.float16),
            "txt_mask": txt_mask,
        },
        str(shards_dir / "txt_0000.safetensors"),
    )
    meta = {
        "layout": QKV_SHARDED_LAYOUT,
        "num_rows": n_rows,
        "txt_dedup": True,
        "shards": [{"file": "rows_0000.safetensors", "row_start": 0, "vis_idx_offset": 0, "txt_idx_offset": 0}],
        "vis_shards": [{"file": "vis_0000.safetensors", "idx_start": 0}],
        "txt_shards": [{"file": "txt_0000.safetensors", "idx_start": 0}],
    }
    (cache_dir / f"{tag}_val.json").write_text(json.dumps(meta), encoding="utf-8")

    # Click at (0.5, 0.5) matches all synthetic rows
    gt_vec = torch.from_numpy(encode_sm_action_vector(SmAction(type="click", x=0.5, y=0.5)))

    class _StubGen(torch.nn.Module):
        history_len = 4

        def forward(self, z: torch.Tensor, *args: Any) -> torch.Tensor:
            bsz, k = int(z.shape[0]), int(z.shape[1])
            return gt_vec.view(1, 1, SM_ACTION_DIM).expand(bsz, k, SM_ACTION_DIM).clone()

    class _StubCrit(torch.nn.Module):
        history_len = 4

        def forward(self, cand: torch.Tensor, *args: Any) -> torch.Tensor:
            return torch.zeros((cand.shape[0], 1), dtype=torch.float32)

    class _StubPrior(torch.nn.Module):
        def sample(self, n: int, generator: Any = None) -> tuple[torch.Tensor, None]:
            return torch.zeros((n, 8), dtype=torch.float32), None

    rows = [
        {
            "row_id": i,
            "instruction": "Click OK",
            "source": "pillar2_web" if i < 2 else "pillar3_game",
            "horizon_bucket": "short" if i < 2 else "long",
            "action": SmAction(type="click", x=0.5, y=0.5).to_dict(),
            "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
            "prev_actions": [],
        }
        for i in range(n_rows)
    ]

    res = mod.run_cached_offline_split(
        "val",
        rows,
        _StubGen(),
        _StubPrior(),
        _StubCrit(),
        cache_dir,
        device=torch.device("cpu"),
        is_qkv=True,
        cache_tag=tag,
        n_particles=4,
        batch_size=2,
        verify_sha256=False,
    )
    assert res["num_rows"] == n_rows
    assert res["k1"]["exact_step_match"] == pytest.approx(1.0)
    assert res["k4_rerank"]["exact_step_match"] == pytest.approx(1.0)
    assert set(res["k1_by_horizon"].keys()) == {"short", "long"}
    # Critical VRAM leak regression check: cache stores MUST be empty after split finishes!
    assert len(_QKV_CACHE_STORES) == 0

    # Even if generator raises mid-split, finally block MUST still clear _QKV_CACHE_STORES!
    class _FailingGen(torch.nn.Module):
        def forward(self, z: torch.Tensor, *args: Any) -> torch.Tensor:
            assert len(_QKV_CACHE_STORES) == 1  # store was populated by lookup
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        mod.run_cached_offline_split(
            "val",
            rows,
            _FailingGen(),
            _StubPrior(),
            None,
            cache_dir,
            device=torch.device("cpu"),
            is_qkv=True,
            cache_tag=tag,
            n_particles=2,
            batch_size=2,
            verify_sha256=False,
        )
    assert len(_QKV_CACHE_STORES) == 0


def test_run_cached_offline_split_calls_cuda_empty_cache_and_sm_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_eval_sm_holdout_module()
    clear_sm_cache_stores()

    # Build minimal visual101m safetensors cache for is_qkv=False path
    cache_dir = tmp_path / "sm_cache"
    cache_dir.mkdir()
    n_rows = 2
    txt_mask = torch.zeros((n_rows, 64), dtype=torch.bool)
    txt_mask[:, :3] = True
    save_file(
        {
            "h_vis_grid": torch.zeros((n_rows, 240, 1024), dtype=torch.float16),
            "h_txt": torch.zeros((n_rows, 64, 1024), dtype=torch.float16),
            "txt_mask": txt_mask,
        },
        str(cache_dir / "jev_visual101m_640x384_val.safetensors"),
    )

    gt_vec = torch.from_numpy(encode_sm_action_vector(SmAction(type="click", x=0.5, y=0.5)))

    class _StubSmGen(torch.nn.Module):
        def forward(self, z: torch.Tensor, *args: Any) -> torch.Tensor:
            bsz, k = int(z.shape[0]), int(z.shape[1])
            return gt_vec.view(1, 1, SM_ACTION_DIM).expand(bsz, k, SM_ACTION_DIM).clone()

    class _StubPrior(torch.nn.Module):
        def sample(self, n: int, generator: Any = None) -> tuple[torch.Tensor, None]:
            return torch.zeros((n, 8), dtype=torch.float32), None

    rows = [
        {
            "row_id": i,
            "instruction": "Click OK",
            "source": "playwright_browser",
            "action": SmAction(type="click", x=0.5, y=0.5).to_dict(),
            "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
        }
        for i in range(n_rows)
    ]

    res = mod.run_cached_offline_split(
        "val",
        rows,
        _StubSmGen(),
        _StubPrior(),
        None,
        cache_dir,
        device=torch.device("cpu"),
        is_qkv=False,
        n_particles=2,
        batch_size=2,
        verify_sha256=False,
    )
    assert res["k1"]["exact_step_match"] == pytest.approx(1.0)
    assert len(_SM_CACHE_STORES) == 0

    # Verify CUDA cleanup calls both clear_qkv_cache_stores() and torch.cuda.empty_cache()
    calls: list[str] = []
    monkeypatch.setattr(mod, "clear_qkv_cache_stores", lambda: calls.append("clear_qkv"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))

    class _FakeCudaDevice:
        type = "cuda"

    with pytest.raises(Exception):
        mod.run_cached_offline_split(
            "val",
            rows,
            _StubSmGen(),
            _StubPrior(),
            None,
            cache_dir,
            device=_FakeCudaDevice(),  # type: ignore[arg-type]
            is_qkv=True,
            cache_tag="holo9b_qkv960",
            n_particles=1,
            batch_size=1,
            verify_sha256=False,
        )
    assert "clear_qkv" in calls and "empty_cache" in calls


def test_run_arena_docstring_and_rerank_flag() -> None:
    script_path = REPO_ROOT / "scripts" / "run_arena.py"
    text = script_path.read_text(encoding="utf-8")
    # Ensure stale `--rerank-critic` flag (without `--no-`) is gone
    for line in text.splitlines():
        if "--rerank-critic" in line:
            pytest.fail(f"Stale --rerank-critic found in run_arena.py: {line}")
    assert "--no-rerank-critic" in text


def test_sm_val_evaluator_md_sources_and_sm_backward_compat(tmp_path: Path) -> None:
    clear_sm_metadata_stores()
    md_root = tmp_path / "md_eval"
    (md_root / "steps").mkdir(parents=True)
    img_p = md_root / "img.png"
    Image.new("RGB", (64, 40), (20, 30, 40)).save(img_p)

    # All 10 real md/steps/val.jsonl sources with deliberate mixed hit/miss labels so
    # every source bucket produces a distinct, verifiable exact-match fraction!
    source_specs = [
        # source, horizon_bucket, hit?
        ("pillar2_web", "long", True),
        ("pillar2_web", "long", False),       # pillar2_web_exact = 0.50
        ("pillar3_game", "long", True),
        ("pillar3_game", "med", True),        # pillar3_game_exact = 1.00; browser_exact = 3/4 = 0.75
        ("os_atlas_linux", "short", True),
        ("os_atlas_macos", "short", False),
        ("aria_ui_ubuntu", "short", True),    # desktop_exact = 2/3
        ("aguvis_guide", "med", True),
        ("aguvis_mind2web", "med", False),
        ("aguvis_miniwob", "short", False),   # aguvis_exact = 1/3
        ("guiact_web_single", "short", True),
        ("guiact_web_multi", "med", False),   # guiact_exact = 0.50
    ]

    gt_click = SmAction(type="click", x=0.5, y=0.5)
    miss_click = SmAction(type="click", x=0.05, y=0.05)

    rows = []
    pred_vecs = []
    for i, (src, hb, is_hit) in enumerate(source_specs):
        rows.append(
            {
                "row_id": i,
                "episode_id": f"ep_{i}",
                "step_idx": 0,
                "source": src,
                "horizon_bucket": hb,
                "instruction": "Click target",
                "image_path": str(img_p),
                "action": gt_click.to_dict(),
                "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
                "prev_actions": [],
            }
        )
        pred_vecs.append(encode_sm_action_vector(gt_click if is_hit else miss_click))

    (md_root / "steps" / "val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    ds_val = SmHyperGANData(
        root=md_root,
        split="val",
        sampling="sequential",
        include_real_image=False,
        include_wrong_action=False,
        deterministic_shuffle=False,
        history_len=4,
    )
    vb = ds_val(len(rows), generator=torch.Generator(device="cpu").manual_seed(0))
    # Map predictions by local row_id so ordering matches vb["row_id"]
    pred_tensor = torch.stack(
        [torch.from_numpy(pred_vecs[int(gid) % 1_000_000]) for gid in vb["row_id"].tolist()],
        dim=0,
    )

    # 1. md mode (`report_horizon_buckets=True`, exact 9B TOML args): full pillar + horizon tracking
    ev_md = SmValEvaluator(root=md_root, report_horizon_buckets=True)
    desc_md = ev_md.describe()
    outputs_meta_md = scalar_outputs(desc_md["outputs"])
    res_md = ev_md.evaluate(batches=[{"generated": pred_tensor, "reference": vb["row_id"]}], context={})
    validated_md = scalar_values(res_md, outputs_meta_md)

    assert validated_md["pillar2_web_exact"] == pytest.approx(0.5)
    assert validated_md["pillar3_game_exact"] == pytest.approx(1.0)
    assert validated_md["browser_exact"] == pytest.approx(0.75)
    assert validated_md["desktop_exact"] == pytest.approx(2.0 / 3.0)
    assert validated_md["aguvis_exact"] == pytest.approx(1.0 / 3.0)
    assert validated_md["guiact_exact"] == pytest.approx(0.5)
    assert validated_md["exact_step_match"] == pytest.approx(7.0 / 12.0)

    # 2. Legacy sm mode (`report_horizon_buckets=False`): exact 14-key schema (incl. wait_acc), browser_exact still tracks md!
    ev_sm = SmValEvaluator(root=md_root, report_horizon_buckets=False)
    desc_sm = ev_sm.describe()
    outputs_meta_sm = scalar_outputs(desc_sm["outputs"])
    assert len(outputs_meta_sm) == 14
    assert "wait_acc" in outputs_meta_sm
    assert "pillar2_web_exact" not in outputs_meta_sm
    assert "horizon_short_exact" not in outputs_meta_sm
    res_sm = ev_sm.evaluate(batches=[{"generated": pred_tensor, "reference": vb["row_id"]}], context={})
    validated_sm = scalar_values(res_sm, outputs_meta_sm)
    assert validated_sm["browser_exact"] == pytest.approx(0.75)
    assert validated_sm["guiact_exact"] == pytest.approx(0.5)

    # 3. Verify legacy sm sources (`playwright_browser`, `guiact_web_single`, `omniact`) unchanged
    sm_root = tmp_path / "sm_legacy"
    (sm_root / "steps").mkdir(parents=True)
    sm_rows = [
        {
            "row_id": 0, "episode_id": "s0", "step_idx": 0, "source": "playwright_browser",
            "instruction": "Click", "image_path": str(img_p),
            "action": gt_click.to_dict(), "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
        },
        {
            "row_id": 1, "episode_id": "s1", "step_idx": 0, "source": "omniact",
            "instruction": "Click", "image_path": str(img_p),
            "action": gt_click.to_dict(), "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
        },
        {
            "row_id": 2, "episode_id": "s2", "step_idx": 0, "source": "guiact_web_single",
            "instruction": "Click", "image_path": str(img_p),
            "action": gt_click.to_dict(), "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
        },
    ]
    (sm_root / "steps" / "val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sm_rows) + "\n", encoding="utf-8"
    )
    clear_sm_metadata_stores()
    ds_sm = SmHyperGANData(
        root=sm_root, split="val", sampling="sequential",
        include_real_image=False, include_wrong_action=False, deterministic_shuffle=False,
    )
    vb_sm = ds_sm(3, generator=torch.Generator(device="cpu").manual_seed(0))
    ev_leg = SmValEvaluator(root=sm_root)
    res_leg = ev_leg.evaluate(batches=[{"generated": vb_sm["action"], "reference": vb_sm["row_id"]}], context={})
    assert res_leg["browser_exact"] == pytest.approx(1.0)
    assert res_leg["omniact_exact"] == pytest.approx(1.0)
    assert res_leg["guiact_exact"] == pytest.approx(1.0)

    # 4. Read-only check against real data/unjev/md/steps/{val,val_v2}.jsonl (if present):
    #    every single source in md val / val_v2 must be tracked by at least one SmValEvaluator source metric!
    tracked_prefixes = (
        "guiact",
        "omniact",
        "browser",
        "playwright",
        "md_",
        "pillar2_web",
        "pillar3_game",
        "os_atlas",
        "aria_ui",
        "desktop",
        "aguvis",
    )
    for split_name in ("val", "val_v2"):
        real_md_val = Path(f"data/unjev/md/steps/{split_name}.jsonl")
        if real_md_val.is_file():
            real_sources = {
                str(json.loads(ln).get("source", "")).lower()
                for ln in real_md_val.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            }
            untracked = [s for s in sorted(real_sources) if not any(s.startswith(p) for p in tracked_prefixes)]
            assert untracked == [], f"Untracked md/steps/{split_name}.jsonl sources: {untracked}"


def test_six_action_wait_evaluator_metrics_and_overlay(tmp_path: Path) -> None:
    """Verify 6-action WAIT end-to-end across codec, SmHyperGANData(train_v2/val_v2), SmValEvaluator, metrics, and overlay."""
    import numpy as np
    from unjev.sm_bridge.evaluation import aggregate_sm_scores, score_sm_action
    from unjev.sm_env.overlay import render_sm_action_overlay
    from unjev.sm_env.schema import SmValidAction
    from unjev.sm_eval.metrics import aggregate_sm_metrics, score_sm_step
    from unjev.sm_models.action_codec import (
        SM_ACTION_DIM_6,
        decode_sm_action_vector,
        infer_num_action_types,
    )

    clear_sm_metadata_stores()
    md_root = tmp_path / "md_wait"
    (md_root / "steps").mkdir(parents=True)
    img_p = md_root / "screen.png"
    img_pil = Image.new("RGB", (320, 192), (18, 22, 30))
    img_pil.save(img_p)

    # 1. Codec round-trip + auto-detection (142 -> 5, 143 -> 6) + strict WAIT vs DONE separation
    a_wait = SmAction(type="wait")
    a_done = SmAction(type="done")
    assert a_wait.canonical_str() == "WAIT()"
    v_wait = encode_sm_action_vector(a_wait, num_action_types=6)
    v_done = encode_sm_action_vector(a_done, num_action_types=6)
    assert v_wait.shape == (SM_ACTION_DIM_6,) and infer_num_action_types(v_wait.shape[-1]) == 6
    assert float(v_wait[5]) == 1.0 and float(v_wait[:5].sum()) == 0.0
    assert decode_sm_action_vector(v_wait, unscale_gated_xy=False).type == "wait"
    assert decode_sm_action_vector(v_done, unscale_gated_xy=False).type == "done"

    sc_ww = score_sm_action(a_wait, {"action": a_wait.to_dict()})
    sc_wd = score_sm_action(a_done, {"action": a_wait.to_dict()})
    sc_dw = score_sm_action(a_wait, {"action": a_done.to_dict()})
    assert sc_ww["exact_match"] is True and sc_ww["type_correct"] is True and sc_ww["wait_ok"] is True
    assert sc_wd["exact_match"] is False and sc_wd["type_correct"] is False and sc_wd["wait_ok"] is False
    assert sc_dw["exact_match"] is False and sc_dw["type_correct"] is False
    agg = aggregate_sm_scores([sc_ww, sc_wd, sc_dw])
    assert agg["wait_acc"] == pytest.approx(0.5)
    assert agg["exact_step_match"] == pytest.approx(1.0 / 3.0)

    # 2. Overlay rendering of WAIT badge must succeed cleanly without crashing
    overlay_img = render_sm_action_overlay(
        img_pil, "Wait for loading spinner", a_wait, valid_actions=[SmValidAction(mode_id="m0", type="wait")]
    )
    assert overlay_img.size == img_pil.size
    assert np.asarray(overlay_img).shape == (192, 320, 3)

    # 3. SmHyperGANData(split="train_v2"/"val_v2", num_action_types=6) + SmValEvaluator(wait_acc) + compute_sm_metrics
    rows = [
        {
            "row_id": 0, "episode_id": "w0", "step_idx": 0, "source": "pillar2_web",
            "horizon_bucket": "short", "instruction": "Wait for page to finish loading",
            "image_path": str(img_p), "action": a_wait.to_dict(),
            "valid_actions": [{"type": "wait"}], "prev_actions": [],
        },
        {
            "row_id": 1, "episode_id": "w1", "step_idx": 1, "source": "pillar3_game",
            "horizon_bucket": "med", "instruction": "Wait while obstacle is far",
            "image_path": str(img_p), "action": a_wait.to_dict(),
            "valid_actions": [{"type": "wait"}], "prev_actions": [a_wait.to_dict()],
        },
        {
            "row_id": 2, "episode_id": "d0", "step_idx": 2, "source": "pillar2_web",
            "horizon_bucket": "long", "instruction": "Finish task",
            "image_path": str(img_p), "action": a_done.to_dict(),
            "valid_actions": [{"type": "done"}], "prev_actions": [SmAction(type="click", x=0.5, y=0.5).to_dict()],
        },
        {
            "row_id": 3, "episode_id": "c0", "step_idx": 0, "source": "guiact_web_single",
            "horizon_bucket": "short", "instruction": "Click submit",
            "image_path": str(img_p), "action": SmAction(type="click", x=0.5, y=0.5).to_dict(),
            "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}], "prev_actions": [],
        },
    ]
    for sp_name in ("train_v2", "val_v2"):
        (md_root / "steps" / f"{sp_name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    ds_tr = SmHyperGANData(
        root=md_root, split="train_v2", num_action_types=6, sampling="random",
        include_real_image=False, include_wrong_action=True, hard_negatives=True,
        balanced_sampling=False, group_multimode_states=False, history_len=4,
    )
    tb = ds_tr(4, generator=torch.Generator(device="cpu").manual_seed(0))
    assert tb["action"].shape == (4, SM_ACTION_DIM_6)
    assert tb["wrong_action"].shape == (4, SM_ACTION_DIM_6)
    assert tb["prev_actions"].shape == (4, 4, SM_ACTION_DIM_6)
    assert all(int(gid) >= 7_000_000 and int(gid) < 8_000_000 for gid in tb["row_id"].tolist())

    ds_val = SmHyperGANData(
        root=md_root, split="val_v2", num_action_types=6, sampling="sequential",
        include_real_image=False, include_wrong_action=False, deterministic_shuffle=False, history_len=4,
    )
    vb = ds_val(4, generator=torch.Generator(device="cpu").manual_seed(0))
    assert vb["action"].shape == (4, SM_ACTION_DIM_6)
    assert all(int(gid) >= 8_000_000 for gid in vb["row_id"].tolist())

    ev = SmValEvaluator(root=md_root, unscale_gated_xy=False, report_horizon_buckets=True)
    res_exact = ev.evaluate(batches=[{"generated": vb["action"], "reference": vb["row_id"]}], context={})
    assert res_exact["exact_step_match"] == pytest.approx(1.0)
    assert res_exact["wait_acc"] == pytest.approx(1.0)

    # Mispredicting DONE on WAIT rows must score wait_acc == 0.0 (zero done/wait confusion!)
    wrong_preds = vb["action"].clone()
    for i, gid in enumerate(vb["row_id"].tolist()):
        if int(gid) % 1_000_000 in (0, 1):
            wrong_preds[i] = torch.from_numpy(v_done)
    res_confused = ev.evaluate(batches=[{"generated": wrong_preds, "reference": vb["row_id"]}], context={})
    assert res_confused["wait_acc"] == pytest.approx(0.0)
    assert res_confused["exact_step_match"] == pytest.approx(0.5)

    recs_eval = [
        score_sm_step(a_wait, [SmValidAction(mode_id="m0", type="wait")]),
        score_sm_step(a_done, [SmValidAction(mode_id="m0", type="wait")]),
        score_sm_step(a_done, [SmValidAction(mode_id="m0", type="done")]),
        score_sm_step(
            SmAction(type="click", x=0.5, y=0.5),
            [SmValidAction(mode_id="m0", type="click", bbox=(0.4, 0.4, 0.6, 0.6))],
        ),
    ]
    m_eval = aggregate_sm_metrics(recs_eval)["overall"]
    assert m_eval["wait_acc"] == pytest.approx(0.5)
    assert m_eval["confusion_matrix"]["wait"]["wait"] == 1
    assert m_eval["confusion_matrix"]["wait"]["done"] == 1
    clear_sm_metadata_stores()


def test_zero_copy_cross_dir_sharded_v2_and_append_from(tmp_path: Path) -> None:
    """Verify --append-from zero-copy additive sharded_v2 (both sharded_v2->sharded_v2 & single_v1->sharded_v2) + JevQKVLookup parity."""
    import hashlib
    from unjev.vlm.qkv_encoder import JevQKVLookup

    script_path = REPO_ROOT / "scripts" / "extract_sm_qkv_cache.py"
    spec = importlib.util.spec_from_file_location("extract_sm_qkv_cache_mod", script_path)
    assert spec is not None and spec.loader is not None
    ext_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext_mod)

    class _DetMockEncoder:
        model_id = "mock/holo-tiny"
        width = 960
        height = 576
        vis_pool_factor = 2
        num_attn_tokens = 12
        attn_channels = 4
        num_vis_tokens = 6
        vis_dim = 8
        max_txt_len = 8
        txt_dim = 8
        ans_dim = 8
        device = "cpu"
        device_map = None

        def __init__(self) -> None:
            self.encoded_instructions: list[str] = []

        def encode(self, imgs: list[Image.Image], instrs: list[str], *, return_dtype: torch.dtype = torch.float16, output_device: str = "cpu") -> dict[str, torch.Tensor]:
            b = len(instrs)
            self.encoded_instructions.extend(instrs)
            att = torch.empty((b, self.num_attn_tokens, self.attn_channels), dtype=return_dtype)
            vis = torch.empty((b, self.num_vis_tokens, self.vis_dim), dtype=return_dtype)
            txt = torch.empty((b, self.max_txt_len, self.txt_dim), dtype=return_dtype)
            msk = torch.zeros((b, self.max_txt_len), dtype=torch.bool)
            ans = torch.empty((b, self.ans_dim), dtype=return_dtype)
            for i, (im, ins) in enumerate(zip(imgs, instrs)):
                # Deterministic features keyed strictly by image pixel + instruction text!
                px = int(im.getpixel((0, 0))[0])
                h_ins = int.from_bytes(hashlib.sha256(ins.encode("utf-8")).digest()[:4], "little")
                g_vis = torch.Generator().manual_seed(px + 1000)
                g_txt = torch.Generator().manual_seed(h_ins % (2**31 - 1))
                g_row = torch.Generator().manual_seed((px * 997 + h_ins) % (2**31 - 1))
                att[i] = torch.randn((self.num_attn_tokens, self.attn_channels), generator=g_row).to(return_dtype)
                vis[i] = torch.randn((self.num_vis_tokens, self.vis_dim), generator=g_vis).to(return_dtype)
                t_len = 2 + (h_ins % 5)
                msk[i, :t_len] = True
                t_val = torch.randn((self.max_txt_len, self.txt_dim), generator=g_txt).to(return_dtype)
                t_val[~msk[i]] = 0
                txt[i] = t_val
                ans[i] = torch.randn((self.ans_dim,), generator=g_row).to(return_dtype)
            return {
                "attn_grid": att,
                "h_vis_grid": vis,
                "h_txt": txt,
                "txt_mask": msk,
                "h_ans": ans,
            }

    clear_qkv_cache_stores()
    data_root = tmp_path / "md_append"
    (data_root / "steps").mkdir(parents=True)
    (data_root / "imgs").mkdir(parents=True)
    img_paths = []
    for k in range(5):
        p = data_root / "imgs" / f"img_{k}.png"
        Image.new("RGB", (32, 20), (k * 40 + 10, 20, 30)).save(p)
        img_paths.append(f"imgs/img_{k}.png")

    def _mk_row(rid: int, img_idx: int, instr: str, act_type: str = "click") -> dict[str, Any]:
        act = SmAction(type="wait").to_dict() if act_type == "wait" else SmAction(type="click", x=0.5, y=0.5).to_dict()
        return {
            "row_id": rid, "episode_id": f"ep{rid}", "step_idx": 0, "source": "pillar2_web",
            "instruction": instr, "image_path": img_paths[img_idx], "action": act,
        }

    train_v1_rows = [
        _mk_row(0, 0, "Click Home"),
        _mk_row(1, 0, "Click Settings"),
        _mk_row(2, 1, "Click Home"),
        _mk_row(3, 1, "Click Profile"),
        _mk_row(4, 2, "Click Search"),
        _mk_row(5, 2, "Click Home"),
    ]
    train_v2_rows = train_v1_rows + [
        _mk_row(6, 3, "Wait for spinner", "wait"),
        _mk_row(7, 3, "Click Submit"),
        _mk_row(8, 4, "Wait for countdown", "wait"),
        _mk_row(9, 4, "Wait for spinner", "wait"),
    ]
    val_v1_rows = [
        _mk_row(0, 0, "Click Home"),
        _mk_row(1, 1, "Click Profile"),
        _mk_row(2, 2, "Click Search"),
        _mk_row(3, 0, "Click Settings"),
    ]
    val_v2_rows = val_v1_rows + [
        _mk_row(4, 3, "Wait for spinner", "wait"),
        _mk_row(5, 4, "Wait for countdown", "wait"),
        _mk_row(6, 4, "Click Submit"),
    ]

    for sp_name, rows in (
        ("train", train_v1_rows),
        ("train_v2", train_v2_rows),
        ("val", val_v1_rows),
        ("val_v2", val_v2_rows),
    ):
        (data_root / "steps" / f"{sp_name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    tag = "tiny_qkv"
    cache_dir = data_root / "cache"

    # 1. Extract initial train (sharded_v2, dedup_txt=True) and val (single_v1, dedup_txt=False)
    enc1 = _DetMockEncoder()
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train", tag=tag, encoder=enc1,
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=True,
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val", tag=tag, encoder=enc1,
        batch_size=2, num_workers=1, shard_size=0, dedup_txt=False,
    )
    train_meta_path = cache_dir / f"{tag}_train.json"
    val_meta_path = cache_dir / f"{tag}_val.json"
    assert json.loads(train_meta_path.read_text())["layout"] == QKV_SHARDED_LAYOUT
    assert json.loads(val_meta_path.read_text())["layout"] == "single_v1"

    # Snapshot SHA-256 of ALL original cache files to prove zero mutation & zero copy!
    orig_files = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(cache_dir.rglob("*"))
        if p.is_file()
    }

    # 2. Guardrails: same-split append & corrupted prefix must raise BEFORE touching old shards or encoding!
    enc_guard = _DetMockEncoder()
    with pytest.raises(ValueError, match="must differ"):
        ext_mod.extract_qkv_split_cache(
            data_root=data_root, images_root=None, split="train", tag=tag, encoder=enc_guard,
            batch_size=2, num_workers=1, shard_size=2, append_from=train_meta_path,
        )
    bad_rows = [dict(r) for r in train_v2_rows]
    bad_rows[2]["instruction"] = "TAMPERED PREFIX"
    (data_root / "steps" / "train_v2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Prefix mismatch at row 2"):
        ext_mod.extract_qkv_split_cache(
            data_root=data_root, images_root=None, split="train_v2", tag=tag, encoder=enc_guard,
            batch_size=2, num_workers=1, shard_size=2, append_from=train_meta_path,
        )
    assert enc_guard.encoded_instructions == []
    # Restore valid train_v2.jsonl
    (data_root / "steps" / "train_v2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_v2_rows) + "\n", encoding="utf-8"
    )

    # 3. Zero-copy append: sharded_v2 -> sharded_v2 (train -> train_v2) AND single_v1 -> sharded_v2 (val -> val_v2)
    enc_tr2 = _DetMockEncoder()
    meta_tr2 = ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v2", tag=tag, encoder=enc_tr2,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=train_meta_path,
    )
    assert len(enc_tr2.encoded_instructions) == 4  # ONLY the 4 appended rows!
    assert meta_tr2["layout"] == QKV_SHARDED_LAYOUT and meta_tr2["num_rows"] == 10
    assert any("/" in e["file"] for e in meta_tr2["shards"])

    enc_va2 = _DetMockEncoder()
    meta_va2 = ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v2", tag=tag, encoder=enc_va2,
        batch_size=2, num_workers=1, shard_size=2, vis_shard_size=2, txt_shard_size=2,
        append_from=val_meta_path,
    )
    assert len(enc_va2.encoded_instructions) == 3  # ONLY the 3 appended rows!
    assert meta_va2["layout"] == QKV_SHARDED_LAYOUT and meta_va2["num_rows"] == 7
    assert any(e["file"] == f"./{tag}_val.safetensors" for e in meta_va2["shards"])

    # Original files 100% untouched byte-for-byte!
    for p, digest in orig_files.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest

    # 4. Extract fresh from-scratch reference caches under tag="ref_qkv" and verify BIT-EXACT JevQKVLookup parity!
    enc_ref = _DetMockEncoder()
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="train_v2", tag="ref_qkv", encoder=enc_ref,
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=True,
    )
    ext_mod.extract_qkv_split_cache(
        data_root=data_root, images_root=None, split="val_v2", tag="ref_qkv", encoder=enc_ref,
        batch_size=2, num_workers=1, shard_size=3, vis_shard_size=2, txt_shard_size=2, dedup_txt=False,
    )

    clear_qkv_cache_stores()
    lk_app = JevQKVLookup(cache_dir=cache_dir, tag=tag, split="auto", verify_sha256=True)
    lk_ref = JevQKVLookup(cache_dir=cache_dir, tag="ref_qkv", split="auto", verify_sha256=True)
    for gids in (
        torch.tensor([7_000_000 + i for i in range(10)], dtype=torch.long),
        torch.tensor([8_000_000 + i for i in range(7)], dtype=torch.long),
        torch.tensor([7_000_000, 7_000_006, 7_000_009, 8_000_000, 8_000_005], dtype=torch.long),
    ):
        out_a = lk_app(gids)
        out_r = lk_ref(gids)
        for key in ("attn_grid", "h_vis_grid", "h_txt", "txt_mask", "h_ans"):
            assert torch.equal(out_a[key], out_r[key]), f"Parity mismatch on {key} for gids={gids.tolist()}"
    clear_qkv_cache_stores()
