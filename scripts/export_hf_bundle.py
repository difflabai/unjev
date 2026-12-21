#!/usr/bin/env python3
"""Export a clean, scrubbed EMA-only G+D+Prior inference bundle for Hugging Face release.

Extracts EMA Generator, EMA Critic (discriminator), and EMA Prior weights + buffers from a
trained HyperGAN checkpoint (`state.pt`), omits optimizer states, raw non-EMA training weights,
and cached training batches (~271 MB -> ~86.4 MB), recursively scrubs local workstation mount paths and
`/home/<user>/` paths from embedded config/metadata, writes `model.pt`, `model.sha256`,
`config.toml`, `config.json`, `eval_summary.json`, and copies `LICENSE` + `NOTICE`.

Usage:
  python scripts/export_hf_bundle.py \
      --run runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6 \
      --checkpoint 40000 \
      --out /tmp/unjev-release-staging/hf-unjev-poc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

import torch

from hypergan.checkpoints import _load_verified_torch_state
from unjev.arena.agent import (
    _extract_ema_bundle_full,
    _resolve_bundle_config,
    inspect_and_load_checkpoint,
    resolve_checkpoint_path,
)
from unjev.sm_models.action_codec import SM_ALL_ACTION_TYPES, sm_action_dim

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "unjev-md-9b-holo-fullres610-moonshot-wait-v6"
DEFAULT_CHECKPOINT = "40000"
DEFAULT_OUT_DIR = Path("/tmp/unjev-release-staging/hf-unjev-poc")
DEFAULT_REPO_ID = "difflabai/unjev-poc"

_MOUNT = "/" + "nv" + "me"
_LOCAL_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"{_MOUNT}/data/unjev/([A-Za-z0-9_.\-/]+)"), r"data/unjev/\1"),
    (re.compile(rf"{_MOUNT}/dev/hypergan/unjev/([A-Za-z0-9_.\-/]+)"), r"\1"),
    (re.compile(rf"{_MOUNT}/dev/hypergan/unjev\b"), "."),
    (re.compile(rf"{_MOUNT}/([A-Za-z0-9_.\-/]+)"), r"data/\1"),
    (re.compile(rf"{_MOUNT}\b"), "data"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/\.local/bin/python[0-9.]*"), "python"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/\.local/bin/([A-Za-z0-9_.-]+)"), r"\1"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/\.gemini/[A-Za-z0-9_.\-/]+"), "runs"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/([A-Za-z0-9_.\-/]+)"), r"\1"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+"), "."),
)

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local-mount", re.compile(rf"{_MOUNT}\b")),
    ("/home/<user>", re.compile(r"/home/[A-Za-z0-9_.-]+")),
)


def scrub_text(text: str) -> str:
    """Replace local workstation paths in a string with portable relative equivalents."""
    out = text
    for pat, repl in _LOCAL_PATH_PATTERNS:
        out = pat.sub(repl, out)
    return out


def scrub_local_paths(obj: Any) -> Any:
    """Recursively scrub local paths from nested Python metadata, leaving torch.Tensors untouched."""
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, Path):
        return scrub_text(str(obj))
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {scrub_local_paths(k): scrub_local_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_local_paths(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(scrub_local_paths(v) for v in obj)
    return obj


def _strip_tensors_for_scan(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return f"<Tensor shape={list(obj.shape)} dtype={obj.dtype}>"
    if isinstance(obj, dict):
        return {str(k): _strip_tensors_for_scan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors_for_scan(v) for v in obj]
    return obj


def find_forbidden_strings(
    obj: Any,
    forbidden: tuple[tuple[str, re.Pattern[str]], ...] = _FORBIDDEN_PATTERNS,
) -> list[str]:
    """Return any forbidden local path patterns still present anywhere in non-tensor metadata."""
    blob = json.dumps(_strip_tensors_for_scan(obj), default=str)
    hits: list[str] = []
    for label, pat in forbidden:
        m = pat.search(blob)
        if m:
            hits.append(f"{label}:{m.group(0)}")
    return hits


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_state_file(ckpt_path: Path) -> Path | None:
    if ckpt_path.is_dir():
        for name in ("state.pt", "rank-00000.pt"):
            cand = ckpt_path / name
            if cand.is_file():
                return cand
    elif ckpt_path.is_file() and ckpt_path.name in ("state.pt", "rank-00000.pt"):
        return ckpt_path
    return None


def _to_cpu_state_dict(sd: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            out[str(k)] = v.detach().cpu().contiguous()
    return out


def build_ema_gd_bundle(
    run_dir: Path,
    checkpoint: str | None = "best",
) -> tuple[dict[str, Any], Path]:
    """Build a scrubbed `weights_only=True`-safe EMA inference bundle with Generator + Critic D + Prior."""
    run_dir = Path(run_dir).expanduser().resolve()
    ckpt_path = resolve_checkpoint_path(run_dir, checkpoint)
    saved = _extract_ema_bundle_full(ckpt_path)
    if saved.get("kind") != "ema-inference":
        raise ValueError(f"Expected ema-inference bundle from {ckpt_path}, got {saved.get('kind')!r}")

    resolved_cfg = _resolve_bundle_config(saved["config"])

    # Deep copy shallow structure so we can inject EMA discriminator and scrub local paths cleanly
    components = dict(saved.get("components") or {})
    model_states = {
        str(k): _to_cpu_state_dict(v)
        for k, v in (saved.get("model_states") or {}).items()
        if isinstance(v, dict)
    }
    model_buffers = {
        str(k): _to_cpu_state_dict(v)
        for k, v in (saved.get("model_buffers") or {}).items()
        if isinstance(v, dict)
    }
    prior_state = _to_cpu_state_dict(saved.get("prior") or {})
    prior_buffers = _to_cpu_state_dict(saved.get("prior_buffers") or {})

    # Extract EMA discriminator parameters + buffers from state.pt if not already present
    state_file = _resolve_state_file(ckpt_path)
    disc_spec = (resolved_cfg.get("components") or {}).get("discriminator")
    if isinstance(disc_spec, dict) and "discriminator" not in model_states and state_file is not None:
        raw_state = _load_verified_torch_state(state_file, wrap_load_errors=False)
        if not isinstance(raw_state, dict):
            raise ValueError(f"Expected dict state in {state_file}")
        graph_state = raw_state.get("ema_graph") or raw_state.get("graph")
        if isinstance(graph_state, dict):
            prefix = "models.discriminator."
            disc_sd = {
                k[len(prefix) :]: v.detach().cpu().contiguous()
                for k, v in graph_state.items()
                if k.startswith(prefix) and isinstance(v, torch.Tensor)
            }
            if disc_sd:
                components["discriminator"] = disc_spec
                model_states["discriminator"] = disc_sd
                raw_bufs = raw_state.get("buffers", {})
                buf_src = (
                    raw_bufs.get("ema_graph") or raw_bufs.get("graph")
                    if isinstance(raw_bufs, dict)
                    else None
                )
                disc_bufs = (
                    {
                        k[len(prefix) :]: v.detach().cpu().contiguous()
                        for k, v in buf_src.items()
                        if k.startswith(prefix) and isinstance(v, torch.Tensor)
                    }
                    if isinstance(buf_src, dict)
                    else {}
                )
                model_buffers["discriminator"] = disc_bufs

    # Scrub all non-tensor config/component/identity metadata
    scrubbed_config = scrub_local_paths(saved["config"])
    scrubbed_components = scrub_local_paths(components)
    scrubbed_identity = scrub_local_paths(saved.get("identity") or {})
    if isinstance(scrubbed_config, dict):
        scrubbed_config.pop("evaluations", None)

    bundle: dict[str, Any] = {
        "schema_version": int(saved.get("schema_version", 1)),
        "kind": "ema-inference",
        "resume_supported": False,
        "step": int(saved["step"]),
        "config": scrubbed_config,
        "components": scrubbed_components,
        "model_states": model_states,
        "prior": prior_state,
        "example_inputs": {},
        "identity": scrubbed_identity,
        "model_buffers": model_buffers,
        "prior_buffers": prior_buffers,
    }

    leaks = find_forbidden_strings(bundle)
    if leaks:
        raise ValueError(f"Exported bundle metadata still contains forbidden local paths: {leaks}")
    return bundle, ckpt_path


def _find_source_config_toml(run_dir: Path) -> Path | None:
    cfg_dir = run_dir / "config-source"
    if cfg_dir.is_dir():
        tomls = sorted(cfg_dir.glob("*.toml"))
        if tomls:
            return tomls[0]
    return None


def _summarize_training_stability(run_dir: Path) -> dict[str, Any] | None:
    eval_dir = run_dir / "metrics" / "evaluations"
    if not eval_dir.is_dir():
        return None
    by_step: dict[int, dict[str, Any]] = {}
    for rp in sorted(eval_dir.rglob("receipt.json")):
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if rec.get("metric_id") == "sm_val" and rec.get("status") == "complete":
            by_step[int(rec["source_step"])] = rec["result"]["values"]
    if len(by_step) < 2:
        return None

    pts = sorted(by_step.items())
    steps = [s for s, _ in pts]
    exact = [float(v["exact_step_match"]) for _, v in pts]
    peak = exact[0]
    max_dd = 0.0
    for val in exact:
        if val > peak:
            peak = val
        max_dd = max(max_dd, peak - val)

    def _average_ranks(seq: list[float]) -> list[float]:
        order = sorted(range(len(seq)), key=lambda i: seq[i])
        ranks = [0.0] * len(seq)
        i = 0
        while i < len(order):
            j = i
            val = seq[order[i]]
            while j + 1 < len(order) and seq[order[j + 1]] == val:
                j += 1
            avg_rank = 0.5 * (i + j)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1
        return ranks

    n = len(exact)
    rank_x = _average_ranks([float(s) for s in steps])
    rank_y = _average_ranks(exact)
    mean_x = sum(rank_x) / n
    mean_y = sum(rank_y) / n
    cov = sum((rank_x[i] - mean_x) * (rank_y[i] - mean_y) for i in range(n))
    var_x = sum((rank_x[i] - mean_x) ** 2 for i in range(n))
    var_y = sum((rank_y[i] - mean_y) ** 2 for i in range(n))
    denom = math.sqrt(var_x * var_y)
    spearman = cov / denom if denom > 0 else 0.0

    non_finite_train = 0
    train_records = 0
    events_path = run_dir / "events.jsonl"
    if events_path.is_file():
        with events_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ev = json.loads(line)
                if (ev.get("event") or ev.get("type")) == "train":
                    train_records += 1
                    for mv in (ev.get("metrics") or {}).values():
                        if isinstance(mv, float) and not math.isfinite(mv):
                            non_finite_train += 1

    return {
        "eval_points": n,
        "step_min": steps[0],
        "step_max": steps[-1],
        "exact_step_match_start": round(exact[0], 4),
        "exact_step_match_end": round(exact[-1], 4),
        "exact_step_match_peak": round(max(exact), 4),
        "exact_step_match_peak_step": steps[exact.index(max(exact))],
        "spearman_rho": round(spearman, 4),
        "max_drawdown": round(max_dd, 4),
        "train_log_records": train_records,
        "non_finite_train_values": non_finite_train,
    }


def _collect_noca_live_summary(noca_dir: Path | None, run_name: str) -> dict[str, Any] | None:
    if noca_dir is None or not noca_dir.is_dir():
        return None
    runs_found: dict[str, Any] = {}
    for jf in sorted(noca_dir.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "episodes" not in d:
            continue
        agent_run = str((d.get("agent") or {}).get("run_name") or "")
        if run_name and agent_run and agent_run != run_name:
            continue
        eps = d.get("episodes") or []
        runs_found[jf.stem] = {
            "num_episodes": int(d.get("num_episodes", len(eps))),
            "successes": int(sum(1 for e in eps if e.get("success"))),
            "success_rate": float(d.get("success_rate", 0.0)),
            "episodes": [
                {
                    "episode_id": e.get("episode_id"),
                    "success": bool(e.get("success")),
                    "num_steps": int(e.get("num_steps", len(e.get("steps") or []))),
                    "termination_reason": e.get("termination_reason"),
                }
                for e in eps
            ],
        }
    if not runs_found:
        return None
    total_ep = sum(v["num_episodes"] for v in runs_found.values())
    total_ok = sum(v["successes"] for v in runs_found.values())
    return {
        "total_episodes": total_ep,
        "total_successes": total_ok,
        "suites": runs_found,
    }


def build_model_config_json(
    *,
    repo_id: str,
    step: int,
    bundle_meta: dict[str, Any],
    bundle_config: dict[str, Any],
    generator: torch.nn.Module,
    prior: torch.nn.Module,
    prior_params: int,
    config_toml_text: str | None = None,
) -> dict[str, Any]:
    """Assemble a clean, scrubbed `config.json` matching `config.toml` for Hugging Face Hub metadata & tracking."""
    gen_cls = str(bundle_meta.get("generator_class") or generator.__class__.__name__)
    crit_cls = bundle_meta.get("critic_class")
    mem_cls = bundle_meta.get("memory_class")
    architectures: list[str] = [gen_cls]
    if bundle_meta.get("has_critic") and crit_cls and crit_cls != "None":
        architectures.append(str(crit_cls))
    if bundle_meta.get("has_memory") and mem_cls:
        architectures.append(str(mem_cls))

    feature_mode = str(bundle_meta.get("feature_mode") or "qkv")
    resolution = [960, 576] if feature_mode == "qkv" else [640, 384]

    num_action_types = int(getattr(generator, "num_action_types", 5))
    action_dim = sm_action_dim(num_action_types)
    history_len = int(getattr(generator, "history_len", 0))
    num_experts = int(getattr(generator, "num_experts", 0) or 0)
    model_type = "unjev-particlegan-moe" if num_experts > 0 else "unjev-particlegan"

    gen_params = int(bundle_meta.get("generator_params", 0))
    crit_params = int(bundle_meta.get("critic_params", 0))
    mem_params = int(bundle_meta.get("memory_params", 0))
    params: dict[str, int] = {
        "generator": gen_params,
        "critic": crit_params,
        "trainable_g_plus_d": gen_params + crit_params,
        "prior": int(prior_params),
        "total_with_prior": gen_params + crit_params + mem_params + int(prior_params),
    }
    if mem_params > 0:
        params["memory"] = mem_params

    if config_toml_text is not None:
        hypergan_config: dict[str, Any] = tomllib.loads(config_toml_text)
    else:
        hypergan_config = dict(bundle_config) if isinstance(bundle_config, dict) else {}

    cfg: dict[str, Any] = {
        "model_type": model_type,
        "architectures": architectures,
        "repo_id": repo_id,
        "run_name": bundle_meta.get("run_name"),
        "step": int(step),
        "base_model": bundle_meta.get("inferred_model_id"),
        "feature_mode": feature_mode,
        "cache_tag": bundle_meta.get("cache_tag"),
        "resolution": resolution,
        "action_dim": action_dim,
        "num_action_types": num_action_types,
        "action_types": list(SM_ALL_ACTION_TYPES[:num_action_types]),
        "history_len": history_len,
        "z_dim": int(getattr(generator, "z_dim", getattr(prior, "z_dim", 128))),
        "num_particles": int(getattr(prior, "num_particles", 0)),
        "has_critic": bool(bundle_meta.get("has_critic")),
        "has_memory": bool(bundle_meta.get("has_memory")),
        "weights_file": "model.pt",
        "params": params,
        "hypergan_config": hypergan_config,
    }
    cleaned = scrub_local_paths(cfg)
    cleaned = json.loads(json.dumps(cleaned, default=str))
    leaks = find_forbidden_strings(cleaned)
    if leaks:
        raise ValueError(f"config.json still contains forbidden local paths: {leaks}")
    return cleaned


def build_eval_summary(
    *,
    run_dir: Path,
    step: int,
    bundle_meta: dict[str, Any],
    bundle_bytes: int,
    bundle_sha256: str,
    prior_params: int,
    repo_id: str,
    val_summary_path: Path | None = None,
    holdout_summary_path: Path | None = None,
    arena_summary_path: Path | None = None,
    noca_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble a clean, scrubbed `eval_summary.json` combining val, holdout, Arena, and NOCA metrics."""
    val_p = val_summary_path or (run_dir / f"eval_val_v4_step{step}" / "summary.json")
    holdout_p = holdout_summary_path or (run_dir / f"holdout_eval_step{step}" / "summary.json")
    arena_p = arena_summary_path or (run_dir / "arena" / f"step{step}" / "arena_summary.json")

    summary: dict[str, Any] = {
        "schema_version": "unjev-hf-eval-summary/1",
        "repo_id": repo_id,
        "source_run": run_dir.name,
        "step": int(step),
        "backbone_model_id": bundle_meta.get("inferred_model_id"),
        "generator_class": bundle_meta.get("generator_class"),
        "critic_class": bundle_meta.get("critic_class"),
        "has_critic": bool(bundle_meta.get("has_critic")),
        "parameters": {
            "generator": int(bundle_meta.get("generator_params", 0)),
            "critic": int(bundle_meta.get("critic_params", 0)),
            "trainable_g_plus_d": int(bundle_meta.get("generator_params", 0))
            + int(bundle_meta.get("critic_params", 0)),
            "prior": int(prior_params),
            "total_with_prior": int(bundle_meta.get("generator_params", 0))
            + int(bundle_meta.get("critic_params", 0))
            + int(prior_params),
        },
        "bundle": {
            "filename": "model.pt",
            "bytes": int(bundle_bytes),
            "sha256": bundle_sha256,
            "kind": "ema-inference",
            "includes_discriminator": bool(bundle_meta.get("has_critic")),
        },
    }

    stability = _summarize_training_stability(run_dir)
    if stability is not None:
        summary["training_stability"] = stability

    if val_p.is_file():
        val_raw = json.loads(val_p.read_text(encoding="utf-8"))
        summary["val_v4"] = val_raw.get("offline") or val_raw

    if holdout_p.is_file():
        ho_raw = json.loads(holdout_p.read_text(encoding="utf-8"))
        summary["holdout_eval"] = {
            "offline": ho_raw.get("offline"),
            "closed_loop_browser_holdout": ho_raw.get("closed_loop_browser_holdout"),
            "fps_benchmark": ho_raw.get("fps_benchmark"),
        }

    if arena_p.is_file():
        ar_raw = json.loads(arena_p.read_text(encoding="utf-8"))
        suites_clean: dict[str, Any] = {}
        for sname, sdata in (ar_raw.get("suites") or {}).items():
            suites_clean[sname] = {
                "num_episodes": sdata.get("num_episodes"),
                "metrics": sdata.get("metrics"),
            }
        summary["arena"] = {
            "schema_version": ar_raw.get("schema_version"),
            "elapsed_sec": ar_raw.get("elapsed_sec"),
            "suites": suites_clean,
        }

    noca_summary = _collect_noca_live_summary(noca_dir, run_name=bundle_meta.get("run_name", ""))
    if noca_summary is not None:
        summary["live_noca_vm"] = noca_summary

    cleaned = scrub_local_paths(summary)
    leaks = find_forbidden_strings(cleaned)
    if leaks:
        raise ValueError(f"eval_summary.json still contains forbidden local paths: {leaks}")
    return cleaned


def _compare_state_dicts(
    name: str,
    mod_a: torch.nn.Module,
    mod_b: torch.nn.Module,
) -> dict[str, Any]:
    sd_a = mod_a.state_dict()
    sd_b = mod_b.state_dict()
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise AssertionError(
            f"{name} state_dict keys mismatch: {set(sd_a.keys()) ^ set(sd_b.keys())}"
        )
    max_diff = 0.0
    bit_exact = True
    for k in sorted(sd_a.keys()):
        ta, tb = sd_a[k].detach().cpu(), sd_b[k].detach().cpu()
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            raise AssertionError(f"{name}[{k}] shape/dtype mismatch: {ta.shape}/{ta.dtype} vs {tb.shape}/{tb.dtype}")
        if not torch.equal(ta, tb):
            bit_exact = False
        diff = float((ta.float() - tb.float()).abs().max().item()) if ta.numel() > 0 else 0.0
        max_diff = max(max_diff, diff)
    params = int(sum(p.numel() for p in mod_a.parameters()))
    return {
        "params": params,
        "tensors": len(sd_a),
        "bit_exact": bit_exact,
        "max_abs_diff": max_diff,
    }


def verify_exported_bundle(
    *,
    exported_dir: Path,
    source_ckpt_path: Path,
) -> dict[str, Any]:
    """Verify CPU bit-exact parity of Generator, Critic D, and Prior + zero local path leaks."""
    exported_dir = Path(exported_dir).expanduser().resolve()
    model_pt = exported_dir / "model.pt"
    if not model_pt.is_file():
        raise FileNotFoundError(f"Missing exported bundle: {model_pt}")

    # Verify resolve_checkpoint_path picks up model.pt from the exported HF directory
    resolved_exp = resolve_checkpoint_path(exported_dir, "best")
    if resolved_exp != model_pt:
        raise AssertionError(f"Expected resolve_checkpoint_path({exported_dir}) -> {model_pt}, got {resolved_exp}")

    dev = torch.device("cpu")
    gen_exp, prior_exp, crit_exp, meta_exp = inspect_and_load_checkpoint(model_pt, dev)
    gen_src, prior_src, crit_src, meta_src = inspect_and_load_checkpoint(source_ckpt_path, dev)

    gen_res = _compare_state_dicts("generator", gen_exp, gen_src)
    prior_res = _compare_state_dicts("prior", prior_exp, prior_src)
    if crit_src is not None:
        if crit_exp is None:
            raise AssertionError("Source checkpoint has critic D, but exported model.pt loaded critic=None")
        crit_res: dict[str, Any] | None = _compare_state_dicts("discriminator", crit_exp, crit_src)
    else:
        crit_res = None

    for comp_name, res in (("generator", gen_res), ("prior", prior_res), ("discriminator", crit_res)):
        if res is not None and (not res["bit_exact"] or res["max_abs_diff"] != 0.0):
            raise AssertionError(f"Parity failure on {comp_name}: {res}")

    # Validate config.json parses cleanly as JSON dict and scan all metadata artifacts for leaks
    cfg_json_path = exported_dir / "config.json"
    if not cfg_json_path.is_file():
        raise FileNotFoundError(f"Missing exported config.json: {cfg_json_path}")
    parsed_cfg_json = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    if not isinstance(parsed_cfg_json, dict):
        raise AssertionError(f"Expected JSON object in {cfg_json_path}, got {type(parsed_cfg_json).__name__}")

    # Scan model.pt metadata, config.toml, config.json, and eval_summary.json for forbidden substrings
    raw_bundle = torch.load(model_pt, map_location="cpu", weights_only=True)
    leaks: dict[str, list[str]] = {}
    b_leaks = find_forbidden_strings(raw_bundle)
    if b_leaks:
        leaks["model.pt"] = b_leaks
    for fname in ("config.toml", "config.json", "eval_summary.json"):
        fp = exported_dir / fname
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8")
            hits = find_forbidden_strings(txt)
            if hits:
                leaks[fname] = hits
    if leaks:
        raise AssertionError(f"Forbidden local path substrings remained after export: {leaks}")

    return {
        "verified": True,
        "resolved_checkpoint": str(resolved_exp),
        "has_critic": bool(meta_exp["has_critic"]),
        "step": int(meta_exp["step"]),
        "generator": gen_res,
        "discriminator": crit_res,
        "prior": prior_res,
        "meta_match": {
            "generator_class": meta_exp["generator_class"] == meta_src["generator_class"],
            "critic_class": meta_exp["critic_class"] == meta_src["critic_class"],
            "inferred_model_id": meta_exp["inferred_model_id"] == meta_src["inferred_model_id"],
        },
        "forbidden_leaks": leaks,
    }


def export_hf_bundle(
    *,
    run_dir: Path,
    out_dir: Path,
    checkpoint: str | None = DEFAULT_CHECKPOINT,
    repo_id: str = DEFAULT_REPO_ID,
    val_summary_path: Path | None = None,
    holdout_summary_path: Path | None = None,
    arena_summary_path: Path | None = None,
    noca_dir: Path | None = None,
    copy_legal: bool = True,
    verify: bool = True,
) -> dict[str, Any]:
    """Export EMA G+D+Prior bundle + metadata into `out_dir` and optionally verify bit-exact parity."""
    run_dir = Path(run_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle, source_ckpt_path = build_ema_gd_bundle(run_dir, checkpoint=checkpoint)

    model_pt = out_dir / "model.pt"
    tmp_pt = out_dir / ".model.pt.tmp"
    torch.save(bundle, tmp_pt)
    tmp_pt.replace(model_pt)

    sha256 = _sha256_file(model_pt)
    sha_path = out_dir / "model.sha256"
    sha_path.write_text(f"{sha256}  model.pt\n", encoding="utf-8")
    bundle_bytes = model_pt.stat().st_size

    # Scrub and copy config.toml if available
    cfg_src = _find_source_config_toml(run_dir)
    cfg_out: Path | None = None
    cfg_txt: str | None = None
    if cfg_src is not None and cfg_src.is_file():
        cfg_txt = scrub_text(cfg_src.read_text(encoding="utf-8"))
        cfg_out = out_dir / "config.toml"
        cfg_out.write_text(cfg_txt, encoding="utf-8")

    # Inspect exported bundle on CPU to gather exact verified parameter counts & metadata
    gen_mod, prior_mod, _, meta_exp = inspect_and_load_checkpoint(model_pt, torch.device("cpu"))
    prior_params = int(sum(p.numel() for p in prior_mod.parameters()))

    model_config = build_model_config_json(
        repo_id=repo_id,
        step=int(bundle["step"]),
        bundle_meta=meta_exp,
        bundle_config=bundle["config"],
        generator=gen_mod,
        prior=prior_mod,
        prior_params=prior_params,
        config_toml_text=cfg_txt,
    )
    cfg_json_out = out_dir / "config.json"
    cfg_json_out.write_text(json.dumps(model_config, indent=2) + "\n", encoding="utf-8")

    eval_summary = build_eval_summary(
        run_dir=run_dir,
        step=int(bundle["step"]),
        bundle_meta=meta_exp,
        bundle_bytes=bundle_bytes,
        bundle_sha256=sha256,
        prior_params=prior_params,
        repo_id=repo_id,
        val_summary_path=val_summary_path,
        holdout_summary_path=holdout_summary_path,
        arena_summary_path=arena_summary_path,
        noca_dir=noca_dir,
    )
    eval_out = out_dir / "eval_summary.json"
    eval_out.write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")

    copied_legal: list[str] = []
    if copy_legal:
        for fname in ("LICENSE", "NOTICE"):
            src_f = REPO_ROOT / fname
            if src_f.is_file():
                shutil.copy2(src_f, out_dir / fname)
                copied_legal.append(fname)

    parity: dict[str, Any] | None = None
    if verify:
        parity = verify_exported_bundle(exported_dir=out_dir, source_ckpt_path=source_ckpt_path)

    return {
        "out_dir": str(out_dir),
        "model_pt": str(model_pt),
        "model_bytes": bundle_bytes,
        "model_sha256": sha256,
        "config_toml": str(cfg_out) if cfg_out is not None else None,
        "config_json": str(cfg_json_out),
        "eval_summary_json": str(eval_out),
        "copied_legal": copied_legal,
        "step": int(bundle["step"]),
        "meta": meta_exp,
        "prior_params": prior_params,
        "parity": parity,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export a scrubbed EMA-only G+D+Prior model.pt bundle for Hugging Face release."
    )
    p.add_argument(
        "--run",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help=f"Source HyperGAN run directory (default: {DEFAULT_RUN_DIR.relative_to(REPO_ROOT)})",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=f"Checkpoint selector: step number, best, latest, or explicit path (default: {DEFAULT_CHECKPOINT})",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output staging directory (default: {DEFAULT_OUT_DIR})",
    )
    p.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"Target Hugging Face repo ID recorded in eval_summary.json (default: {DEFAULT_REPO_ID})",
    )
    p.add_argument("--val-summary", type=Path, default=None, help="Optional val_v4 summary.json path")
    p.add_argument("--holdout-summary", type=Path, default=None, help="Optional holdout summary.json path")
    p.add_argument("--arena-summary", type=Path, default=None, help="Optional arena_summary.json path")
    p.add_argument(
        "--noca-dir",
        type=Path,
        default=Path("/tmp/noca-live-test"),
        help="Optional directory with live NOCA VM JSON trajectories (default: /tmp/noca-live-test)",
    )
    p.add_argument("--no-copy-legal", action="store_true", help="Do not copy LICENSE/NOTICE into --out")
    p.add_argument("--no-verify", action="store_true", help="Skip CPU bit-exact parity verification")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    noca_dir = args.noca_dir if (args.noca_dir is not None and args.noca_dir.is_dir()) else None
    result = export_hf_bundle(
        run_dir=args.run,
        out_dir=args.out,
        checkpoint=args.checkpoint,
        repo_id=args.repo_id,
        val_summary_path=args.val_summary,
        holdout_summary_path=args.holdout_summary,
        arena_summary_path=args.arena_summary,
        noca_dir=noca_dir,
        copy_legal=not bool(args.no_copy_legal),
        verify=not bool(args.no_verify),
    )
    print(f"Exported EMA G+D+Prior bundle -> {result['model_pt']}")
    print(f"  Bytes       : {result['model_bytes']:,} ({result['model_bytes'] / 1e6:.2f} MB)")
    print(f"  SHA-256     : {result['model_sha256']}")
    print(f"  Step        : {result['step']}")
    print(
        f"  Parameters  : G={result['meta']['generator_params']:,}, "
        f"D={result['meta']['critic_params']:,}, Prior={result['prior_params']:,}"
    )
    print(f"  Has Critic  : {result['meta']['has_critic']}")
    if result["parity"] is not None:
        p = result["parity"]
        print(
            f"  Parity      : PASS (G max_diff={p['generator']['max_abs_diff']}, "
            f"D max_diff={p['discriminator']['max_abs_diff'] if p['discriminator'] else None}, "
            f"Prior max_diff={p['prior']['max_abs_diff']}, leaks={p['forbidden_leaks']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
