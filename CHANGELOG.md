# Changelog

All notable changes to `unjev` will be documented in this file.

## [Unreleased]

### Added
- **Open-Source Apache-2.0 POC Release Prep (`difflabai/unjev` & `difflabai/unjev-poc`)**:
  - Added canonical Apache-2.0 `LICENSE`, third-party attribution `NOTICE`, public `README.md`, and Hugging Face Model Card `docs/HF_MODEL_CARD.md`, and updated `pyproject.toml` packaging metadata and core/optional dependencies.
  - Updated `ArenaAgent` (`src/unjev/arena/agent.py`) to load EMA Critic (`discriminator`) weights directly from standalone `model.pt` bundles for full `K=16 argmax D` reranking without `state.pt`, and added `resolve_run_dir` + `--hf-repo`/`--hf-revision` auto-download in `scripts/run_noca_vm.py`.
  - Added `scripts/export_hf_bundle.py` (scrubbed `86.43 MB` EMA-only G+D+Prior bundle exporter with bit-exact CPU parity verification) and unit test suite `tests/test_hf_bundle.py`.
  - Added publication-quality training stability chart (`assets/eval_stability.png`, `assets/eval_stability.svg`, `scripts/render_eval_curve.py`) and 59s 1080p release demo renderer + poster (`scripts/render_release_demo.py`, `assets/demo_poster.png`).
- **Standalone NVIDIA NOCA VM Support (`src/unjev/vm_env/`, `scripts/run_noca_vm.py`)**:
  - Added inverse coordinate unmapping helpers `LetterboxTransform.unmap_point_px` and `LetterboxTransform.unmap_point_norm` in `src/unjev/sm_env/schema.py` for exact round-trip mapping between `960x576` letterboxed canvas coordinates and native VM display pixels.
  - Added zero-extra-dependency HTTPS/TLS + Bearer-authenticated clients `NocaComputerClient` (`:8000`: health, capabilities, screen info, inline & artifact screenshots, 1-RTT `POST /actions` transactions with `final_successor`, structured `NocaAPIError`) and optional `NocaTerminalClient` (`:8002`: health, `POST /command/execute`) in `src/unjev/vm_env/noca_client.py`.
  - Added `NocaVMEnv` and `NocaTaskSpec` (`src/unjev/vm_env/noca_env.py`) implementing the `ArenaEnv` protocol so any trained checkpoint via `ArenaAgent.from_run(...)` and `unjev.arena.video` MP4 rendering run directly on a NOCA VM with automatic `960x576` letterboxing, all 6 action types (`click`/`type`/`scroll`/`key`/`wait`/`done`), optional `clear_before_type`, stale `state_id` / focus-precondition refresh-and-retry, and graceful rejection handling.
  - Added CLI runner `scripts/run_noca_vm.py` supporting `--health-check`, single `--instruction` or `--task-file`, `--clear-before-type`, `--save-video`, and `--save-json`.
  - Added self-contained CPU pytest suite `tests/test_noca_vm.py` exercising inverse letterboxing, local HTTPS/TLS + Bearer auth, inline & artifact image payloads, `NocaVMEnv` actions/retries/video smoke, and CLI runner.
- **Parallel-Episode Streaming Loader (`SmHyperGANData(sampling="episode_stream")`)**:
  - Groups dataset rows by `episode_id` ordered strictly by `step_idx` (`0, 1, ..., L-1`, safely handling subsampled non-zero-start episodes such as `pillar3_game` `dodge_v2`).
  - Supports any concurrent slot count `B >= 1` (including strict `B=1` single-stream and `B=64` parallel episodes), emitting `episode_reset` (`BoolTensor[B]`), `episode_step` (`LongTensor[B]`), and `episode_id` (`LongTensor[B]`).
  - Adds optional `min_episode_len`, `multi_step_prob`, and `stream_seed_offset` controls, deterministic `state_dict()` / `load_state_dict()` checkpoint/resume parity, `rank`/`world_size` slot sharding, and `reset_sampler()` hook for federated `seed_trainer_streams`.
  - Preserves 100% backward compatibility with `"random"` and `"sequential"` modes.
- **Optional Functional Episode Memory on FullRes-610/609 & Inference**:
  - Added optional `stream_context_dim: int = 0` and `stream_context: Tensor[B, C] | None = None` support to `UnjevSmHndlNoNormFullRes610Generator` and `UnjevSmHndlNoNormFullRes609Critic` (strictly zero-norm, `fwAD`-exact, periodic repeat-dedup and scene-conditioning-cache aware, bit-exact zero-overhead backward compatible when `stream_context_dim == 0`).
  - Added `UnjevEpisodeMemoryModule` (`src/unjev/hndl_models/stream_memory.py`) projecting `(h_ans, prev_actions[:, 0])` cleanly into `particlestream`'s pure functional `FunctionalCausalStateMemory` / `FunctionalFastWeightMemory` with zero mutable buffers, zero norms, and stateless `metric_evaluation_worker` fallback.
  - Updated `ArenaAgent` (`src/unjev/arena/agent.py`), `scripts/eval_sm_holdout.py` (`UnjevSmAgentPolicy`, `run_cached_offline_split`, `run_live_fps_benchmark`), and `SmValEvaluator.evaluate_episodes` (`src/unjev/sm_bridge/evaluation.py`) to auto-load optional EMA episode memory components and thread `mem_state` chronologically across multi-step episodes while keeping non-memory checkpoints bit-identical.
- **Apples-to-Apples <=5k-Step HyperGAN vs ParticleStream Bakeoff Configs (`configs/`)**:
  - `configs/unjev_md_9b_bakeoff_hypergan_5k.toml` (Control: HyperGAN `unified_v20`, i.i.d. `B=64`, 5,000 steps).
  - `configs/unjev_md_9b_bakeoff_stream_regime_5k.toml` (Arm A: `HyperGAN-ParticleStream` engine `stateful_unified_v20`, `sampling="episode_stream"`, identical FullRes-610/609 G/D, 5,000 steps).
  - `configs/unjev_md_9b_bakeoff_stream_memory_5k.toml` (Arm B: `HyperGAN-ParticleStream` engine + `UnjevEpisodeMemoryModule` functional episode memory threaded into FullRes-610/609 `stream_context_dim=256`, 5,000 steps).
  - `configs/unjev_md_9b_bakeoff_stream_b1_smoke.toml` (50-step strict `B=1` single-stream smoke config).
- **Documentation**:
  - Added `docs/PARTICLESTREAM_BAKEOFF.md` recording the full 3-arm 5k-step bakeoff scorecard (Arm A decisive 6/6 split winner, `+4.20 pts` mean `K=16 argmax D`, `+11.08 pts` on `screenspot_v2`), `B=1` smoke results, and 2-GPU Federated Async-Sync vs Sync NCCL throughput & resume verification.
- **Tests**:
  - Added `tests/test_particlestream_bakeoff.py` verifying `episode_stream` (`B=1`, `B=8`, resume, sharding, federated reset, real `train_v4`), FullRes-610/609 `stream_context_dim` backward compatibility & `fwAD` exactness, `UnjevEpisodeMemoryModule` slot isolation & grads, `ArenaAgent`/`eval_sm_holdout`/`SmValEvaluator` episode memory threading, and all 4 bakeoff TOMLs.

### Changed
- The `arena` extra now depends on `chess` instead of `python-chess`, a frozen alias that only allows `chess` 1.x, so installs get `chess` 2.x. In an existing environment, run `pip uninstall python-chess` first.
- Dropped the `low_cpu_mem_usage` argument from the QKV encoder's model loading; Transformers 5 ignores it.

### Fixed
- Set `render_real_limit = 1` in `configs/unjev_md_9b_bakeoff_stream_b1_smoke.toml` so `B=1` `sampling.count=1` enters HyperGAN's `image_only` preview budget cleanly without a 65k non-image preview warning.
- Updated stale config name assertion in `tests/test_hndl_models.py` for `configs/unjev_md_9b_holo_fullres610_pure_pgan.toml` (`v4`).
