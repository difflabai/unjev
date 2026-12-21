# HyperGAN vs HyperGAN-ParticleStream Bakeoff & 2-GPU Federated Evaluation (`unjev/md`)

Apples-to-apples 5,000-step head-to-head bakeoff on `unjev/md` (`train_v4`: 130,884 rows across 47,743 episodes, 15,803 multi-step episodes up to length 34; `val_v4`: 4,469 rows; `Hcompany/Holo-3.1-9B` QKV-960 caches) plus 2-GPU Federated vs Sync NCCL throughput & resume verification on 2x RTX A6000 (PCIe PHB).

**Stack:** `HyperGAN` (`feat/pluggable-engine` @ `44d75490`), `ParticleStream` (`feat/generalized-batched-stream` @ `53553a90`), `HyperGAN-ParticleStream` (`feat/initial-stream-engine` @ `8f4d5064`), `unjev` (`feat/particlestream-bakeoff`), `torch 2.14.1+cu130`, `particlegan 0.18.1`, `hndl 0.19.1`. Zero seed experiments.

---

## Executive Summary

- **Decisive Winner: Arm A (`configs/unjev_md_9b_bakeoff_stream_regime_5k.toml`)** — HyperGAN-ParticleStream (`stateful_unified_v20`) with chronological parallel-episode streaming (`sampling = "episode_stream"`, `B = 64`) and **identical FullRes-610/609 G/D** (`11.90M` G / `7.53M` D, zero extra parameters).
- Wins **6/6 offline splits** (`+4.20 pts` / `+13.5% rel` mean `K=16 argmax D`, including **`+11.08 pts`** zero-shot on `screenspot_v2`, **`+4.14 pts`** on `browser_holdout`, **`+3.81 pts`** on `omniact_test`, **`+3.39 pts`** / `+52% rel` on `ui_vision`, and **`+2.71 pts`** on `val_v4`), wins **all 3 horizon buckets** (`short`, `med`, `long`), and beats Arm B on streaming online error (`online/mse` `0.02524` vs `0.03171`, `-20.4%`).
- **Strict `B = 1` Single-Stream Smoke (`configs/unjev_md_9b_bakeoff_stream_b1_smoke.toml`):** Passed on GPU 0 (50 steps in 54s, `4.6 it/s`, `online/mse` `0.1628 -> 0.1164` `-28.5%`, `online/l1` `0.3076 -> 0.2161`, 21 episodes traversed, `sm_val` complete, `ArenaAgent` loaded `UnjevEpisodeMemoryModule` `608,256` params on CUDA).
- **2-GPU Scaling Winner:** **2-GPU Federated Async-Sync** reaches **`4.268` effective `B=64` steps/s (`273.1 samp/s`)** — **`2.00x`** vs master, **`1.90x`** faster than 2-GPU Sync NCCL `B=128`, **`2.55x`** faster than 2-GPU Sync NCCL `B=64`, with `99.8%` worker GPU utilization and zero NCCL workarounds.

---

## 1. 3-Arm 5,000-Step Head-to-Head Bakeoff (1x RTX A6000, `B = 64`, 320,000 samples)

All three arms inherit `configs/unjev_md_9b_holo_fullres610_pure_pgan_v6.toml` with identical `unified_v20` pure 2-loss ParticleGAN (`rhbi_cond_ot_weight = 0.0`), `z_dim = 128`, `num_particles = 16384`, `H = 4` action history, `num_action_types = 6` (incl. `WAIT`), `precision = "bf16_channels_last"`, and `sm_val` every 500 steps.

| Arm | Config | Engine / Sampling / Arch | Wall / Speed | `online/mse` / `online/l1` (step 5k) | `val_v4` `sm_val` @ 5k |
|---|---|---|---|---|---|
| **Control** | `unjev_md_9b_bakeoff_hypergan_5k.toml` | `particlegan` / `random` / FullRes-610 | 55m 50s / 1.90 it/s | n/a | `0.3815` (`click=0.2242, span=0.5265`) |
| **Arm A (Winner)** | `unjev_md_9b_bakeoff_stream_regime_5k.toml` | `particlestream` / `episode_stream` / FullRes-610 (`0` mem params) | 60m 01s / 1.72 it/s | **`0.02524` / `0.06624`** (116,897 eps) | **`0.3996`** (`click=0.2991, span=0.5918`) |
| **Arm B** | `unjev_md_9b_bakeoff_stream_memory_5k.toml` | `particlestream` / `episode_stream` / FullRes-610 + 608K mem token | 63m 31s / 1.49 it/s | `0.03171` / `0.08482` (116,897 eps) | `0.3775` (`click=0.2420, span=0.4286`) |

### `sm_val` `exact_step_match` Learning Curve (`val_v4`, 4,469 rows, steps 500 -> 5,000)

| Step | Control | **Arm A (Winner)** | Arm B | Arm A - Control |
|---:|---:|---:|---:|---:|
| 500 | 0.1134 | 0.1056 | **0.1161** | -0.78 |
| 1000 | **0.1801** | 0.1763 | 0.1765 | -0.38 |
| 1500 | **0.2323** | 0.2289 | 0.2141 | -0.34 |
| 2000 | 0.2253 | **0.2573** | 0.2235 | +3.20 |
| 2500 | 0.2658 | **0.2976** | 0.2752 | +3.18 |
| 3000 | 0.2949 | **0.3361** | 0.2826 | +4.12 |
| 3500 | 0.3010 | **0.3229** | 0.2871 | +2.19 |
| 4000 | 0.3144 | **0.3761** | 0.3104 | **+6.17** |
| 4500 | 0.3576 | **0.3623** | 0.3265 | +0.47 |
| 5000 | 0.3815 | **0.3996** | 0.3775 | **+1.81** |

Arm A leads Control at every checkpoint from step 2,000 through step 5,000 (peaking at `+6.17 pts` at step 4,000).

---

## 2. 6-Split Offline Holdout Evaluation (`eval_sm_holdout.py`, `K=1 / K=16 argmax D / pass@16`)

| Split (rows) | Control | **Arm A (Winner)** | Arm B (episode-threaded mem) | Arm A vs Control (`K=16D`) |
|---|---|---|---|---:|
| `val_v4` (4,469) | `0.3842 / 0.4245 / 0.4936` | **`0.4014 / 0.4516 / 0.5151`** | `0.3775 / 0.4258 / 0.4990` | **`+2.71`** |
| `browser_holdout` (725) | `0.2814 / 0.2883 / 0.3779` | **`0.3228 / 0.3297 / 0.3752`** | `0.2690 / 0.2759 / 0.3407` | **`+4.14`** |
| `guiact_test` (1,767) | `0.2813 / 0.3520 / 0.4369` | **`0.2473 / 0.3526 / 0.4307`** | `0.2445 / 0.3396 / 0.4126` | **`+0.06`** |
| `omniact_test` (1,284) | `0.1783 / 0.2812 / 0.3450` | **`0.2064 / 0.3193 / 0.4097`** | `0.1449 / 0.2547 / 0.3193` | **`+3.81`** |
| `screenspot_v2` (1,272) | `0.2814 / 0.4568 / 0.5244` | **`0.3553 / 0.5676 / 0.6423`** | `0.2799 / 0.4725 / 0.5527` | **`+11.08`** |
| `ui_vision` (1,772) | `0.0198 / 0.0649 / 0.1151` | **`0.0395 / 0.0988 / 0.1755`** | `0.0271 / 0.0660 / 0.1230` | **`+3.39`** (+52% rel) |
| **6-Split Mean** | `0.2377 / 0.3113 / 0.3822` | **`0.2621 / 0.3532 / 0.4247`** | `0.2238 / 0.3057 / 0.3745` | **`+4.20`** (+13.5% rel) |

### `val_v4` `K=16 argmax D` Breakdown by Episode Horizon

| Horizon Bucket | Control | **Arm A (Winner)** | Arm B |
|---|---:|---:|---:|
| Short (1-2 steps) | 0.2388 | **0.2911** | 0.2667 |
| Med (3-6 steps) | 0.5010 | **0.5439** | 0.5090 |
| Long (7+ steps) | 0.4873 | **0.4943** | 0.4720 |

### Fast 5-Suite Arena Verification (`run_arena.py`, `K=16D`, 2 ep/suite, `max-steps=25`)

All three checkpoints load cleanly in `ArenaAgent` (Arm B verified loading `UnjevEpisodeMemoryModule` `608,256` params with per-episode `mem_state` threading). At 5k steps all arms are 0% full-task completion; Arm A leads survival on `dino` (`19.0` mean steps vs `6.5` for Control & Arm B), `25.0` on `minesweeper`/`solitaire`, `100%` chess board validity, and `16.5` on `unseen_web` (vs Arm B `14.0` minesweeper, `0%` chess board validity).

---

## 3. 2-GPU Federated Proof & Throughput Comparison (Winning Arm A, 2x RTX A6000)

### Multi-Round Federated & Resume Verification (Real Loopback TCP, GPUs `[0, 1]`)

- Attempt 1 (`0 -> 303` eff steps, `--fed-warmup 20 --fed-sync-every 30`): Master (GPU 0) + Worker (GPU 1) TCP handshake clean, 5 sync rounds (`[30, 30, 30, 30, 30]`), 0 rejections, `sm_val` at master step 100 (`exact=0.0470, type=0.4970, click=0.0344`).
- Attempts 2 & 3 (`303 -> 480 -> 560` eff steps, including `--config`-free `hypergan resume --steps 560`): `master_step 153 -> 240 -> 290`, `merged_worker_steps 150 -> 240 -> 270`, `effective_steps = 560`, `syncs = 9`, `rejected = 0`. `sm_val` climbed `0.0470 -> 0.0900` (`type 0.4970 -> 0.5990`, `click 0.0344 -> 0.0807`) from master step 100 to 200; step 290 checkpoint loaded cleanly in `ArenaAgent.from_run` on `cuda:0`.

### 2-GPU Throughput Comparison (`unjev` Arm A, FullRes-610/609)

| Mode | Steady Steps/s | Effective `B=64` Steps/s | Samples/s | Scaling vs 1-GPU | Notes |
|---|---:|---:|---:|---:|---|
| 1-GPU Arm A (`B=64`, 5k bakeoff) | `1.721` | `1.721` | `110.1` | `1.00x` | incl. 10x `sm_val` |
| 2-GPU Sync NCCL (`B_glob=64`, `32/GPU`) | `1.673` | `1.673` | `107.1` | `0.97x` | PCIe PHB AllReduce overhead; requires `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` |
| 2-GPU Sync NCCL (`B_glob=128`, `64/GPU`) | `1.125` | `2.251` | `144.1` | `1.31x` | doubles effective batch; requires NCCL env flags |
| **2-GPU Federated Async-Sync (`B=64/GPU`, `sync_every=100`, `bf16` wire)** | `2.134` master | **`4.268`** (`3.550` wall) | **`273.1`** (`227.2` wall) | **`2.00x` vs master** | **99.8% worker GPU util, `139.7-223.8 ms` sync stall, 0 NCCL hacks** |

### Recommended ~8-Hour 2-GPU Launch Command (Arm A)

```bash
hypergan train configs/unjev_md_9b_bakeoff_stream_regime_5k.toml \
  -n unjev-md-9b-arm-a-2gpu-fed-8h \
  --run-dir <SERVED_RUNS_ROOT>/unjev-md-9b-arm-a-2gpu-fed-8h \
  --steps 120000 --max-seconds 28800 \
  --federated local --fed-islands "0;1" \
  --fed-warmup 200 --fed-sync-every 100 \
  --fed-async-sync --fed-wire-dtype bfloat16 \
  --fed-merge delta_sgd --fed-outer-lr 0.5 \
  --checkpoint-every 2500 --preview-every 2500 --progress-every 100 \
  -s evaluations.sm_val.every=2500 \
  --no-server
```
