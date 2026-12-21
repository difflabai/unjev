---
license: apache-2.0
base_model: Hcompany/Holo-3.1-9B
base_model_relation: adapter
tags:
  - computer-use
  - gui-agent
  - particlegan
  - hypergan
  - hndl
  - moe
  - zero-norm
  - nvidia-noca
  - qwen3.5
  - holo
  - proof-of-concept
  - research
datasets:
  - martyn/unjev-md-qkv-cache
  - OS-Copilot/OS-Atlas-data
  - Aria-UI/Aria-UI_Data
  - yiye2023/GUIAct
  - xlangai/aguvis-stage2
  - OS-Copilot/ScreenSpot-v2
  - Writer/omniact
  - ServiceNow/ui-vision
---

# `difflabai/unjev-poc` — Ultratiny Pure-GAN Computer-Use Policy (`FullRes-610/609`)

**Read the blog post:** [**Training Unjev to use a computer with a federated GAN**](https://difflab.ai/news/unjev-federated-gan/) · **Interactive Space:** [`difflabai/unjev-poc-demo`](https://huggingface.co/spaces/difflabai/unjev-poc-demo) · **Code Repository:** [`github.com/difflabai/unjev`](https://github.com/difflabai/unjev) · **Public QKV Training Cache:** [`martyn/unjev-md-qkv-cache`](https://huggingface.co/datasets/martyn/unjev-md-qkv-cache) · **Base Frozen VLM:** [`Hcompany/Holo-3.1-9B`](https://huggingface.co/Hcompany/Holo-3.1-9B)

> **Research Proof of Concept (POC) — Not for Production Use.**
> `difflabai/unjev-poc` (`wait-v6 @ step 40,000`) is an open-source Apache-2.0 research checkpoint demonstrating that a **`19.43M`-parameter**, strictly normalization-free pure GAN trained with **zero RL rewards** and **zero supervised action loss** can drive unseen web apps, zero-shot games, and a live Linux desktop VM via [NVIDIA NOCA](https://github.com/NVIDIA/NOCA) at `~5 actions/second` end-to-end — where **`86%–97%` (`169.3 ms`) is the frozen 9B VLM encoder** and **our `19.43M` policy head runs in `5.34 ms` (`187 FPS`) at `K=1` and `28.38 ms` (`35.2 FPS`) at `K=16 argmax D`**. It is an early POC with explicit architectural and dataset limits documented below.
>
> **Safety Notice:** Run live computer-use evaluations **strictly inside the isolated NVIDIA NOCA VM container** (`scripts/launch_noca_vm.sh`) — **never** connect `unjev` to a host desktop or any session with logged-in accounts, credentials, or personal files. The disposable NOCA container exports `WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS=1` (with `WEBKIT_DISABLE_DMABUF_RENDERER=1`) strictly so Epiphany (WebKitGTK 2.44+) renders under software TigerVNC in rootless Podman; this setting is container-only dev/POC hygiene.

<video controls playsinline preload="metadata" poster="https://huggingface.co/difflabai/unjev-poc/resolve/main/assets/demo_poster.png" width="100%">
  <source src="https://huggingface.co/difflabai/unjev-poc/resolve/main/assets/demo.mp4" type="video/mp4">
</video>

---

## Model Overview

`difflabai/unjev-poc` packages the standalone EMA **`model.pt`** bundle (`86.4 MB`, `86,430,987 B`) containing the **`FullRes-610` Generator** (`11.90M` params, `8.74M` active/token), **`FullRes-609` Critic** (`7.53M` params), and **`16,384 × 128` learned ParticleGAN prior** (`2.10M` params) — enabling full **`K=16 argmax D`** test-time particle reranking from a single compact checkpoint file.

- **Single-Pass Vision-Action Grounding:** Extracts frozen cross-modal QKV attention maps (`18×30 = 540` `attn_grid`, `9×15` `h_vis_grid`, `h_txt`, `h_ans`) in one BF16 forward pass of [`Hcompany/Holo-3.1-9B`](https://huggingface.co/Hcompany/Holo-3.1-9B) (`lm_head` dropped -> `~15.6 GiB` VRAM, zero autoregressive decoding).
- **Pure 2-Loss ParticleGAN (`unified_v20`):** Trained exclusively with `adversarial` (`weight=1.0, penalty=1.0`) + `prior` losses — **zero supervised cross-entropy/L1/MSE action loss**, **zero RL**, and **strictly zero normalization layers** anywhere in G or D (`0` LayerNorm, RMSNorm, BatchNorm, QK-Norm, or AdaLN).
- **Fast `19.43M` Policy & Critic Head (`187 FPS` `K=1` / `35.2 FPS` `K=16 argmax D`):** On a single RTX A6000 (`960×576`), our `11.90M` Generator runs in **`5.34 ms` (`187.2 FPS`)** at `K=1`, our `7.53M` Critic scores all 16 candidates in **`3.32 ms` (`300.9 FPS`)**, and combined `K=16 argmax D` G+D takes **`28.38 ms` (`35.2 FPS`; `24.12 ms` / `41.5 FPS` BF16; `19.77 ms` / `50.6 FPS` single-batch `chunk=16`)**. End-to-end live throughput is **`~5 FPS`** (`174.6–181.4 ms` `K=1`, `197.6–203.7 ms` `K=16`), with **`85.6%–96.9%` (`169.3 ms`)** spent inside the frozen `Holo-3.1-9B` VLM encoder.

### Bundle Contents
- `model.pt` (`86.4 MB`, `86,430,987 B`) — EMA-only Generator (`11,898,385` params) + Critic D (`7,527,809` params) + Particle Prior (`2,097,152` params) with scrubbed portable config metadata.
- `model.sha256` — SHA-256 digest for `model.pt`.
- `config.json` — Scrubbed JSON model & architecture configuration (matching `config.toml`, used for Hub metadata and download stats tracking).
- `config.toml` — Scrubbed training recipe (`unjev_md_9b_holo_fullres610_pure_pgan_v6.toml`).
- `eval_summary.json` — Combined audited zero-leakage holdouts, 5-suite Arena, and live NVIDIA NOCA VM metrics.
- `assets/demo.mp4`, `assets/demo_poster.png`, `assets/eval_stability.png` — Release demo video, poster, and 40k-step stability plot.
- `LICENSE` & `NOTICE` — Apache-2.0 license and third-party attributions.

> **Compute sponsorship:** We’re looking for GPU credits for the next Unjev run: train on multi-step desktop tasks, then measure how often it finishes whole workflows on apps it hasn’t seen. Reach out at [martyn@difflab.ai](mailto:martyn@difflab.ai?subject=Unjev%20compute%20sponsorship).

---

## Quickstart (3 Commands on a Live NVIDIA NOCA VM)

**Requirements:** Single NVIDIA GPU with **~18–20 GB VRAM** (BF16 `Holo-3.1-9B` w/ `lm_head` dropped + `19.43M` policy/critic), Python `3.11+`, and Podman or Docker (~2 GiB disk for the Ubuntu 24.04 Xfce4 NOCA VM container).

```bash
# 1. Install unjev (PyPI hypergan + particlegan + hndl; no unreleased plugins required)
git clone https://github.com/difflabai/unjev.git && cd unjev && pip install -e .

# 2. Launch the isolated standalone NVIDIA NOCA VM at native 960x576 geometry
./scripts/launch_noca_vm.sh --resolution 960x576

# 3. Auto-download difflabai/unjev-poc and run live against the NOCA VM
python scripts/run_noca_vm.py \
  --hf-repo difflabai/unjev-poc \
  --url https://127.0.0.1:8000 \
  --ca-cert "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/ca.crt" \
  --token-file "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/token" \
  --instruction "Type 'hello world' into the search box and click Submit" \
  --clear-before-type \
  --save-video noca_demo.mp4
```

**CPU-only VM health check (no GPU / PyTorch loaded):**
```bash
python scripts/run_noca_vm.py \
  --url https://127.0.0.1:8000 \
  --ca-cert "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/ca.crt" \
  --token-file "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/token" \
  --health-check
```

See the full standalone VM guide (Podman, Docker, KVM/libvirt, Multipass, `--task-file`, and `--with-terminal` hooks) in [`docs/NOCA_VM.md`](https://github.com/difflabai/unjev/blob/main/docs/NOCA_VM.md).

---

## Architecture: Zero-Norm Autobalancing MoE Transformer & Inline HNDL

### Exact Parameter Breakdown (`FullRes-610` G + `FullRes-609` D)

| Component | Total Params | Active / Token | Layout |
| --- | ---: | ---: | --- |
| **Generator (`UnjevSmHndlNoNormFullRes610Generator`)** | **11,898,385** (`11.90M`) | **8,742,417** (`8.74M`) | `seq=610`: `[z(1), ans(1), hist(4), spatial_30x18(540), txt(64)]`, `d_model=256`, `4` heads (`d_head=64`) |
| ↳ Input tokenizers + `H=4` `ActionHistoryEncoder` | 3,417,088 | 3,417,088 | `vis/txt/ans_proj` (`4096->256`), `attn_full_proj`, `z_proj`, `history_encoder` (`144,896`), `<PAD>` embs |
| ↳ **4L HNDL Zero-Norm MoE Backbone** | **6,581,760** | 3,425,792 | 4× (`1D-RoPE attention` + parallel `shared_ffn(384)` GELU + `moe(6 experts × 384, top_k=2, sigmoid)` GELU) |
| ↳ 2L Zero-Norm Cross-Attn Readout + Unbounded Heads | 1,899,537 | 1,899,537 | 2 dense cross-attn blocks (`ffn=768`, `0` RoPE) -> **100% unbounded `nn.Linear`** `D=143` 6-action outputs |
| **Critic (`UnjevSmHndlNoNormFullRes609Critic`)** | **7,527,809** (`7.53M`) | **7,527,809** (`7.53M`) | `seq=609`: `[ans(1), hist(4), spatial_30x18(540), txt(64)]`, `d_cond=256`, `4` heads, **0 MoE, 0 norms** |
| ↳ Conditioning tokenizers + `H=4` `ActionHistoryEncoder` | 3,383,808 | 3,383,808 | Primal scene-cached + exact periodic batch dedup inside `unified_v20` penalty |
| ↳ **3L HNDL Dense Backbone** | **1,972,224** | 1,972,224 | 3× (`1D-RoPE attention` + dense GELU `feed_forward(768)`) strictly on primal scene tokens |
| ↳ `fwAD`-Exact Scoring Trunk | 2,171,777 | 2,171,777 | Balanced linear action embs + 3-scale Gaussian cursor (`σ=0.045, 0.11, 0.26`) + span pool -> 3 `_ZeroNormResBlock(384)` -> scalar |
| **Learned Particle Prior** (`unified_v20`) | **2,097,152** (`2.10M`) | — | `16,384 × 128` learnable table (`z_dim=128`) + moment-tether stats |

- **Frozen VLM Input Hygiene (G & D, zero norms):** Smooth `3 * tanh(x / 3)` pre-projection on `h_vis_grid`, masked `h_txt`, and `h_ans` (preserving exact `0.0` pad invariance), plus softcapped softmax attention spikes in `attn_in` while G's fixed VLM spatial centroids and peak confidences use raw uncapped `softmax(attn_grid)`.
- **`fwAD`-Exact Critic:** Candidate actions never touch HNDL attention or `F.grid_sample`; they flow strictly through `C^∞` linear embeddings, fixed-coordinate 3-scale Gaussian softmax kernels, span inner products, and 3 zero-norm GELU ResBlocks (`< 1e-10` float64 forward-mode AD JVP parity for `unified_v20`'s 1st-order `fwAD` R1/R2 penalty).

### How the Autobalancing MoE Works (Zero Auxiliary Loss)
HNDL's `MixtureOfExperts` operator has **no auxiliary load-balancing loss** and **no explicit DeepSeek dynamic bias-drift loop**. Expert balance emerges organically across 40,000 steps from a **3-part synergy**:

1. **Parallel Shared Dense GELU FFN (`384`):** Absorbs common mean-field / DC features across 100% of tokens from step 0, preventing routed experts from collapsing onto a single generalist.
2. **Bias-Free Top-2 Sigmoid Router (`scoring="sigmoid"`):** `logits = x @ W_r.T` (`W_r ∈ R^{6×256}`, `bias=False`), top-2 affinities normalized as `w_j = sigmoid(v_j) / clamp(sum(sigmoid(v)), min=1e-4)`. Bounded `(0, 1)` gates prevent softmax exponential winner-take-all collapse and keep norm-less `O(||h||)` linear growth.
3. **Exact FP32 5-Step Quintic Newton-Schulz Polar Orthogonalization (`UnifiedV20Optimizer`):** Every 2D generator matrix (`min(rows, cols) >= 2`), including `router.weight` (`6 × 256`), receives spectrally equalized `U V^T` updates every step.

**Measured `wait-v6 @ step 40,000` Diagnostics (16 real `ScreenSpot-v2` scenes = `9,760` tokens/layer):**
- Router hyperplane off-diagonal mean `|cos|`: **`0.046 / 0.082 / 0.117 / 0.206`** (`b0..b3`); row norms **`1.41–2.28`**.
- Normalized Shannon routing entropy `H / ln(6)`: **`0.686 / 0.700 / 0.863 / 0.914`** (`b0..b3`) — **`23/24` experts active `>1%`**, **`24/24` non-zero** after 40,000 pure-GAN steps.

### Inline Declarative HNDL Architecture Specs
Compiled with **[HNDL](https://github.com/HyperGAN/HNDL)** (`pip install hndl>=0.19.1`, MIT license):

**Generator (`src/unjev/hndl_models/hndl/moe_nonorm_vanilla_rope_fullres606_g.hndl`, `d_model=256, heads=4, shared_ffn=384, routed_ffn=384, experts=6, top_k=2`):**
```python
# unjev/sm Iter 5 — Vanilla Unmasked 1D-RoPE Pure NoNorm GELU-MoE Generator Backbone (FullRes-606/610, 4 Layers)
# Follows HyperGAN canonical CIFAR NoNorm-MoE pattern with 1D RoPE (`rope=True`): plain unmasked `attention(h, ...)`
# hitting FlashAttention SDPA fast path, STRICTLY ZERO norms (no layer_norm, rms_norm, qk_norm="none"), linear-growth
# GELU Shared FFN + sigmoid-routed MLP-GELU MoE (bounded (0,1) gates, zero aux loss).
# Sequence: [z_tok(1), ans_tok(1), hist(0|4), spatial_30x18(540), txt(64)] = 606 or 610 tokens, width D=${d_model}.
# Input port:   tokens[B, T, D]:float32  (NO mask port — padded slots use learned zero-norm <PAD> embeddings)
# Output port:  out[B, T, D]:float32

h = tokens

# Block 0
b0_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b0_attn")
h = add(h, b0_att, name="b0_attn_res")
b0_sh = feed_forward(h, ${shared_ffn}, activation="gelu", dropout=0.0, name="b0_shared_ffn")
b0_moe = moe(h, experts=${experts}, hidden=${routed_ffn}, top_k=${top_k}, expert_kind="mlp", activation="gelu", scoring="sigmoid", name="b0_moe_ffn")
h = add(h, add(b0_sh, b0_moe, name="b0_ffn_sum"), name="b0_ffn_res")

# Block 1
b1_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b1_attn")
h = add(h, b1_att, name="b1_attn_res")
b1_sh = feed_forward(h, ${shared_ffn}, activation="gelu", dropout=0.0, name="b1_shared_ffn")
b1_moe = moe(h, experts=${experts}, hidden=${routed_ffn}, top_k=${top_k}, expert_kind="mlp", activation="gelu", scoring="sigmoid", name="b1_moe_ffn")
h = add(h, add(b1_sh, b1_moe, name="b1_ffn_sum"), name="b1_ffn_res")

# Block 2
b2_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b2_attn")
h = add(h, b2_att, name="b2_attn_res")
b2_sh = feed_forward(h, ${shared_ffn}, activation="gelu", dropout=0.0, name="b2_shared_ffn")
b2_moe = moe(h, experts=${experts}, hidden=${routed_ffn}, top_k=${top_k}, expert_kind="mlp", activation="gelu", scoring="sigmoid", name="b2_moe_ffn")
h = add(h, add(b2_sh, b2_moe, name="b2_ffn_sum"), name="b2_ffn_res")

# Block 3
b3_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b3_attn")
h = add(h, b3_att, name="b3_attn_res")
b3_sh = feed_forward(h, ${shared_ffn}, activation="gelu", dropout=0.0, name="b3_shared_ffn")
b3_moe = moe(h, experts=${experts}, hidden=${routed_ffn}, top_k=${top_k}, expert_kind="mlp", activation="gelu", scoring="sigmoid", name="b3_moe_ffn")
out = add(h, add(b3_sh, b3_moe, name="b3_ffn_sum"), name="b3_ffn_res")
```

**Critic (`src/unjev/hndl_models/hndl/dense_nonorm_vanilla_rope_fullres606_d.hndl`, `d_cond=256, heads=4, ffn_dim=768`):**
```python
# unjev/sm Iter 5 — CIFAR-Aligned Pure Dense 1D-RoPE Zero-Norm Critic Conditioning Backbone (FullRes-605/609, 3 Layers)
# Follows HyperGAN canonical CIFAR NoNorm dense `nonorm_block` with 1D RoPE (`rope=True`): plain unmasked
# `attention(h, ...)` hitting FlashAttention SDPA fast path + single dense `feed_forward(h, ${ffn_dim}, activation="gelu", dropout=0.0)`
# (mlp_ratio=3, ZERO MoE/routers, ZERO norms, ZERO attention mask, fwAD-exact < 1e-10!).
# Sequence: [ans_tok(1), hist(0|4), spatial_30x18(540), txt(64)] = 605 or 609 tokens, width D=${d_cond}.
# Input port:   tokens[B, T, D]:float32  (NO mask port — padded slots use learned zero-norm <PAD> embeddings)
# Output port:  out[B, T, D]:float32

h = tokens

# Block 0
b0_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b0_attn")
h = add(h, b0_att, name="b0_attn_res")
b0_ffn = feed_forward(h, ${ffn_dim}, activation="gelu", dropout=0.0, name="b0_ffn")
h = add(h, b0_ffn, name="b0_ffn_res")

# Block 1
b1_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b1_attn")
h = add(h, b1_att, name="b1_attn_res")
b1_ffn = feed_forward(h, ${ffn_dim}, activation="gelu", dropout=0.0, name="b1_ffn")
h = add(h, b1_ffn, name="b1_ffn_res")

# Block 2
b2_att = attention(h, heads=${heads}, dropout=0.0, bias=True, qk_norm="none", rope=True, name="b2_attn")
h = add(h, b2_att, name="b2_attn_res")
b2_ffn = feed_forward(h, ${ffn_dim}, activation="gelu", dropout=0.0, name="b2_ffn")
out = add(h, b2_ffn, name="b2_ffn_res")
```

---

## ParticleStream, Episode Memory & GAIL Support

| Feature | Active in `difflabai/unjev-poc` (`wait-v6@40k`)? | Supported in [`difflabai/unjev`](https://github.com/difflabai/unjev) Codebase? |
| --- | --- | --- |
| **[ParticleStream](https://github.com/HyperGAN/ParticleStream)** (`stateful_unified_v20` + `episode_stream`) | No — trained with standard i.i.d. ParticleGAN `unified_v20` so inference depends **only on PyPI `hypergan` + `particlegan` + `hndl`**. | **Yes** — `SmHyperGANData(sampling="episode_stream")` + [`HyperGAN-ParticleStream`](https://github.com/HyperGAN/HyperGAN-ParticleStream) (`configs/unjev_md_9b_bakeoff_stream_*.toml`; `+4.20 pts` mean `K=16D` / `+11.08 pts` on `ScreenSpot-v2` in 5k bakeoff, [`docs/PARTICLESTREAM_BAKEOFF.md`](https://github.com/difflabai/unjev/blob/main/docs/PARTICLESTREAM_BAKEOFF.md)). |
| **`H=4` Action History (`ActionHistoryEncoder`)** | **Yes (active)** — encodes `[a_{t-1}..a_{t-4}]` with 2D Fourier xy PE & span-pooled `h_txt` tokens during live rollouts. | **Yes** (`src/unjev/hndl_models/history.py`). |
| **Functional Episode Memory (`UnjevEpisodeMemoryModule`)** | No (`stream_context_dim = 0`, `0` extra params). | **Yes** (`src/unjev/hndl_models/stream_memory.py`, `+608,256` zero-norm params, `stream_context_dim = 256`) backed by ParticleStream's pure-functional `FunctionalCausalStateMemory` / `FunctionalFastWeightMemory`; auto-loaded and episode-threaded by `ArenaAgent`. |
| **GAIL / Adversarial Imitation Learning** | **Offline adversarial imitation** via pure 2-loss ParticleGAN (`G(s, z) -> a` vs `D(s, a)`, zero BC loss, zero online RL rollouts; `prior_manipulator = "none"`). | Direct-gradient offline cousin of [Ho & Ermon (2016) GAIL](https://arxiv.org/abs/1606.03476); explicit stateful GAIL prior modulation (`VectorGAILConditionalPrior`, `particlestream:gail_core`) is available in [`ParticleStream`](https://github.com/HyperGAN/ParticleStream) + [`HyperGAN-ParticleStream`](https://github.com/HyperGAN/HyperGAN-ParticleStream). |

> **Federated GAN & ParticleStream Writeup:** For the full deep dive on sequence-ordered episode streaming (`+4.20 pts` mean `K=16D` across all 6 offline tests with zero extra parameters) and 2-GPU federated async-sync training (`2.00×` throughput, `ρ = 0.9779`, `1.03 pp` max drawdown), read [**Training Unjev to use a computer with a federated GAN**](https://difflab.ai/news/unjev-federated-gan/) alongside [`docs/PARTICLESTREAM_BAKEOFF.md`](https://github.com/difflabai/unjev/blob/main/docs/PARTICLESTREAM_BAKEOFF.md).

---

## Smooth Training Stability

![Smooth Eval Improvement](./assets/eval_stability.png)

Across **`160` evenly spaced `val_v4` (`n = 4,469`) evaluations** from `step 250 -> 40,000` (`4,000` train logs, **`0` NaNs/Infs**, constant LR, zero normalization layers, zero auxiliary loss):
- `exact_step_match`: **`6.44% -> 66.46%`** (peaks at step `40,000`; Spearman **`ρ = 0.9723`**, max drawdown **`3.00 pp`**; offline `K=16 argmax D`: **`69.14%`**, `pass@16`: **`73.06%`**)
- `action_type_acc`: **`56.90% -> 96.38%`** (**`ρ = 0.9753`**, max DD `3.36 pp`)
- `span_exact`: **`0.00% -> 97.14%`** (`ρ = 0.9278`)
- `click_in_bbox`: **`4.92% -> 49.29%`** (`ρ = 0.9539`)
- `click_l2_center`: **`0.2305 -> 0.1029`** (**`ρ = -0.9619`**)
- `done_acc`: **`9.22% -> 92.91%`** (`ρ = 0.9359`)
- Multi-step horizon exact match: Med **`5.69% -> 79.54%`** (`ρ = 0.9661`), Long **`8.85% -> 76.77%`** (`ρ = 0.9564`), Short **`2.45% -> 35.53%`** (`ρ = 0.9215`)
- ParticleStream 2-GPU federated overlay (`arm-a`, `17` evals `2.5k..42.5k`): **`ρ = 0.9779`**, max drawdown **`1.03 pp`**.

---

## Zero-Leakage Benchmarks & Live NVIDIA NOCA VM Evaluation

| Benchmark | Split Type | Size | `K=1` | `K=16 argmax D` | `pass@16` | Details |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`val_v4`** | Internal val | `4,469` | `66.77%` | **`69.14%`** | `73.06%` | `L2 0.0997`, `span 97.14%`, `wait 98.03%`, `scroll 81.39%`, `key 80.30%`; K=16D S/M/L: `38.99% / 80.94% / 79.62%` |
| **`ScreenSpot-v2`** | **Zero-shot** | `1,272` | `57.23%` | **`65.02%`** | `71.70%` | `L2 0.0548`; Desktop **`65.27%`**, Mobile **`71.46%`**, Web **`57.44%`** (`+7.79 pp` critic lift) |
| **`GUIAct test`** | Official test | `1,767` | `41.88%` | **`45.73%`** | `52.52%` | `L2 0.0845`; `web_single 51.06%`, `web_multi 24.65%` |
| **`OmniAct test`** | **Zero-shot (`md`)** | `1,284` | `29.98%` | **`34.19%`** | `40.65%` | `L2 0.1459`; Web `44.62%`, Desktop `28.64%` |
| **`UI-Vision`** | **Zero-shot desktop** | `1,772` | `7.11%` | **`9.65%`** | `15.63%` | `L2 0.2065` (dense 1080p desktop downscaled to `30×18`) |
| **`browser_holdout`** | Offline OOD | `725` | `62.48%` | **`63.45%`** | `66.90%` | `ood_both 78.43%`, `scroll 97.22%`, `key 100.0%` |
| **Live Chromium** | Closed-loop | `200 eps` | `42.5%` strict / `56.5%` goal | `41.5%` strict / **`56.5%`** goal | — | `100%` `web_settings_multi`, `0%` mine hits |
| **Arena: Chrome Dino** | **Zero-shot** | `3 eps` | — | **`66.7%` win (2/3)** | — | Max `4` cacti, score `850` (avg `630`), `28.3%` `WAIT` |
| **Arena: Minesweeper** | **Zero-shot** | `10 eps` | — | `0%` win (`0%` mines hit) | — | `1.67%` avg cleared, `0/10` mines hit |
| **Arena: Solitaire / Chess / Unseen Web** | **Zero-shot** | `3 / 4 / 5 eps` | — | `62.5%` legal / `<400` Elo / `35.6%` legal | — | Visual grounding without game rules or checkout planning yet |
| **Throughput (`960×576`, RTX A6000)** | End-to-end (`VLM + Head`) | `B=1` | **`5.51 FPS`** (`181.4 ms`) | **`4.91 FPS`** (`203.7 ms`) | — | **`86%–97%`** is frozen 9B VLM (`169.3 ms`); our `19.43M` head runs at **`187 FPS` (`K=1`) / `35.2 FPS` (`K=16D`)** (see below) |

### Latency Breakdown: Frozen 9B VLM vs Our `19.43M` ParticleGAN Head
Nearly all of the `~200 ms` (`~5 FPS`) end-to-end step time comes from the frozen 9B VLM encoder — **our `19.43M` ParticleGAN policy + critic head itself runs in `5.34 ms` (`187.2 FPS`) at `K=1` and `28.38 ms` (`35.2 FPS`) at `K=16 argmax D`** (direct side-by-side CUDA-event timing on RTX A6000, `B=1`, `960×576`, eager `torch.inference_mode()` matching `ArenaAgent`):

| Stage (`B=1`, `960×576`, RTX A6000) | Mean Latency | Throughput | Share (`K=1`) | Share (`K=16D`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Frozen VLM (`Hcompany/Holo-3.1-9B`, 1-pass QKV, BF16)** | **`169.3 ms`** | `5.91 FPS` | **`96.9%`** | **`85.6%`** | Single forward pass, `lm_head` dropped (eager PyTorch, no `causal_conv1d`) |
| **Our Generator Head (`11.90M`, `K=1`, FP32)** | **`5.34 ms`** | **`187.2 FPS`** | **`3.1%`** | — | Isolated 200-iter microbench: `5.78 ms` FP32 / `5.80 ms` BF16 |
| **Our Generator Head (`11.90M`, `K=16`, `chunk=4`, FP32)** | `25.05 ms` | `39.9 FPS` | — | `12.7%` | `16.45 ms` (`60.8 FPS`) w/ single-batch `chunk=16`; `20.75 ms` BF16 (`chunk=4`) |
| **Our Critic Reranker (`7.53M`, `K=16 argmax D`, FP32)** | **`3.32 ms`** | **`300.9 FPS`** | — | **`1.7%`** | Scores all 16 particles + `argmax D` (`3.20 ms` FP32 / `3.23 ms` BF16 isolated) |
| **Our Full Head (`19.43M` G+D, `K=16 argmax D`, FP32)** | **`28.38 ms`** | **`35.2 FPS`** | — | **`14.4%`** | **`24.12 ms` (`41.5 FPS`)** pure BF16; **`19.77 ms` (`50.6 FPS`)** FP32 w/ `chunk=16` |
| **End-to-End Live (`VLM + Head`, `K=1` / `K=16D`)** | `174.6 ms` / `197.6 ms` | `5.73` / `5.06 FPS` | `100%` | `100%` | Audited `eval_sm_holdout.py` suite: `181.4 ms` (`5.51 FPS`) / `203.7 ms` (`4.91 FPS`) |

Swapping the frozen 9B VLM for a lighter or compiled encoder directly unlocks our ParticleGAN head's **`35–187 FPS`** speed.

### Honest Live NVIDIA NOCA VM Findings
Tested live on our standalone Ubuntu 24.04 Xfce4 + Epiphany NOCA `v0.0.1` container (`--post-action-delay 0.3 --clear-before-type`, `K=16 argmax D`, `0` rejected actions, `~200 ms/step`):
- **Worked live (`3/12` passed on `wait-v6@40k`):** Completed a real multi-step web form inside live Epiphany (`"Type 'hello world' into the search box and click Submit"` -> `CLICK -> TYPE("hello world") -> CLICK(Submit)` -> `SUBMITTED: hello world`), and launched Epiphany from the bottom Xfce4 dock in **2/2** runs (step-0 hits on the globe icon).
- **Observed failure modes:** `10–35 px` inward Y-axis bias near top/bottom screen edges (`y=497..525` vs bottom dock `y=530..572`), prompt quoting sensitivity for `TYPE` vs `CLICK`, click-looping inside the Epiphany address bar without transitioning to `TYPE` + `KEY(enter)`, and no `DONE` termination on pure desktop tasks.

---

## Training Constraints & Limitations

1. **`960×576` Single-Frame Grid (`30×18`, `32 px` cells):** Downscaling `1920×1080` produces a `64 px` effective stride, degrading dense desktop controls (`UI-Vision` `9.65%`). Run NOCA at `--resolution 960x576`.
2. **100% Single-Step `CLICK`-Only Desktop Data:** All `17,631` real desktop rows in `train_v4` (`os_atlas_linux`, `aria_ui_ubuntu`, `os_atlas_macos`) have `horizon_len = 1` and `CLICK`-only labels — zero multi-step OS workflows or desktop `DONE` examples.
3. **Action-Only History (`H = 4`):** No multi-frame visual history or previous screenshots (`stream_context_dim = 0`).
4. **Locked 6-Action / 6-Key Schema (`D = 143`):** Only left `click`, extractive `type`, vertical `scroll`, `key` (`enter`, `tab`, `escape`, `backspace`, `back`), `wait`, and `done`. No right/double-click, drag, hover, modifier hotkeys, or arrow keys.
5. **Extractive-Only `TYPE` (`<= 63` instruction tokens):** Typed strings must appear verbatim in the first 63 tokens of `instruction`.

---

## Training Data, Upstream Licenses & Ecosystem

- **Public QKV Cache:** [`martyn/unjev-md-qkv-cache`](https://huggingface.co/datasets/martyn/unjev-md-qkv-cache) (**Apache-2.0**, `138.5 GB`, `v1`/`v2` caches + all 5 zero-leakage holdouts; synthetic `v3`/`v4` Playwright/game augmentations used for `wait-v6` reproduce via [`scripts/augment_md_v3.py`](https://github.com/difflabai/unjev/blob/main/scripts/augment_md_v3.py) & [`scripts/augment_md_v4.py`](https://github.com/difflabai/unjev/blob/main/scripts/augment_md_v4.py)).
- **Base & Lineage VLMs:** [`Hcompany/Holo-3.1-9B`](https://huggingface.co/Hcompany/Holo-3.1-9B) (Apache-2.0) and [`OmniJev/OneJev1.6`](https://huggingface.co/OmniJev/OneJev1.6-9B) (`0.8B`/`4B`/`9B`, Apache-2.0).
- **VM & Training Stack:** [NVIDIA NOCA](https://github.com/NVIDIA/NOCA) (Apache-2.0), [HyperGAN](https://github.com/HyperGAN/HyperGAN) (MIT), [ParticleGAN](https://github.com/HyperGAN/ParticleGAN) (MIT), [HNDL](https://github.com/HyperGAN/HNDL) (MIT), [ParticleStream](https://github.com/HyperGAN/ParticleStream) & [HyperGAN-ParticleStream](https://github.com/HyperGAN/HyperGAN-ParticleStream) (plugin: MIT).
- **Upstream Datasets:** [OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data) (Apache-2.0), [Aria-UI](https://huggingface.co/datasets/Aria-UI/Aria-UI_Data) (Apache-2.0), [GUIAct](https://huggingface.co/datasets/yiye2023/GUIAct) (Apache-2.0), [Aguvis](https://huggingface.co/datasets/xlangai/aguvis-stage2) (Apache-2.0), [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) (Apache-2.0, holdout only), [OmniAct](https://huggingface.co/datasets/Writer/omniact) (MIT, holdout only), [UI-Vision](https://huggingface.co/datasets/ServiceNow/ui-vision) (MIT, holdout only).

---

## Contributing, Compute Sponsorship & Citation

We welcome open-source contributors and **compute sponsors / research partners** to help train the next-generation pure-GAN desktop agent on multi-step NOCA VM trajectories, expanded action spaces (right/double-click, drag, hotkeys, generative typing), higher-resolution displays, and long-horizon functional episode memory! Join us at [`github.com/difflabai/unjev`](https://github.com/difflabai/unjev) or reach out for compute sponsorship at [martyn@difflab.ai](mailto:martyn@difflab.ai?subject=Unjev%20compute%20sponsorship).

**License:** Apache-2.0 (see `LICENSE` and `NOTICE`).

```bibtex
@software{difflabai_unjev_2026,
  title   = {unjev: Pure-GAN Computer-Use Policy on NVIDIA NOCA},
  author  = {Differential AI Lab},
  year    = {2026},
  url     = {https://github.com/difflabai/unjev},
  note    = {Model weights: https://huggingface.co/difflabai/unjev-poc}
}
```
