# unjev — Pure-GAN Computer-Use Policy on NVIDIA NOCA

[![Blog Post](https://img.shields.io/badge/Blog-Training_Unjev_with_a_Federated_GAN-FF6B35.svg)](https://difflab.ai/news/unjev-federated-gan/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/Hugging_Face-difflabai%2Funjev--poc-yellow.svg)](https://huggingface.co/difflabai/unjev-poc)
[![Interactive Space](https://img.shields.io/badge/HF_Space-difflabai%2Funjev--poc--demo-10B981.svg)](https://huggingface.co/spaces/difflabai/unjev-poc-demo)
[![Training Cache](https://img.shields.io/badge/Dataset-martyn%2Funjev--md--qkv--cache-green.svg)](https://huggingface.co/datasets/martyn/unjev-md-qkv-cache)
[![NVIDIA NOCA](https://img.shields.io/badge/VM_Layer-NVIDIA_NOCA-76B900.svg)](https://github.com/NVIDIA/NOCA)
[![HNDL](https://img.shields.io/badge/Architecture_DSL-HNDL_(MIT)-8A2BE2.svg)](https://github.com/HyperGAN/HNDL)

**Read the blog post:** [**Training Unjev to use a computer with a federated GAN**](https://difflab.ai/news/unjev-federated-gan/) · **Interactive Space:** [`difflabai/unjev-poc-demo`](https://huggingface.co/spaces/difflabai/unjev-poc-demo) · **Model Weights:** [`difflabai/unjev-poc`](https://huggingface.co/difflabai/unjev-poc) · **Training Cache:** [`martyn/unjev-md-qkv-cache`](https://huggingface.co/datasets/martyn/unjev-md-qkv-cache)

> [!WARNING]
> **Research Proof of Concept (POC) — Not for Production Use.**
> `difflabai/unjev` and [`difflabai/unjev-poc`](https://huggingface.co/difflabai/unjev-poc) demonstrate that an ultratiny (`19.43M`-parameter), strictly normalization-free pure GAN trained with **zero RL rewards** and **zero supervised action loss** can control real web apps, unseen games, and a live Linux desktop VM at `~5 actions/second` end-to-end — where **`86%–97%` (`169.3 ms`) is the frozen 9B VLM encoder** and **our `19.43M` policy head itself runs in `5.34 ms` (`187 FPS`) at `K=1` and `28.38 ms` (`35.2 FPS`) at `K=16 argmax D`**. It is an early research artifact with clear, documented limits (see [Training Constraints & Known Limits](#training-constraints--known-limits)).
>
> **Safety:** Run live computer-use evaluations **strictly inside the isolated NVIDIA NOCA VM container** (`scripts/launch_noca_vm.sh`) — **never** point `unjev` at a host desktop or any session with logged-in accounts, credentials, or personal files. Note that the disposable container sets `WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS=1` (alongside `WEBKIT_DISABLE_DMABUF_RENDERER=1`) solely so Epiphany (WebKitGTK 2.44+) renders under software TigerVNC in rootless Podman; this is strictly container-only dev/POC hygiene.

<p align="center">
  <a href="https://huggingface.co/difflabai/unjev-poc/resolve/main/assets/demo.mp4">
    <img src="assets/demo_poster.png" alt="unjev-poc Live NVIDIA NOCA VM Demo — click to watch the full 59s 1080p demo video" width="100%">
  </a>
  <br>
  <em>
    <a href="https://huggingface.co/difflabai/unjev-poc/resolve/main/assets/demo.mp4">Watch the full 59-second 1080p demo video on Hugging Face</a>
    (live NVIDIA NOCA Ubuntu 24.04 desktop control, zero-shot ScreenSpot-v2 <code>K=16 argmax D</code> rescues, Chrome Dino, 6x6 Minesweeper, Playwright self-correction, training stability, and real failure modes).
  </em>
</p>

---

## Highlights

- **Ultratiny Pure-GAN Policy & Critic (`19.43M` trainable params):** A **`11.90M`** (`8.74M` active/token) Zero-Norm Sigmoid-MoE Generator + **`7.53M`** Zero-Norm Dense Critic (+ `2.10M` learned particle prior; **`86.4 MB`** EMA inference bundle at [`difflabai/unjev-poc`](https://huggingface.co/difflabai/unjev-poc)) conditioned on a single forward pass of frozen [`Hcompany/Holo-3.1-9B`](https://huggingface.co/Hcompany/Holo-3.1-9B) (no autoregressive token decoding).
- **Zero Supervised Action Loss, Zero RL, Zero Normalization Layers:** Trained strictly with the 2-loss [ParticleGAN](https://github.com/HyperGAN/ParticleGAN) `unified_v20` adversarial + prior objective (`fwAD`-exact critic, `0` `LayerNorm`/`RMSNorm`/`BatchNorm`/`QK-Norm`/`AdaLN` anywhere in G or D).
- **Fast `19.43M` Policy & Critic Head (`187 FPS` `K=1`, `35.2 FPS` `K=16 argmax D`):** Instead of emitting one blind guess, the generator proposes `K=16` candidate actions in parallel and the adversarial critic selects `argmax D(s, a)` in just **`3.32 ms` (`300.9 FPS`)** — rescuing misses on unseen interfaces (`57.23% -> 65.02%` on zero-shot ScreenSpot-v2, `71.70%` `pass@16`). On a single RTX A6000, our `11.90M` Generator runs in **`5.34 ms` (`187.2 FPS`)** at `K=1` and our `19.43M` G+D head runs in **`28.38 ms` (`35.2 FPS`; `24.12 ms` / `41.5 FPS` BF16)** at `K=16` — meaning **`85.6%–96.9%` (`169.3 ms`)** of the `~5 FPS` (`174.6–203.7 ms/step`) end-to-end latency is the frozen `Holo-3.1-9B` VLM encoder, not our policy head.
- **Standalone NVIDIA NOCA VM Integration:** Connects directly to [NVIDIA NOCA](https://github.com/NVIDIA/NOCA)'s Apache-2.0 target-side `computer_controller` and `terminal_controller` HTTPS services inside an isolated Ubuntu 24.04 Xfce4 container — zero OpenShell, Multipass, or LLM router overhead (see [`docs/NOCA_VM.md`](docs/NOCA_VM.md)).
- **Smooth, Monotonic Adversarial Training:** Across `160` validation evaluations over `40,000` constant-LR steps (`4,000` train logs, `0` NaNs/Infs), `val_v4` exact step match climbs smoothly from **`6.44% -> 66.46%`** (Spearman **`ρ = 0.9723`**, max drawdown `3.00 pp`; **`69.14%`** at `K=16 argmax D`).
- **Open-Source End-to-End:** Apache-2.0 code & weights, public `138.5 GB` Apache-2.0 QKV cache ([`martyn/unjev-md-qkv-cache`](https://huggingface.co/datasets/martyn/unjev-md-qkv-cache)), and 100% Apache-2.0 / MIT upstream datasets and dependencies.

> [!NOTE]
> **Compute sponsorship:** We’re looking for GPU credits for the next Unjev run: train on multi-step desktop tasks, then measure how often it finishes whole workflows on apps it hasn’t seen. Reach out at [martyn@difflab.ai](mailto:martyn@difflab.ai?subject=Unjev%20compute%20sponsorship).

---

## Quickstart (Live NVIDIA NOCA VM in 3 Commands)

### Hardware & System Requirements
- **GPU:** Single NVIDIA GPU with **~18–20 GB VRAM** (frozen BF16 `Hcompany/Holo-3.1-9B` with `lm_head` dropped uses `~15.6 GiB` + `19.43M` policy/critic & activations; runs at `~5 FPS` on an RTX A6000).
- **Container Runtime:** Rootless **Podman** (tested on Fedora with SELinux Enforcing + Wayland) or **Docker** with ~2 GiB free disk space for the CPU-rendered Ubuntu 24.04 + Xfce4 + TigerVNC + NVIDIA NOCA `v0.0.1` container.
- **Python:** Python `3.11+` (`torch>=2.13` recommended for HNDL grouped-GEMM MoE).

### 1. Install `unjev`
```bash
git clone https://github.com/difflabai/unjev.git && cd unjev && pip install -e .
```

### 2. Launch the Isolated Standalone NVIDIA NOCA VM (`960x576` Native Geometry)
```bash
./scripts/launch_noca_vm.sh --resolution 960x576
```
*(Pass `--build` on first run to build the local Ubuntu 24.04 + Xfce4 + SHA-256-verified NOCA `v0.0.1` controller image. Optional live browser preview via noVNC is bound strictly to `http://127.0.0.1:6080`.)*

### 3. Run `difflabai/unjev-poc` Live Against the VM
```bash
python scripts/run_noca_vm.py \
  --hf-repo difflabai/unjev-poc \
  --url https://127.0.0.1:8000 \
  --ca-cert "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/ca.crt" \
  --token-file "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/token" \
  --instruction "Type 'hello world' into the search box and click Submit" \
  --clear-before-type \
  --save-video noca_demo.mp4
```

### CPU-Only VM Health Check (No GPU / No PyTorch Required)
Verify TLS, bearer authentication, X11 capture capabilities, and `960x576` native resolution before loading the VLM:
```bash
python scripts/run_noca_vm.py \
  --url https://127.0.0.1:8000 \
  --ca-cert "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/ca.crt" \
  --token-file "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state/token" \
  --health-check
```

Stop the container cleanly when done: `./scripts/launch_noca_vm.sh --stop`. For KVM/libvirt BYOVM, Multipass, `--task-file` suites, and `--with-terminal` reset/check hooks, see [`docs/NOCA_VM.md`](docs/NOCA_VM.md).

---

## Architecture: Zero-Norm Autobalancing MoE Transformer + HNDL

### End-to-End Pipeline
1. **Single-Pass Frozen VLM QKV Extraction (`src/unjev/vlm/qkv_encoder.py`):**
   A `960x576` RGB frame (`5:3` aspect ratio; non-5:3 displays are automatically letterboxed and inverse-unmapped) and natural-language instruction run through **one** forward pass of frozen [`Hcompany/Holo-3.1-9B`](https://huggingface.co/Hcompany/Holo-3.1-9B) (Qwen3.5 architecture, `D=4096`, `lm_head` dropped at load). Lightweight forward pre-hooks on all 8 full-attention layers (`8 layers × 16 heads = 128` channels) extract zero-centered cross-modal `Q_ans @ K_vis^T * scaling` grounding maps at the final `(` assistant prompt token:
   - `attn_grid`: `[B, 540, 128]` (`18×30` visual token grid, `32px` stride)
   - `h_vis_grid`: `[B, 135, 4096]` (`9×15`, `2×2` avg-pooled L=0 visual features, unit-RMS)
   - `h_txt`: `[B, 64, 4096]` (index `0 = <NONE>`, tokens `1..63` = exact instruction token offsets, exact `0.0` pad) + `txt_mask`
   - `h_ans`: `[B, 4096]` (decision hidden state at the final `(` token, unit-RMS)
   - **Zero-Norm VLM Input Hygiene:** Smooth elementwise softcap `3 * tanh(x / 3)` on raw `h_vis_grid`, masked `h_txt`, and `h_ans` (preserving exact `0.0` pad invariance), plus `attn_in = cat([(attn - mean)/2.65, softcap(softmax(attn) * 20, 3.0)])` while G's fixed VLM spatial centroids and peak confidences use raw uncapped `softmax(attn)`.

2. **`FullRes-610` Generator & `FullRes-609` Critic (`src/unjev/hndl_models/nonorm.py`):**
   Strictly **zero normalization layers** anywhere in G or D. Padded text/history slots use learned `<PAD>` embeddings so both backbones execute plain unmasked 1D-RoPE `scaled_dot_product_attention` on FlashAttention SDPA fast paths.

| Component (`difflabai/unjev-poc`, `wait-v6 @ step 40,000`) | Total Params | Active / Token | Key Details |
| --- | ---: | ---: | --- |
| **Generator (`UnjevSmHndlNoNormFullRes610Generator`)** | **11,898,385** (`11.90M`) | **8,742,417** (`8.74M`) | `seq=610`: `[z(1), ans(1), hist(4), spatial_30x18(540), txt(64)]`, `d_model=256`, `4` heads (`d_head=64`) |
| ↳ Input tokenizers + `H=4` `ActionHistoryEncoder` | 3,417,088 | 3,417,088 | `vis`/`txt`/`ans` projections (`4096->256`), `attn_full_proj`, `z_proj(128->256)`, `history_encoder` (`144,896`), `<PAD>` embs |
| ↳ **4L HNDL Zero-Norm MoE Backbone** | **6,581,760** | 3,425,792 | 4× (`1D-RoPE attention` + parallel `shared_ffn(384)` GELU + `moe(6 experts × 384, top_k=2, sigmoid)` GELU) |
| ↳ 2L Zero-Norm Cross-Attn Readout + Unbounded ByteGAN Heads | 1,899,537 | 1,899,537 | 2 dense cross-attn blocks (`ffn=768`, `0` RoPE) querying `[q_xy, q_act]` -> **100% unbounded `nn.Linear`** `D=143` action vector |
| **Critic (`UnjevSmHndlNoNormFullRes609Critic`)** | **7,527,809** (`7.53M`) | **7,527,809** (`7.53M`) | `seq=609`: `[ans(1), hist(4), spatial_30x18(540), txt(64)]`, `d_cond=256`, `4` heads, **0 MoE, 0 norms** |
| ↳ Conditioning tokenizers + `H=4` `ActionHistoryEncoder` | 3,383,808 | 3,383,808 | Primal scene-cached (`_SCENE_COND_CACHE`) + exact periodic batch dedup inside penalty |
| ↳ **3L HNDL Dense Backbone** | **1,972,224** | 1,972,224 | 3× (`1D-RoPE attention` + dense GELU `feed_forward(768)`) strictly on primal scene tokens |
| ↳ `fwAD`-Exact Action Scoring Trunk | 2,171,777 | 2,171,777 | Balanced linear action embs + 3-scale Gaussian cursor readout (`σ=0.045, 0.11, 0.26`) + span pool -> 3 `_ZeroNormResBlock(384)` -> scalar logit |
| **Learned Particle Prior** (`unified_v20`) | **2,097,152** (`2.10M`) | — | `16,384 × 128` learnable latent table (`z_dim=128`) + moment-tether stats |
| **Total (`G + D` / `G + D + Prior`)** | **19.43M / 21.52M** | — | Standalone EMA G+D+Prior `model.pt` bundle: **`86.4 MB`** (`86,430,987 B`) |

3. **Pure 2-Loss ParticleGAN (`unified_v20`) & `fwAD`-Exact Critic:**
   - **Strictly 2 losses (`adversarial` weight=1.0, penalty=1.0 + `prior`):** Zero supervised cross-entropy, L1/MSE, or action-matching auxiliary losses. Unbounded `nn.Linear` generator heads target finite action coordinates (`{0, 1}`, `[-1, 1]`), avoiding `softmax`/`tanh` saturation under norm-less training.
   - **`fwAD`-Exact Critic:** The 3L transformer conditioning encoder runs strictly on primal (action-independent) scene tokens with zero dual tangents. Candidate actions enter exclusively through `C^∞` linear embeddings, fixed-coordinate 3-scale Gaussian softmax cursor kernels (zero `F.grid_sample`), span dot products, and 3 zero-norm GELU residual blocks — giving `< 1e-10` float64 forward-mode AD JVP parity for `unified_v20`'s 1st-order `fwAD` R1/R2 penalty (`0` `autograd.grad` calls).

### How the Autobalancing MoE Balances Experts (Zero Aux Loss)
Unlike conventional MoE transformers that bolt on an auxiliary load-balancing loss (or a separate dynamic bias-drift controller), `unjev`'s HNDL `MixtureOfExperts` operator itself has **no auxiliary loss and no dynamic router bias loop**. Expert load stays organically balanced across 40,000 pure-GAN steps through a **3-part architectural + optimizer synergy**:

1. **Parallel Shared Dense GELU FFN (`shared_ffn = 384`):** 100% of tokens flow through the shared dense FFN from step 0, absorbing common DC / mean-field visual-linguistic features so routed experts do not collapse onto a single generalist.
2. **Bias-Free Top-2 Sigmoid Affinity Routing (`scoring = "sigmoid"`):**
   ```text
   logits  = x @ W_r.T                           # [N, 6], bias-free router (W_r in R^{6 x 256})
   v, idx  = topk(logits, k=2)                   # top-2 experts per token
   w       = sigmoid(v) / clamp(sum(sigmoid(v)), min=1e-4)
   out     = shared_ffn(x) + sum_{j=1..2} w_j * expert[idx_j](x)
   ```
   Removing router bias prevents constant offset capture; normalizing bounded `(0, 1)` sigmoid affinities avoids softmax exponential winner-take-all suppression while preserving linear-growth `O(||h||)` geometry without LayerNorm (avoiding norm-less SwiGLU's `O(||h||^4)` R1 cliff).
3. **Exact FP32 Quintic Newton-Schulz Polar Orthogonalization (`UnifiedV20Optimizer`):** Every 2D generator matrix with `min(rows, cols) >= 2` — including `router.weight` (`6 × 256`, `m = 6 <= 256`) — receives exact FP32 5-step Quintic Polar Orthogonalized (`U V^T`) updates on every step, spectrally equalizing all 6 router hyperplanes so they remain nearly orthogonal and isotropic in norm.

**Measured Checkpoint Diagnostics (`difflabai/unjev-poc`, `wait-v6 @ step 40,000`, 16 real `ScreenSpot-v2` scenes = `9,760` tokens/layer):**
- Router hyperplane off-diagonal mean `|cos|`: **`0.046` (`b0`) / `0.082` (`b1`) / `0.117` (`b2`) / `0.206` (`b3`)**, with balanced row norms **`1.41–2.28`**.
- Normalized Shannon routing entropy `H / ln(6)`: **`0.686` (`b0`) / `0.700` (`b1`) / `0.863` (`b2`) / `0.914` (`b3`)** — **`23/24` experts active `>1%`** and **`24/24` non-zero** with strictly zero load-balancing loss.

### Inline Declarative HNDL Architecture Definitions
Both backbones are defined in **[HNDL](https://github.com/HyperGAN/HNDL)** (`pip install hndl>=0.19.1`, MIT license) — a declarative neural-network DSL with static shape resolution, fused QKV packing, and `torch._grouped_mm` MoE dispatch. Below are the exact files compiled by `unjev`:

<details open>
<summary><strong>Generator Backbone — <code>src/unjev/hndl_models/hndl/moe_nonorm_vanilla_rope_fullres606_g.hndl</code></strong> (<code>d_model=256, heads=4, shared_ffn=384, routed_ffn=384, experts=6, top_k=2</code>)</summary>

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

</details>

<details>
<summary><strong>Critic Conditioning Backbone — <code>src/unjev/hndl_models/hndl/dense_nonorm_vanilla_rope_fullres606_d.hndl</code></strong> (<code>d_cond=256, heads=4, ffn_dim=768</code>)</summary>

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

</details>

---

## ParticleStream, Episode Memory & GAIL Support

| Capability | Status in `difflabai/unjev-poc` (`wait-v6@40k`) | Status in `unjev` Codebase & Ecosystem |
| --- | --- | --- |
| **[ParticleStream](https://github.com/HyperGAN/ParticleStream) (`stateful_unified_v20` + `episode_stream`)** | Trained with standard i.i.d. ParticleGAN `unified_v20` so inference requires **only PyPI `hypergan` + `particlegan` + `hndl`**. | **Fully supported** via `SmHyperGANData(sampling="episode_stream")` (`src/unjev/sm_bridge/data.py`), [`HyperGAN-ParticleStream`](https://github.com/HyperGAN/HyperGAN-ParticleStream), and configs `configs/unjev_md_9b_bakeoff_stream_*.toml`. |
| **`H=4` Action History (`ActionHistoryEncoder`)** | **Active** (`src/unjev/hndl_models/history.py`): encodes `[a_{t-1}..a_{t-4}]` with matching 2D Fourier xy PE & span-pooled `h_txt` tokens during live rollouts. | **Fully supported** across all `FullRes-610/609` models and `RollingActionHistoryBuffer`. |
| **Functional Episode Memory (`UnjevEpisodeMemoryModule`)** | **Disabled** (`stream_context_dim = 0`, `0` extra params) in `wait-v6@40k`. | **Fully supported** (`src/unjev/hndl_models/stream_memory.py`, `+608,256` zero-norm params, `stream_context_dim = 256`) wrapping ParticleStream's pure-functional `FunctionalCausalStateMemory` / `FunctionalFastWeightMemory`; `ArenaAgent` auto-loads and threads detached `mem_state` per episode. |
| **GAIL / Adversarial Imitation Learning** | **Offline adversarial imitation** via pure 2-loss ParticleGAN (`G(s, z) -> a` vs `D(s, a)` on expert trajectories, zero supervised BC loss, zero online RL rollouts; `prior_manipulator = "none"`). | Closely related to [Ho & Ermon (2016) GAIL](https://arxiv.org/abs/1606.03476) without online policy-gradient rollouts; explicit stateful GAIL prior modulation (`VectorGAILConditionalPrior`, `defaults = "particlestream:gail_core"`) is available via [`ParticleStream`](https://github.com/HyperGAN/ParticleStream) + [`HyperGAN-ParticleStream`](https://github.com/HyperGAN/HyperGAN-ParticleStream). |

In our controlled 5,000-step bakeoff ([`docs/PARTICLESTREAM_BAKEOFF.md`](docs/PARTICLESTREAM_BAKEOFF.md)), chronological parallel-episode streaming (`sampling = "episode_stream"`, `B=64`, `0` extra parameters) beat i.i.d. random sampling on **6/6 offline splits** (`+4.20 pts` mean `K=16D`, including `+11.08 pts` on zero-shot `ScreenSpot-v2`), and scaled 2-GPU federated async-sync (`arm-a`) at `2.00×` throughput with `ρ = 0.9779` and `1.03 pp` max drawdown. We chose `wait-v6 @ step 40,000` for `difflabai/unjev-poc` because it has the complete audited zero-leakage holdout + live Chromium + 5-suite Arena + live NOCA VM evaluation suite and installs cleanly from PyPI with zero unreleased plugins.

> **Federated GAN & ParticleStream Writeup:** Read the full story — [**Training Unjev to use a computer with a federated GAN**](https://difflab.ai/news/unjev-federated-gan/) — covering sequence-ordered episode streaming, 2-GPU federated async-sync training, and the trade-offs behind `difflabai/unjev-poc`.

---

## Smooth Adversarial Training Stability

![Smooth Pure-GAN Eval Improvement and Stability](assets/eval_stability.png)

Pure-GAN training with zero normalization layers and zero supervised auxiliary losses remained strictly finite and monotonic across the entire `40,000`-step constant-LR schedule (`4,000` train log records, **`0` NaNs/Infs**, `160` evenly spaced evaluations on `val_v4`, `n = 4,469`):

| Metric (`val_v4`, `n = 4,469`, `160` evals `step 250 -> 40,000`) | Start (`step 250`) | End / Peak (`step 40,000`) | Spearman `ρ` | Max Drawdown |
| --- | ---: | ---: | ---: | ---: |
| `exact_step_match` (`K=1`) | `6.44%` | **`66.46%`** *(offline `K=16D`: **`69.14%`**, `pass@16`: **`73.06%`**)* | **`0.9723`** | `3.00 pp` |
| `action_type_acc` (`6`-class) | `56.90%` | **`96.38%`** | **`0.9753`** | `3.36 pp` |
| `span_exact` (extractive `TYPE`) | `0.00%` | **`97.14%`** | `0.9278` | — |
| `click_in_bbox` (`K=1`) | `4.92%` | **`49.29%`** | `0.9539` | `4.12 pp` |
| `click_l2_center` (lower is better) | `0.2305` | **`0.1029`** | **`-0.9619`** | — |
| `done_acc` | `9.22%` | **`92.91%`** | `0.9359` | — |
| Horizon Exact (`Med` / `Long` / `Short`) | `5.69%` / `8.85%` / `2.45%` | **`79.54%`** / **`76.77%`** / **`35.53%`** | `0.966` / `0.956` / `0.922` | — |
| *ParticleStream 2-GPU Federated Overlay (`arm-a`, 17 pts `2.5k..42.5k`)* | `28.73%` (`2.5k`) | `66.48%` (`42.5k`, peak `66.57%`) | **`0.9779`** | **`1.03 pp`** |

---

## Benchmarks & Live NVIDIA NOCA VM Evaluation

### Audited Zero-Leakage Scorecard (`difflabai/unjev-poc`, `wait-v6 @ step 40,000`)

| Benchmark / Environment | Split Type | Rows / Episodes | `K=1` | `K=16 argmax D` | `pass@16` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`val_v4`** | Internal val | `4,469` | `66.77%` | **`69.14%`** | `73.06%` | `L2 0.0997`, `span 97.14%`, `wait 98.03%`, `scroll 81.39%`, `key 80.30%`; K=16D S/M/L: `38.99% / 80.94% / 79.62%` |
| **[`ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2)** | **Zero-shot** | `1,272` | `57.23%` | **`65.02%`** | `71.70%` | **`+7.79 pp`** critic lift; `L2 0.0548`; Desktop **`65.27%`**, Mobile **`71.46%`**, Web **`57.44%`** |
| **[`GUIAct test`](https://huggingface.co/datasets/yiye2023/GUIAct)** | Official test | `1,767` | `41.88%` | **`45.73%`** | `52.52%` | `L2 0.0845`; `web_single 51.06%`, `web_multi 24.65%` |
| **[`OmniAct test`](https://huggingface.co/datasets/Writer/omniact)** | **Zero-shot (`md`)** | `1,284` | `29.98%` | **`34.19%`** | `40.65%` | `L2 0.1459`; Web `44.62%`, Desktop `28.64%` |
| **[`UI-Vision`](https://huggingface.co/datasets/ServiceNow/ui-vision)** | **Zero-shot desktop** | `1,772` | `7.11%` | **`9.65%`** | `15.63%` | `L2 0.2065` (dense 1080p desktop widgets downscaled to `30×18` grid) |
| **`browser_holdout`** (offline) | OOD themes/tasks | `725` | `62.48%` | **`63.45%`** | `66.90%` | `ood_both 78.43%`, `scroll 97.22%`, `key 100.0%` |
| **Live Playwright Chromium** | Closed-loop | `200 eps` | `42.5%` strict / `56.5%` goal | `41.5%` strict / **`56.5%`** goal | — | `100%` `web_settings_multi`, `0%` mine hits |
| **Arena: Chrome Dino** | **Zero-shot game** | `3 eps` | — | **`66.7%` win (2/3)** | — | Max `4` cacti cleared, score `850` (avg `630`), `28.3%` emergent `WAIT` timing |
| **Arena: Minesweeper (6×6)** | **Zero-shot game** | `10 eps` | — | `0%` win (`0%` mines hit) | — | Explores conservatively (`1.67%` avg cleared, `0/10` mines hit; no Minesweeper number rules yet) |
| **Arena: Klondike Solitaire** | **Zero-shot game** | `3 eps` | — | `0%` win (`62.5%` legal clicks) | — | Targets cards accurately; does not yet know suit-stacking rules |
| **Arena: Chess / Unseen Web** | **Zero-shot** | `4 / 5 eps` | — | `<400` Elo / `0%` checkout | — | Chess `15.6%` board clicks (`0` legal moves); Unseen Web `35.6%` legal clicks (loops on search bar) |
| **Live Throughput (`960×576`, RTX A6000)** | End-to-end (`VLM + Head`) | `B=1` | **`5.51 FPS`** (`181.4 ms`) | **`4.91 FPS`** (`203.7 ms`) | — | **`86%–97%`** is frozen 9B VLM (`169.3 ms`); our `19.43M` head runs at **`187 FPS` (`K=1`) / `35.2 FPS` (`K=16D`)** (see below) |

### Latency Breakdown: Frozen 9B VLM vs Our `19.43M` ParticleGAN Head
End-to-end live control runs at `~5 FPS` **only because of the frozen 9B VLM feature encoder** — our `19.43M` ParticleGAN policy + critic head accounts for just **`3.1%`** of `K=1` latency (**`187.2 FPS`**) and **`14.4%`** of `K=16 argmax D` latency (**`35.2 FPS`**, or **`41.5 FPS`** in pure BF16). Measured side-by-side with PyTorch CUDA events on a single RTX A6000 (`B=1`, `960×576`, eager `torch.inference_mode()` matching `ArenaAgent` live inference):

| Component (`B=1`, `960×576`, RTX A6000) | Mean Latency | Throughput | Share (`K=1`) | Share (`K=16D`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Frozen VLM (`Hcompany/Holo-3.1-9B`, 1-pass QKV, BF16)** | **`169.3 ms`** | `5.91 FPS` | **`96.9%`** | **`85.6%`** | Single forward pass, `lm_head` dropped (eager PyTorch, no `causal_conv1d`) |
| **Our Generator Head (`11.90M`, `K=1`, FP32)** | **`5.34 ms`** | **`187.2 FPS`** | **`3.1%`** | — | Isolated 200-iter microbench: `5.78 ms` FP32 / `5.80 ms` BF16 |
| **Our Generator Head (`11.90M`, `K=16`, `chunk=4`, FP32)** | `25.05 ms` | `39.9 FPS` | — | `12.7%` | `16.45 ms` (`60.8 FPS`) in a single batched pass (`cloud_chunk_k=16`); `20.75 ms` BF16 (`chunk=4`) |
| **Our Critic Reranker (`7.53M`, `K=16 argmax D`, FP32)** | **`3.32 ms`** | **`300.9 FPS`** | — | **`1.7%`** | Scores all 16 candidates + `argmax D` (`3.20 ms` FP32 / `3.23 ms` BF16 isolated) |
| **Our Full Head (`19.43M` G+D, `K=16 argmax D`, FP32)** | **`28.38 ms`** | **`35.2 FPS`** | — | **`14.4%`** | **`24.12 ms` (`41.5 FPS`)** in pure BF16; **`19.77 ms` (`50.6 FPS`)** FP32 w/ `chunk=16` |
| **End-to-End Live (`VLM + Head`, `K=1` / `K=16D`)** | `174.6 ms` / `197.6 ms` | `5.73` / `5.06 FPS` | `100%` | `100%` | Audited `eval_sm_holdout.py` suite: `181.4 ms` (`5.51 FPS`) / `203.7 ms` (`4.91 FPS`) |

Swapping the frozen 9B VLM for a lighter or compiled encoder directly unlocks our ParticleGAN head's **`35–187 FPS`** throughput.

### Live NVIDIA NOCA VM Results (Ubuntu 24.04 Xfce4 + Epiphany, `960×576` Native)
Evaluated live end-to-end against our standalone NVIDIA NOCA `v0.0.1` container (`--post-action-delay 0.3 --clear-before-type`, `K=16 argmax D`, **`0` rejected actions**, **`0` retries**, **`~197–203 ms/step`** steady-state inference):
- **What actually worked live (`wait-v6@40k`: `3/12` suite tasks passed):**
  - **Multi-step Web Form inside live Epiphany** (`"Type 'hello world' into the search box and click Submit"`): **PASSED** — grounded the search box, emitted `TYPE("hello world")`, clicked `Submit`, and produced verified `SUBMITTED: hello world` in the live browser DOM & window title. *(The ParticleStream `arm-a` checkpoint also passed in the exact 3-step sequence on steps 0–2.)*
  - **Live Xfce4 bottom-dock app launching:** `wait-v6` passed **2/2** runs on `"Click the Web Browser icon on the bottom dock to open the browser"` (hitting the globe icon on step 0 and launching Epiphany live); `arm-a` launched `xfce4-terminal` from the dock; both models hit the top-left `Applications` button in the first suite.
- **Where the POC genuinely failed live:**
  - **Inward Y-axis edge bias (`10–35 px`)** near extreme top/bottom desktop panels (aims dead-center in X on dock icons, but frequently lands `10–35 px` above the bottom dock strip `y=530..572`).
  - **Prompt sensitivity for `TYPE` vs `CLICK`:** Quoting `'hello world'` (`"Type 'hello world'..."`) reliably triggers `TYPE`, whereas unquoted `"Type hello world..."` or `"Search for 'hello world'..."` often loops clicking the input and Submit button.
  - **Epiphany URL bar click-loop:** Clicks dead-center inside the address bar (`"Type example.com in the search bar and press Enter"`) but does not transition to `TYPE` + `KEY(enter)`.
  - **No `DONE` termination on desktop tasks:** Keeps clicking after opening an app or submitting a desktop web form until `max_steps`.

---

## Training Constraints & Known Limits

Every failure mode observed above follows directly from the deliberately narrow POC training setup:
1. **`960×576` Single-Frame Input (`30×18` Grid):** At `32 px` per visual token, downscaling a `1920×1080` desktop creates a `64 px` effective patch stride — small desktop icons and menus lose legibility (hence `9.65%` on dense `UI-Vision` vs `65.02%` on `ScreenSpot-v2`). Always prefer `--resolution 960x576` on the NOCA VM container.
2. **Desktop Training Data Is 100% Single-Step `CLICK`-Only:** Of the `130,884` rows in `train_v4`, all `17,631` real desktop rows (`os_atlas_linux`, `aria_ui_ubuntu`, `os_atlas_macos`) have `horizon_len = 1` and `CLICK`-only labels — zero multi-step OS workflows, zero Windows desktops, and zero desktop `DONE` supervision.
3. **Short Action-Only History (`H = 4`):** `difflabai/unjev-poc` conditions on the current frame plus the last 4 action vectors (`stream_context_dim = 0`) — it has no multi-frame visual memory or explicit error feedback.
4. **Locked `D = 143` 6-Action Schema & 6-Key Vocabulary:** Supports only left `click`, extractive `type`, single-scalar vertical `scroll`, `key` (`enter`, `tab`, `escape`, `backspace`, `back`), `wait`, and `done`. Cannot emit right-click, double-click, drag, hover, modifier hotkeys (`Ctrl+C/V`, `Alt+Tab`, `Super`), arrow keys, or horizontal scroll.
5. **Extractive-Only `TYPE` & 63-Token Cap:** `type` selects `[start, end]` token spans inside the first 63 tokens of `instruction` — text to type must appear verbatim in the prompt.

---

## Open-Source Training Data, Models & Ecosystem

### Public Training QKV Cache
- **[`martyn/unjev-md-qkv-cache`](https://huggingface.co/datasets/martyn/unjev-md-qkv-cache)** (**Apache-2.0**, `138.5 GB`): Pre-extracted `Hcompany/Holo-3.1-9B` `960×576` QKV caches for `v1` (`94,021` train / `3,074` val) and `v2` (`101,622` train / `3,417` val) plus all 5 zero-leakage holdout splits (`browser_holdout`, `guiact_test`, `omniact_test`, `screenspot_v2`, `ui_vision`).
- The additional synthetic multi-step Playwright/game augmentations used in `train_v3`/`train_v4` (`130,884` train / `4,469` val) for `wait-v6` reproduce locally via `scripts/augment_md_v3.py` and `scripts/augment_md_v4.py`.

### Ecosystem, Base Models & Upstream Datasets
| Project / Asset | Role in `unjev` | License |
| --- | --- | --- |
| **[NVIDIA NOCA](https://github.com/NVIDIA/NOCA)** (`v0.0.1`) | Standalone target VM `computer_controller` / `terminal_controller` HTTPS layer ([`docs/NOCA_VM.md`](docs/NOCA_VM.md)) | Apache-2.0 |
| **[HyperGAN](https://github.com/HyperGAN/HyperGAN)** (`pip install hypergan`) | Training harness, config graph, EMA bundles, multi-GPU federation | MIT |
| **[ParticleGAN](https://github.com/HyperGAN/ParticleGAN)** (`pip install particlegan`) | Pure 2-loss `unified_v20` adversarial + particle prior objective, `fwAD` penalty, Polar NS optimizer | MIT |
| **[HNDL](https://github.com/HyperGAN/HNDL)** (`pip install hndl`) | Declarative `.hndl` Zero-Norm MoE & Dense Transformer DSL | MIT |
| **[ParticleStream](https://github.com/HyperGAN/ParticleStream)** & **[HyperGAN-ParticleStream](https://github.com/HyperGAN/HyperGAN-ParticleStream)** | Optional chronological `episode_stream`, functional memory, and GAIL prior manipulators | MIT *(plugin)* |
| **[Hcompany/Holo-3.1-9B](https://huggingface.co/Hcompany/Holo-3.1-9B)** | Frozen Qwen3.5 VLM backbone for `difflabai/unjev-poc` QKV grounding maps | Apache-2.0 |
| **[OmniJev/OneJev1.6](https://huggingface.co/OmniJev/OneJev1.6-9B)** (`0.8B` / `4B` / `9B`) | Apache-2.0 Jev VLM lineage & shared BPE span tokenizer (`OneJev1.6-0.8B`) | Apache-2.0 |
| **[OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data)** · **[Aria-UI](https://huggingface.co/datasets/Aria-UI/Aria-UI_Data)** · **[GUIAct](https://huggingface.co/datasets/yiye2023/GUIAct)** · **[Aguvis](https://huggingface.co/datasets/xlangai/aguvis-stage2)** | Training datasets (`train_v4`) | Apache-2.0 |
| **[ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2)** · **[OmniAct](https://huggingface.co/datasets/Writer/omniact)** · **[UI-Vision](https://huggingface.co/datasets/ServiceNow/ui-vision)** | External zero-shot / official-test holdout benchmarks | Apache-2.0 / MIT |

---

## Contributing & Compute Sponsorship

`difflabai/unjev-poc` is an open research baseline — **contributors and compute sponsors are warmly welcome!**

We are actively looking for research collaborators and GPU compute sponsors to help train the next-generation open-source pure-GAN computer-use model:
- **Multi-step NOCA VM desktop trajectories** (replacing single-step desktop clicks with real Ubuntu/Xfce/browser/terminal workflows and desktop `DONE` supervision).
- **Expanded action space** (right-click, double-click, drag, hover, hotkeys, arrow keys, and generative free-form typing beyond extractive prompt spans).
- **Higher-resolution desktop perception** (native `1080p` / zoom-crop attention grids to overcome the `32px` / `64px` dense-widget bottleneck on `UI-Vision`).
- **Long-horizon functional episode memory** (`ParticleStream` `episode_stream` + `UnjevEpisodeMemoryModule` trained across multi-turn VM sessions).

Open an issue or PR at [`github.com/difflabai/unjev`](https://github.com/difflabai/unjev), or reach out at [martyn@difflab.ai](mailto:martyn@difflab.ai?subject=Unjev%20compute%20sponsorship) to collaborate on data collection, evals, or compute sponsorship.

---

## License & Citation

Released under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full copyright and third-party attributions.

```bibtex
@software{difflabai_unjev_2026,
  title   = {unjev: Pure-GAN Computer-Use Policy on NVIDIA NOCA},
  author  = {Differential AI Lab},
  year    = {2026},
  url     = {https://github.com/difflabai/unjev},
  note    = {Model weights: https://huggingface.co/difflabai/unjev-poc}
}
```
