# Standalone NVIDIA NOCA VM Integration (`unjev`)

> **Scope:** Run `unjev` agents directly against **just NVIDIA NOCA's target VM + standalone HTTPS controllers** — without OpenShell, Docker-in-Docker, Multipass (optional), or NOCA's own agent/LLM stack.

---

## 1. What NOCA's Standalone VM Layer Is (and Why "Just the VM")

[NVIDIA NOCA](https://github.com/NVIDIA/NOCA) (*NVIDIA-Labs Open Computer Agent*, Apache-2.0, release `v0.0.1`) separates its experimental LLM agent sandbox (OpenShell) from the **target machine** being operated. On the target machine, NOCA runs independent FastAPI HTTPS controller services (published both as Python source under `controllers/` and as standalone PyInstaller Linux/macOS/Windows binaries on GitHub Releases):

| Service | Default Port | Role | Used by `unjev`? |
| --- | ---: | --- | --- |
| `computer_controller` | `8000` (HTTPS) | X11 screenshots (`PNG`/`JPEG`), display/window geometry, XFixes cursor composition, AT-SPI semantic tree, and state-bound XTest mouse/keyboard input | **Required** (`NocaComputerClient` / `NocaVMEnv`) |
| `terminal_controller` | `8002` (HTTPS) | Persistent `/bin/bash --noprofile --norc` shell + text file read/write | **Optional** (`--with-terminal` / `--terminal-url` for episode reset & verification hooks) |
| `browser_controller` | `8001` (HTTPS) | DOM-indexed Chromium CDP automation | Not required (`unjev` operates visually on pixels) |

### Why `unjev` Integrates Only the VM + Standalone Controllers
1. **Zero OpenShell / LLM / Docker-in-Docker overhead:** NOCA's `controllers/` binaries accept direct authenticated HTTPS/1.1 REST calls (`Authorization: Bearer <token>` + TLS CA verification). `unjev` supplies its own vision-action models (`Holo-3.1-9B` / `OneJev1.6-4B` + `FullRes-610/609` ParticleGAN/ParticleStream checkpoints) via `ArenaAgent.from_run(...)` and `NocaVMEnv` (`src/unjev/vm_env/`).
2. **Works on Fedora / Wayland / Podman hosts:** NOCA's Linux visual adapter (`linux-x11`) explicitly fails closed on Wayland (`wayland_backend_unavailable`, even with XWayland `DISPLAY=:0`), and NOCA's CLI `noca vm create` depends on Canonical Multipass (Snap-based) and has a documented Linux operator protected-store restriction. Running the standalone controllers inside an isolated X11 container (`scripts/launch_noca_vm.sh`) or a KVM/libvirt VM bypasses all of those constraints cleanly.
3. **1-RTT step loop & clean input hygiene:** Every NOCA `POST /actions` transaction binds to an observed `state_id` (30 s default TTL), executes under a process-local desktop lock with held-input cleanup (preventing stuck keys/buttons on failures), and automatically returns a post-action screenshot (`final_successor` + `final_successor_state_id`) in the same HTTP response.

### Key Protocol Constraints to Know Up Front
- **HTTPS/1.1 REST + JSON only** (`ws="none"` in `computer_controller`; no WebSockets, gRPC, or video stream). Pull-based Pillow XCB capture + XTest `XSync` targets ~0.5–5 Hz turn-based agents, not 30–60 FPS real-time games.
- **Mandatory TLS + Bearer auth:** `computer_controller` and `terminal_controller` refuse to start without `NOCA_SERVICE_TLS_CERT_FILE`, `NOCA_SERVICE_TLS_KEY_FILE`, and `NOCA_SERVICE_AUTH_TOKEN_FILE`.
- **Absolute pointer coordinates & single-request holds only:** No relative `(dx, dy)` mouse moves; `mouse_down`/`mouse_up` must balance inside one `POST /actions` batch, and `hold_key` cannot span steps.
- **Live focus/occlusion preflight:** Visual keyboard actions (`target: {"focused": true}`) fail with `visual_focus_precondition_failed` if window focus changes since capture. `NocaVMEnv` handles stale `state_id` / focus rejections by refreshing `GET /screenshot/` and retrying once.
- **No built-in VM snapshot/reset API:** NOCA exposes no `env.reset()` or hypervisor checkpoint endpoint. Use `--terminal-url` (`reset_cmd` / `check_cmd`), container restart (`scripts/launch_noca_vm.sh --stop`), or QEMU/libvirt `qcow2` snapshots for episodic resets.

---

## 2. Trained Model Compatibility Guide

This table summarizes exact compatibility between **already-trained `unjev` checkpoints** and a standalone NOCA VM desktop.

### Local Checkpoints Supported Today

| Run Directory | Backbone & Head | Action Space | History | Key Verified Benchmarks |
| --- | --- | --- | --- | --- |
| `runs/unjev-md-9b-arm-a-2gpu-fed-8h` | `Hcompany/Holo-3.1-9B` + `FullRes-610/609` (2-GPU federated ParticleStream) | 6-action (`click`, `type`, `scroll`, `key`, `done`, `wait`, `D=143`) | `H=4` action-only | Peak `val_v4` `66.57%` (`pillar2_web=98.1%`, `pillar3_game=82.6%`, `span_exact=96.7%`, `wait=96.6%`, `desktop_exact=18.3%`) |
| `runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6` | `Hcompany/Holo-3.1-9B` + `FullRes-610/609` (Pure Zero-Norm Moonshot, 40k) | 6-action (`D=143`) | `H=4` action-only | `val_v4` `69.14%` (`K=16D`, `66.46%` in-loop); `screenspot_v2=65.02%` (**`desktop=65.27%`**, `web=57.44%`); `guiact_test=45.73%`; `omniact_test=34.19%` (`desktop=28.64%`); `ui_vision=9.65%` |
| `runs/unjev-sm-4b-hndl-fullres606-hybrid` | `OmniJev/OneJev1.6-4B` + `FullRes-606` Hybrid (`iter-4c`, 4.5k) | Legacy 5-action (no `wait`, `D=142`) | `H=0` | `sm_val=70.70%`; `screenspot_v2=68.08%`; live Chromium `76.5%` strict |

Measured `B=1` eager end-to-end latency on an RTX A6000 (`960x576`): **`~175–204 ms/step` (`4.9–5.7 FPS`)** for `9B`, **`~131–160 ms/step` (`6.3–7.6 FPS`)** for `4B` — well matched to NOCA's synchronous turn-based HTTP loop.

**Where the time goes (`9B` `difflabai/unjev-poc`, direct CUDA-event split on RTX A6000, `B=1`, `960x576`, eager `inference_mode`):**

| Component | Mean Latency | Throughput | Share (`K=1`) | Share (`K=16D`) |
| --- | ---: | ---: | ---: | ---: |
| Frozen VLM (`Hcompany/Holo-3.1-9B`, 1-pass QKV, BF16) | **`169.3 ms`** | `5.91 FPS` | **`96.9%`** | **`85.6%`** |
| Our `11.90M` Generator Head (`K=1`, FP32) | **`5.34 ms`** | **`187.2 FPS`** | **`3.1%`** | — |
| Our `7.53M` Critic Reranker (`K=16 argmax D`, FP32) | **`3.32 ms`** | **`300.9 FPS`** | — | **`1.7%`** |
| Our `19.43M` Combined G+D Head (`K=16 argmax D`, FP32) | **`28.38 ms`** *(BF16: `24.12 ms`; `chunk=16`: `19.77 ms`)* | **`35.2 FPS`** *(`41.5` / `50.6 FPS`)* | — | **`14.4%`** |
| End-to-End Live (`VLM + Head`, `K=1` / `K=16D`) | `174.6 ms` / `197.6 ms` *(eval suite: `181.4` / `203.7 ms`)* | `5.73` / `5.06 FPS` *(`5.51` / `4.91 FPS`)* | `100%` | `100%` |

Almost all (`85.6%–96.9%`) of the ~200 ms step time is spent in the frozen 9B VLM encoder; our `19.43M` ParticleGAN policy + critic head runs at **`187 FPS` (`K=1`)** and **`35–51 FPS` (`K=16 argmax D`)**.

### What Works Out of the Box Today (via `NocaVMEnv`)
1. **Native `960x576` Zero-Downscale Display (Recommended Default):**
   - All `unjev/md` and `unjev/sm` checkpoints encode a **`960x576` (5:3 aspect ratio)** RGB frame into an **`18x30 = 540`** spatial token grid (`32x32 px` per token).
   - Running the NOCA VM container at the default `--resolution 960x576` delivers **1:1 native pixel geometry with zero downscaling and zero letterbox bars** — every UI element keeps full `32px` grid resolution instead of suffering 2× downscaling (`64px` native stride) from `1920x1080`.
2. **Automatic Letterboxing for `1920x1080` (Multipass / BYOVM) Displays:**
   - All `unjev` training/holdout data uses aspect-preserving letterboxing (`letterbox_image(img, 960, 576, bg_color=(15, 20, 30))`), whereas raw VLM live resize stretches non-5:3 frames.
   - `NocaVMEnv` (`src/unjev/vm_env/noca_env.py`) automatically letterboxes any non-`960x576` VM screenshot before calling `ArenaAgent.act()` (identity pass-through when already `960x576`) and inverse-unmaps predicted normalized click coordinates back into exact native NOCA `capture_px` pixels via `LetterboxTransform.unmap_point_norm(...)` (`src/unjev/sm_env/schema.py`).
3. **Full 6-Action Translation to NOCA `POST /actions`:**
   - `click(x, y)` → single left-click at un-letterboxed `capture_px`
   - `type(text)` → `type_text` on `{"focused": true}` (pass `--clear-before-type` to send `Ctrl+A` + `Backspace` first, matching `PlaywrightBrowserEnv` input-clearing behavior)
   - `scroll(scroll_dy)` → vertical `scroll` at last clicked `capture_px` (or capture center)
   - `key(k)` → `key_press` for `enter`, `tab`, `escape`, `backspace`; `hotkey(["alt", "left"])` for `back`
   - `wait` → sleep `--wait-seconds` + fresh `GET /screenshot/`
   - `done` → cleanly end episode and record `episode_metrics()`
4. **Best-Fit Tasks for Existing Checkpoints:**
   - Single-step Linux/Ubuntu desktop GUI grounding (where `screenspot_v2 desktop` reaches `65.27%`–`68%`).
   - Short-to-medium browser workflows (inside Epiphany or Chromium on the VM) whose instructions fit within **63 tokens**, include any strings to type **verbatim** in the instruction, and only require single left-clicks, extractive typing, vertical scroll, `Enter/Tab/Escape/Backspace`, `wait`, and `done`.

### What Requires Training / Fine-Tuning a New Model (or Schema Changes)
1. **Desktop training data is 100% single-step CLICK-only:** In `train_v4` (`130,884` rows), all `17,631` real desktop rows (`13.5%`: `os_atlas_linux`, `aria_ui_ubuntu`, `os_atlas_macos`) have `horizon_len=1` and `CLICK`-only labels — zero multi-step OS desktop workflows, zero Windows, and zero terminal/window-management trajectories. Multi-step desktop flows (menus, dialogs, file managers, LibreOffice/IDE tasks, focus recovery) need multi-step VM rollout data.
2. **Locked 6-action / 6-key schema (`SM_KEY_VOCAB`):** Existing heads cannot emit:
   - Right-click, double-click, middle-click, hover, or click-and-drag (needed for desktop icons, text selection, sliders, window move/resize).
   - Modifier chords/hotkeys (`Ctrl+C/V/S/W`, `Alt+Tab`, `Super`), arrow keys, `Space`, `Delete`, or `F1`–`F12`.
   - Position-targeted or horizontal scroll (`scroll_out` is a single vertical scalar).
3. **Extractive-only `TYPE` & 63-token instruction cap:** `TYPE` predicts token span indices `[1..63]` inside `instruction`. Existing models cannot synthesize novel strings absent from the prompt (blocking arbitrary bash commands, free-form writing, or dynamic filenames/URLs).
4. **Dense high-res desktop legibility (`32px` grid stride):** At `960x576` (`30x18` grid), downscaling a `1920x1080` desktop creates a `64px` effective native patch stride, which sharply reduces accuracy on small desktop controls (`ui_vision=9.65%`, `aria_ui_ubuntu=10.9%`, `os_atlas_linux=28.9%`). High-DPI desktop mastery requires higher-resolution grid training (or cropping/zoom) and retraining.
5. **Short action-only memory (`H=4`, no frame history):** Both `arm-a` and `wait-v6` disable `stream_context` (`stream_context_dim=0`) and condition only on the current frame + 4 previous action vectors (no prior screenshots or error feedback).

*(To fine-tune future `unjev` models on NOCA VM data, collect trajectories in `steps/*.jsonl` format at `960x576` with `prev_actions`, `valid_actions`, and `letterbox` metadata matching `src/unjev/md_data/`, extract QKV caches via `scripts/extract_sm_qkv_cache.py`, and train with `hypergan train configs/unjev_md_9b_holo_fullres610_pure_pgan_v6.toml`.)*

---

## 3. Three VM Setup Paths

### Path A — Standalone Podman / Docker X11 Container (Recommended)

This is the fastest, cleanest path on Linux (including **Fedora 45 with rootless Podman, SELinux Enforcing, and Wayland host sessions**) and Docker Desktop hosts. It builds an Ubuntu 24.04 X11 + Xfce4 + TigerVNC + noVNC + Epiphany image and installs **only** NVIDIA NOCA's official SHA-256-verified Linux controller binaries (`v0.0.1`, `amd64` or `arm64`).

> **Disk headroom note:** The Ubuntu 24.04 + Xfce4 + NOCA binary image needs ~1.8–2.5 GiB of container storage. Check `df -h` before running `--build` if your root filesystem is tight.

#### Build and Launch (Default `960x576` Native `unjev` Geometry)
```bash
# Build once and start (auto-detects podman or docker; override with CONTAINER_ENGINE=docker)
scripts/launch_noca_vm.sh --build

# Or start at 1920x1080 with optional terminal_controller (:8002) enabled
scripts/launch_noca_vm.sh --resolution 1920x1080 --with-terminal
```

What `scripts/launch_noca_vm.sh` handles automatically:
- Binds all published ports **strictly to `127.0.0.1`** (`8000` computer HTTPS, optional `8002` terminal HTTPS, `6080` noVNC).
- Mounts `--state-dir` (default `${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state`, outside the git repo) into `/var/lib/noca-state` with SELinux `:Z` relabeling when SELinux is active, and `--userns=keep-id:uid=1000,gid=1000` on rootless Podman so generated `0600` credentials stay readable by your host user.
- Auto-generates a strict two-tier self-signed CA + leaf TLS cert (`DNS:localhost,IP:127.0.0.1`) and 256-bit bearer token in `<state_dir>/{ca.crt,server.crt,server.key,token}` if absent.
- Waits until `https://127.0.0.1:<port>/screenshot/capabilities` returns `ok: true` with active `capture_backends` and `input_pointer_backends` (`x11-imagegrab-xfixes` + `xlib_xtest`), then prints ready-to-run `scripts/run_noca_vm.py` commands and the noVNC URL (`http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale`).

#### Managing the Container
```bash
# Inspect container + live /screenshot/capabilities readiness
scripts/launch_noca_vm.sh --status

# Stop and remove the container (preserves --state-dir credentials for fast restart)
scripts/launch_noca_vm.sh --stop

# Run multiple isolated instances side by side
scripts/launch_noca_vm.sh --name noca-vm-2 --port 8100 --novnc-port 6180 \
  --state-dir "${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state-2"
```

---

### Path B — QEMU / KVM / libvirt BYOVM with Standalone NOCA Controllers

Use this path when you need **full kernel-level VM isolation**, nested systemd services, hardware-virtualized OS testing, or fast **`qcow2` / `virsh snapshot-revert` episodic resets** on a Linux host with `/dev/kvm` (e.g. Fedora 45 with `qemu-system-x86_64` + `virsh` and no Multipass).

1. **Provision an Ubuntu 24.04 KVM guest** (`4–6 vCPU`, `4–8 GiB RAM`, `20–40 GiB` sparse `qcow2`) with X11 + Xfce4 + TigerVNC (recommended geometry `960x576` for zero-downscale `unjev` inference, or `1920x1080` with automatic letterboxing):
   ```bash
   # Inside the Ubuntu 24.04 KVM guest:
   sudo apt-get update && sudo apt-get install -y \
     xfce4 xfce4-terminal dbus-x11 tigervnc-standalone-server tigervnc-tools \
     novnc python3-websockify x11-utils x11-xserver-utils xauth xdotool wmctrl \
     scrot epiphany-browser at-spi2-core gir1.2-atspi-2.0 python3-gi \
     libatk-bridge2.0-0t64 libatspi2.0-0t64 libgtk-3-0t64 libnss3 libnspr4 libdrm2 \
     libxkbcommon0 libgbm1 libasound2t64 openssl curl lsof
   ```
2. **Download and SHA-256 verify NOCA's official standalone Linux controllers (`v0.0.1`):**
   ```bash
   # Inside the guest (set NOCA_ARCH=arm64 on aarch64):
   NOCA_VERSION=v0.0.1
   NOCA_ARCH=x86_64
   ARCHIVE="noca-controllers-linux-${NOCA_ARCH}-${NOCA_VERSION}.tar.gz"
   BASE="https://github.com/NVIDIA/NOCA/releases/download/${NOCA_VERSION}"

   mkdir -p /tmp/noca-dl && cd /tmp/noca-dl
   curl -fsSLO "${BASE}/${ARCHIVE}"
   curl -fsSLO "${BASE}/controller-checksums.txt"
   grep "  ${ARCHIVE}\$" controller-checksums.txt | sha256sum -c -

   sudo mkdir -p /opt/noca/services
   sudo tar -xzf "${ARCHIVE}" -C /opt/noca/services
   ```
   Verified `v0.0.1` SHA-256 digests:
   - `noca-controllers-linux-x86_64-v0.0.1.tar.gz`: `710a855a3c067919b55aab12bb177e19fdf2fe4d86b60ee439f481ca99a0c012`
   - `noca-controllers-linux-arm64-v0.0.1.tar.gz`: `7c95b7f645734ce7fa41940b741baae31adf52d85876af49b8fee0231841c844`

3. **Generate CA + server TLS cert (covering the VM's IP in SAN) and bearer token, then launch `computer_controller` inside the X11 desktop session:**
   - You can reuse `containers/noca-vm/entrypoint.sh` directly inside the VM (set `NOCA_CERT_EXTRA_SANS="IP:<vm-ip>"`, `NOCA_RESOLUTION=960x576`, `NOCA_STATE_DIR=$HOME/.noca-state`, `NOCA_ENABLE_TERMINAL=1`) — or start `Xtigervnc :1`, Xfce4, and `/opt/noca/services/computer_controller` with `NOCA_SERVICE_TLS_CERT_FILE`, `NOCA_SERVICE_TLS_KEY_FILE`, and `NOCA_SERVICE_AUTH_TOKEN_FILE` exported.
4. **Copy `ca.crt` and `token` (NOT `server.key`) to the host** (or SSH port-forward `ssh -L 8000:127.0.0.1:8000 -L 8002:127.0.0.1:8002 ubuntu@<vm-ip>`) and point `scripts/run_noca_vm.py` at it.
5. **Fast episodic resets via libvirt:** Take a clean baseline snapshot (`virsh snapshot-create-as <vm> clean-desktop`) after starting the controllers and revert between episodes (`virsh snapshot-revert <vm> clean-desktop`).

---

### Path C — NOCA CLI Managed Multipass VM (`noca vm create`)

On operator hosts where **Canonical Multipass** is installed and supported (e.g. Ubuntu Linux with Snap or macOS Apple Silicon):

1. Install the `noca` Go CLI from [NVIDIA/NOCA Releases](https://github.com/NVIDIA/NOCA/releases) and ensure `multipass version` succeeds.
2. Provision a standalone Multipass VM (no `noca gateway` or `noca sandbox` required):
   ```bash
   # Provisions noca-vm-base (Ubuntu 24.04, 6 vCPU, 8 GiB RAM, 40 GiB disk, 1920x1080 Xfce/TigerVNC/noVNC)
   # then clones it with fresh SSH/VNC/TLS/bearer credentials:
   noca vm create
   ```
3. Retrieve the VM IP, CA certificate path, and bearer token:
   ```bash
   noca vm list
   noca vm credentials <vm-name>
   # Optional live desktop viewer over SSH loopback tunnel:
   noca vm tunnel <vm-name>
   ```
4. Point `scripts/run_noca_vm.py` at `https://<vm-ip>:8000` with the VM's CA certificate (under `~/.noca/`) and bearer token. Because Multipass provisions `1920x1080` by default, `NocaVMEnv` will automatically letterbox observations to `960x576` and inverse-unmap clicks back to `1920x1080`.

> **Platform caveats for Path C:**
> - **Fedora 45:** Does not ship `snap` or `multipass` by default; prefer **Path A** (Podman container) or **Path B** (KVM/libvirt BYOVM).
> - **Linux operator CLI limitation:** NOCA's own `v0.0.1` docs (`hosted_docs/docs/quickstart/requirements.mdx`) note that a Linux operator with a protected VM credential store cannot currently complete managed CLI controller deployment to a Linux target; standalone controller paths (Path A & Path B) are unaffected.

---

## 4. Quickstart Commands (`scripts/run_noca_vm.py`)

`scripts/run_noca_vm.py` accepts explicit CLI flags or environment variables (`NOCA_VM_URL`, `NOCA_TERMINAL_URL`, `NOCA_VM_TOKEN`, `NOCA_VM_TOKEN_FILE`, `NOCA_VM_CA_CERT`).

### 1. Health Check (No VLM / GPU Loaded)
Verifies TLS CA trust, bearer auth, `/screenshot/capabilities`, live screenshot capture, and native VM resolution:
```bash
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state"

python scripts/run_noca_vm.py \
  --url https://127.0.0.1:8000 \
  --ca-cert "${STATE_DIR}/ca.crt" \
  --token-file "${STATE_DIR}/token" \
  --health-check
```

### 2. Run the Released Hugging Face POC Checkpoint (or a Local Run) + Save Annotated Video
```bash
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state"

# Option A: Auto-download the released Apache-2.0 POC checkpoint from Hugging Face
python scripts/run_noca_vm.py \
  --url https://127.0.0.1:8000 \
  --ca-cert "${STATE_DIR}/ca.crt" \
  --token-file "${STATE_DIR}/token" \
  --hf-repo difflabai/unjev-poc \
  --instruction "Type 'hello world' into the search box and click Submit" \
  --clear-before-type \
  --max-steps 10 \
  --k 16 \
  --rerank critic \
  --save-video noca_demo.mp4 \
  --save-json noca_demo.json

# Option B: Point at a local HyperGAN run directory (add --allow-remote-hf if VLM is not cached yet)
python scripts/run_noca_vm.py \
  --url https://127.0.0.1:8000 \
  --ca-cert "${STATE_DIR}/ca.crt" \
  --token-file "${STATE_DIR}/token" \
  --run runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6 \
  --instruction "Click the Applications menu in the top-left corner" \
  --max-steps 10 \
  --k 16 \
  --rerank critic \
  --save-video noca_demo.mp4 \
  --save-json noca_demo.json
```

### 3. Form / Search Tasks with `--clear-before-type` and `--terminal-url`
`PlaywrightBrowserEnv` clears inputs before typing, whereas real desktop fields append by default. Pass `--clear-before-type` so `NocaVMEnv` emits `Ctrl+A` + `Backspace` before `type_text`, and pass `--terminal-url` (when launched with `--with-terminal`) to enable `reset_cmd` / `check_cmd` hooks in `--task-file`:
```bash
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/noca-vm-state"

python scripts/run_noca_vm.py \
  --url https://127.0.0.1:8000 \
  --terminal-url https://127.0.0.1:8002 \
  --ca-cert "${STATE_DIR}/ca.crt" \
  --token-file "${STATE_DIR}/token" \
  --run runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6 \
  --instruction "Click the text editor and type hello world" \
  --clear-before-type \
  --wait-seconds 0.75 \
  --scroll-amount 5 \
  --save-video noca_type_demo.mp4
```

### Full `scripts/run_noca_vm.py` Flag Reference
| Flag | Env Var / Default | Purpose |
| --- | --- | --- |
| `--url` | `NOCA_VM_URL` (`https://127.0.0.1:8000`) | NOCA `computer_controller` HTTPS base URL |
| `--terminal-url` | `NOCA_TERMINAL_URL` (optional) | NOCA `terminal_controller` HTTPS base URL (`:8002`) |
| `--token` / `--token-file` | `NOCA_VM_TOKEN` / `NOCA_VM_TOKEN_FILE` | Bearer token value or path to token file |
| `--ca-cert` / `--insecure` | `NOCA_VM_CA_CERT` / `False` | TLS CA bundle path (or disable verification for debugging only) |
| `--health-check` | `False` | Probe capabilities + screenshot + resolution and exit `0` without loading a VLM |
| `--run` / `--hf-repo` / `--hf-revision` | — | Local HyperGAN run directory **or** Hugging Face model repo ID (e.g. `difflabai/unjev-poc`) + optional Git revision |
| `--checkpoint` / `--device` / `--allow-remote-hf` | `best` / `cuda:0` / `False` | Checkpoint selector, torch device, and optional HF fetch for local `--run` when the VLM backbone is not yet cached (auto-enabled with `--hf-repo`) |
| `--instruction` / `--task-file` | — | Single instruction string or JSON/JSONL file of `NocaTaskSpec` tasks |
| `--max-steps` / `--k` / `--rerank` | `20` / `16` / `critic` | Episode step budget, ParticleGAN particle count `K`, and critic reranking (`critic`\|`none`) |
| `--wait-seconds` / `--post-action-delay` / `--scroll-amount` | `0.75` / `0.25` / `5` | `WAIT` settle duration (s), post-action repaint settle delay before fresh capture (`0` for 1-RTT `final_successor`), and wheel detent multiplier |
| `--clear-before-type` | `False` | Send `Ctrl+A` + `Backspace` before `type_text` |
| `--save-video` / `--save-json` | optional | Output MP4 path (via `src/unjev/arena/video.py`) and trajectory/metrics JSON |

---

## 5. Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `wayland_backend_unavailable` in container or host logs | NOCA `computer_controller` rejects Wayland even with XWayland `DISPLAY=:0`. Use `containers/noca-vm/` (which unsets `WAYLAND_DISPLAY` and runs `Xtigervnc` X11) or an X11 KVM guest. |
| Permission denied reading `<state_dir>/token` on Fedora | Rootless Podman maps non-root UIDs to subuids unless `--userns=keep-id:uid=1000,gid=1000` is passed, and SELinux Enforcing blocks bind mounts without `:Z`. `scripts/launch_noca_vm.sh` sets both automatically. |
| `SSL: CERTIFICATE_VERIFY_FAILED` | Pass `--ca-cert <state_dir>/ca.crt` (not `server.key`). For remote BYOVM IPs, regenerate the server cert with `NOCA_CERT_EXTRA_SANS="IP:<vm-ip>"`. |
| `visual_focus_precondition_failed` or `state_expired` | NOCA's `state_id` expires after 30 s (`VISUAL_STATE_TTL_MS=30000`) and keyboard actions require the captured window to keep focus. `NocaVMEnv` automatically re-captures `GET /screenshot/` and retries once; keep `--wait-seconds` well under 30 s. |
| `epiphany` or X11 apps crash with bus error inside container | Insufficient `/dev/shm`. `scripts/launch_noca_vm.sh` sets `--shm-size=1g`. |
| Tight disk space on `/` during `--build` | Check `df -h`; prune old unused container images (`podman image prune`) or configure Podman `graphroot` on a volume with sufficient space before building. |
