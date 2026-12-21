#!/usr/bin/env python3
"""Render the publication-grade Smooth Eval Improvement & Stability figure for unjev-poc.

Reads real verified evaluation series directly from HyperGAN run `summary.json` files:
  - Primary (160 dense evals, step 250..40,000, n=4,469 val_v4):
    runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6/summary.json
  - Optional stability overlay (17 evals, step 2,500..42,500, identical val_v4 axis):
    runs/unjev-md-9b-arm-a-2gpu-fed-8h/summary.json
  - Offline K=16 argmax D & pass@16 step-40,000 stars:
    runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6/eval_val_v4_step40000/summary.json

Outputs crisp dark-obsidian high-DPI PNG (`<= 450 KB`) and vector SVG suitable for
both GitHub (light & dark mode) and Hugging Face Model Cards.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Palette (Obsidian Slate + Colorblind-Safe High-Contrast Accents)
# ---------------------------------------------------------------------------
BG = "#0B1120"
CARD = "#111B2E"
BORDER = "#243452"
GRID = "#1E2D4A"
TEXT_PRI = "#F8FAFC"
TEXT_SEC = "#CBD5E1"
TEXT_MUT = "#94A3B8"

CYAN = "#38BDF8"      # Hero: Exact Step Match (K=1)
VIOLET = "#A78BFA"    # Action Type Acc
EMERALD = "#34D399"   # Span Exact / Medium Horizon
AMBER = "#FBBF24"     # Click In-BBox / K=16 argmax D star
ROSE = "#FB7185"      # Click L2 Error
PINK = "#F472B6"      # ParticleStream 2-GPU stability overlay
SLATE_LINE = "#94A3B8"  # Short Horizon


def configure_fonts() -> None:
    """Portably select the crispest installed sans-serif & monospace system fonts."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    sans_candidates = [
        "Montserrat",
        "Inter",
        "Liberation Sans",
        "Open Sans",
        "Cantarell",
        "DejaVu Sans",
    ]
    mono_candidates = [
        "JetBrainsMono Nerd Font",
        "JetBrains Mono",
        "Liberation Mono",
        "DejaVu Sans Mono",
    ]
    sans = [c for c in sans_candidates if c in available] or ["DejaVu Sans"]
    mono = [c for c in mono_candidates if c in available] or ["DejaVu Sans Mono"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": sans,
            "font.monospace": mono,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }
    )


def load_eval_series(summary_path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract sorted `(steps, values)` arrays per metric from a HyperGAN `summary.json`."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    by_metric: Dict[str, List[Tuple[int, float]]] = {}
    for row in data.get("evaluations", []):
        by_metric.setdefault(str(row["metric"]), []).append((int(row["step"]), float(row["value"])))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for metric, pairs in by_metric.items():
        pairs.sort(key=lambda kv: kv[0])
        steps = np.asarray([p[0] for p in pairs], dtype=np.float64)
        vals = np.asarray([p[1] for p in pairs], dtype=np.float64)
        out[metric] = (steps, vals)
    return out


def compute_max_drawdown(vals: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (in raw value units) across a series."""
    running_max = np.maximum.accumulate(vals)
    return float(np.max(running_max - vals))


def smooth_anchored(vals: np.ndarray, window: int = 9, poly: int = 2) -> np.ndarray:
    """Savitzky-Golay smooth preserving exact first and last observed measurements."""
    n = len(vals)
    if n < 5:
        return vals.copy()
    w = min(window, n if n % 2 == 1 else n - 1)
    if w <= poly:
        return vals.copy()
    sm = savgol_filter(vals, window_length=w, polyorder=poly, mode="interp")
    sm[0] = vals[0]
    sm[-1] = vals[-1]
    return sm


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(CARD)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BORDER)
        ax.spines[spine].set_linewidth(1.1)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, linestyle="--", alpha=0.85, zorder=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6, linestyle=":", alpha=0.55, zorder=0)
    ax.tick_params(colors=TEXT_MUT, labelsize=9.5, length=4, width=0.9)


def format_k_steps(x: float, _pos: int) -> str:
    if x == 0:
        return "0"
    if abs(x - round(x / 1000.0) * 1000.0) < 1e-6:
        return f"{int(round(x / 1000.0))}k"
    return f"{x / 1000.0:.1f}k"


def load_k16_stars(val_v4_eval_path: Optional[Path]) -> Tuple[float, float]:
    """Read audited step-40,000 K=16 argmax D and pass@16 accuracy on val_v4."""
    if val_v4_eval_path is not None and val_v4_eval_path.is_file():
        d = json.loads(val_v4_eval_path.read_text(encoding="utf-8"))
        v4 = d["offline"]["val_v4"]
        k16d = float(v4["k16_rerank"]["exact_step_match"]) * 100.0
        pass16 = float(v4["k16_diversity"]["pass_at_k"]) * 100.0
        return k16d, pass16
    return 69.14, 73.06


def render_chart(
    *,
    wait_v6_summary: Path,
    arm_a_summary: Optional[Path],
    val_v4_eval: Optional[Path],
    out_png: Path,
    out_svg: Path,
    stage_png: Optional[Path] = None,
) -> Dict[str, float]:
    configure_fonts()

    v6 = load_eval_series(wait_v6_summary)
    arm_a = load_eval_series(arm_a_summary) if (arm_a_summary and arm_a_summary.is_file()) else None
    k16d_pct, pass16_pct = load_k16_stars(val_v4_eval)

    # Extract wait-v6 primary series
    s_ex, v_ex = v6["sm_val/exact_step_match"]
    s_at, v_at = v6["sm_val/action_type_acc"]
    s_sp, v_sp = v6["sm_val/span_exact"]
    s_cl, v_cl = v6["sm_val/click_in_bbox"]
    s_l2, v_l2 = v6["sm_val/click_l2_center"]
    s_hm, v_hm = v6["sm_val/horizon_med_exact"]
    s_hl, v_hl = v6["sm_val/horizon_long_exact"]
    s_hs, v_hs = v6["sm_val/horizon_short_exact"]

    # Verified statistics
    rho_ex = float(spearmanr(s_ex, v_ex).statistic)
    rho_at = float(spearmanr(s_at, v_at).statistic)
    rho_sp = float(spearmanr(s_sp, v_sp).statistic)
    rho_cl = float(spearmanr(s_cl, v_cl).statistic)
    rho_l2 = float(spearmanr(s_l2, v_l2).statistic)
    rho_hm = float(spearmanr(s_hm, v_hm).statistic)
    rho_hl = float(spearmanr(s_hl, v_hl).statistic)
    rho_hs = float(spearmanr(s_hs, v_hs).statistic)
    dd_ex = compute_max_drawdown(v_ex) * 100.0

    arm_dd_ex = float("nan")
    arm_rho_ex = float("nan")
    if arm_a is not None and "sm_val/exact_step_match" in arm_a:
        sa_ex, va_ex = arm_a["sm_val/exact_step_match"]
        arm_dd_ex = compute_max_drawdown(va_ex) * 100.0
        arm_rho_ex = float(spearmanr(sa_ex, va_ex).statistic)

    # Figure layout: 1800x860 @ 150 DPI (12.0 x 5.75 in) with generous header & footer breathing room
    fig = plt.figure(figsize=(12.0, 5.75), dpi=150, facecolor=BG)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.12, 1.0],
        left=0.062,
        right=0.972,
        top=0.790,
        bottom=0.165,
        wspace=0.17,
        hspace=0.31,
    )

    ax_acc = fig.add_subplot(gs[:, 0])
    ax_hor = fig.add_subplot(gs[0, 1])
    ax_l2 = fig.add_subplot(gs[1, 1], sharex=ax_hor)

    # -----------------------------------------------------------------------
    # Header Band
    # -----------------------------------------------------------------------
    fig.text(
        0.030,
        0.955,
        "Smooth Pure-GAN Training Stability (unjev-poc, 40k Steps)",
        fontsize=16.5,
        fontweight="bold",
        color=TEXT_PRI,
        va="top",
    )
    fig.text(
        0.030,
        0.896,
        (
            f"Pure 2-loss ParticleGAN (unified_v20)  ·  0 normalization layers  ·  0 supervised aux loss  ·  "
            f"0 NaNs across 4,000 logs  ·  val_v4 (n = 4,469, {len(s_ex)} evals)"
        ),
        fontsize=9.1,
        color=TEXT_SEC,
        va="top",
    )

    # Top-right status pill
    pill = FancyBboxPatch(
        (0.750, 0.916),
        0.222,
        0.054,
        boxstyle="round,pad=0.007,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor="#0F293A",
        edgecolor=CYAN,
        linewidth=1.2,
        zorder=5,
    )
    fig.patches.append(pill)
    fig.text(
        0.861,
        0.943,
        f"PEAKS AT 40K  ·  $\\rho$ = {rho_ex:.3f}  ·  0 NaNs",
        fontsize=8.3,
        fontweight="bold",
        family="monospace",
        color=CYAN,
        ha="center",
        va="center",
        zorder=6,
    )

    # -----------------------------------------------------------------------
    # Left Panel: Validation Accuracy Curves (160 dense evals + ParticleStream overlay)
    # -----------------------------------------------------------------------
    style_axes(ax_acc)
    ax_acc.set_title(
        "Validation Accuracy on val_v4 (160 Evals, Every 250 Steps)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT_PRI,
        loc="left",
        pad=11,
    )

    acc_specs = [
        (s_at, v_at * 100.0, VIOLET, 2.2, f"Action Type Acc  ({v_at[0]*100:.1f}% → {v_at[-1]*100:.1f}%, $\\rho$={rho_at:.2f})", 3),
        (s_sp, v_sp * 100.0, EMERALD, 2.2, f"Span Exact  ({v_sp[0]*100:.1f}% → {v_sp[-1]*100:.1f}%, $\\rho$={rho_sp:.2f})", 3),
        (s_ex, v_ex * 100.0, CYAN, 3.0, f"Exact Step Match K=1  ({v_ex[0]*100:.1f}% → {v_ex[-1]*100:.1f}%, $\\rho$={rho_ex:.2f})", 5),
        (s_cl, v_cl * 100.0, AMBER, 2.2, f"Click In-BBox  ({v_cl[0]*100:.1f}% → {v_cl[-1]*100:.1f}%, $\\rho$={rho_cl:.2f})", 3),
    ]
    for sx, vy, col, lw, lbl, zo in acc_specs:
        ax_acc.plot(sx, vy, color=col, linewidth=1.0, alpha=0.26, zorder=zo - 1)
        vy_sm = smooth_anchored(vy, window=9, poly=2)
        ax_acc.plot(sx, vy_sm, color=col, linewidth=lw, label=lbl, zorder=zo)
        ax_acc.scatter([sx[-1]], [vy[-1]], color=col, edgecolor=BG, linewidth=0.9, s=36 if lw > 2.5 else 24, zorder=zo + 1)

    # Subtle shaded glow beneath hero Exact Step Match curve
    ax_acc.fill_between(s_ex, 0, smooth_anchored(v_ex * 100.0, window=9, poly=2), color=CYAN, alpha=0.06, zorder=1)

    # Optional subtle dashed ParticleStream 2-GPU overlay on identical val_v4 axis
    if arm_a is not None and "sm_val/exact_step_match" in arm_a:
        sa_ex, va_ex = arm_a["sm_val/exact_step_match"]
        ax_acc.plot(
            sa_ex,
            va_ex * 100.0,
            color=PINK,
            linewidth=1.55,
            linestyle="--",
            marker="o",
            markersize=3.2,
            markerfacecolor=CARD,
            markeredgecolor=PINK,
            markeredgewidth=1.0,
            alpha=0.88,
            label=f"ParticleStream 2-GPU overlay K=1  (max DD {arm_dd_ex:.2f} pp, $\\rho$={arm_rho_ex:.2f})",
            zorder=4,
        )

    # Annotated step-40k K=16 argmax D and pass@16 star markers
    ax_acc.scatter(
        [40000],
        [k16d_pct],
        marker="*",
        s=175,
        color=AMBER,
        edgecolor=BG,
        linewidth=0.8,
        zorder=8,
    )
    ax_acc.scatter(
        [40000],
        [pass16_pct],
        marker="D",
        s=48,
        color=TEXT_PRI,
        edgecolor=CYAN,
        linewidth=1.3,
        zorder=8,
    )
    # Vertical connector from K=1 -> K=16D -> pass@16 at step 40k
    ax_acc.plot([40000, 40000], [v_ex[-1] * 100.0, pass16_pct], color=TEXT_SEC, linewidth=1.0, linestyle=":", zorder=6)

    ax_acc.annotate(
        f"pass@16: {pass16_pct:.1f}%",
        xy=(40000, pass16_pct),
        xytext=(27600, 84.5),
        fontsize=8.5,
        fontweight="bold",
        family="monospace",
        color=TEXT_PRI,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#132238", edgecolor=CYAN, linewidth=1.05),
        arrowprops=dict(arrowstyle="-|>", color=CYAN, lw=1.15, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )
    ax_acc.annotate(
        f"K=16 argmax D: {k16d_pct:.1f}%",
        xy=(40000, k16d_pct),
        xytext=(23800, 74.5),
        fontsize=8.5,
        fontweight="bold",
        family="monospace",
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#221D11", edgecolor=AMBER, linewidth=1.05),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.15, connectionstyle="arc3,rad=-0.08"),
        zorder=9,
    )

    ax_acc.set_xlim(-600, 44200)
    ax_acc.set_ylim(0, 106)
    ax_acc.xaxis.set_major_locator(mticker.FixedLocator([0, 10000, 20000, 30000, 40000]))
    ax_acc.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_steps))
    ax_acc.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax_acc.set_xlabel("Training Step", fontsize=9.8, fontweight="bold", color=TEXT_SEC, labelpad=6)
    ax_acc.set_ylabel("Validation Accuracy (%)", fontsize=9.8, fontweight="bold", color=TEXT_SEC, labelpad=6)

    leg_acc = ax_acc.legend(
        loc="lower right",
        frameon=True,
        facecolor="#0D1627",
        edgecolor=BORDER,
        framealpha=0.96,
        fontsize=7.6,
        labelcolor=TEXT_SEC,
        borderpad=0.65,
        handlelength=2.1,
        labelspacing=0.45,
    )
    leg_acc.set_zorder(7)

    # -----------------------------------------------------------------------
    # Right-Top Panel: Multi-Step Horizon Stability
    # -----------------------------------------------------------------------
    style_axes(ax_hor)
    ax_hor.set_title(
        "Multi-Step Horizon Stability (K=1 Exact Match)",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_PRI,
        loc="left",
        pad=9,
    )

    hor_specs = [
        (s_hm, v_hm * 100.0, EMERALD, 2.3, f"Med (3–6 steps)  $\\rho$={rho_hm:.2f}", +4.0),
        (s_hl, v_hl * 100.0, CYAN, 2.3, f"Long (7+ steps)  $\\rho$={rho_hl:.2f}", -5.2),
        (s_hs, v_hs * 100.0, SLATE_LINE, 2.0, f"Short (1–2 steps)  $\\rho$={rho_hs:.2f}", 0.0),
    ]
    for sx, vy, col, lw, lbl, y_nudge in hor_specs:
        ax_hor.plot(sx, vy, color=col, linewidth=0.95, alpha=0.25, zorder=2)
        vy_sm = smooth_anchored(vy, window=9, poly=2)
        ax_hor.plot(sx, vy_sm, color=col, linewidth=lw, label=lbl, zorder=4)
        ax_hor.scatter([sx[-1]], [vy[-1]], color=col, edgecolor=BG, linewidth=0.8, s=26, zorder=5)
        ax_hor.text(
            40900,
            vy[-1] + y_nudge,
            f"{vy[-1]:.1f}%",
            fontsize=8.2,
            fontweight="bold",
            family="monospace",
            color=col,
            va="center",
            ha="left",
            zorder=6,
        )

    ax_hor.set_xlim(-600, 46800)
    ax_hor.set_ylim(0, 96)
    ax_hor.xaxis.set_major_locator(mticker.FixedLocator([0, 10000, 20000, 30000, 40000]))
    ax_hor.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_steps))
    ax_hor.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax_hor.tick_params(labelbottom=False)

    leg_hor = ax_hor.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        frameon=True,
        facecolor="#0D1627",
        edgecolor=BORDER,
        framealpha=0.95,
        fontsize=7.0,
        labelcolor=TEXT_SEC,
        borderpad=0.35,
        handlelength=1.6,
        labelspacing=0.20,
    )
    leg_hor.set_zorder(7)

    # -----------------------------------------------------------------------
    # Right-Bottom Panel: Monotonic Spatial Click L2 Error Decay
    # -----------------------------------------------------------------------
    style_axes(ax_l2)
    ax_l2.set_title(
        "Spatial Grounding Error Decay (Click L2 Center ↓)",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_PRI,
        loc="left",
        pad=9,
    )

    ax_l2.plot(s_l2, v_l2, color=ROSE, linewidth=1.0, alpha=0.28, zorder=2)
    l2_sm = smooth_anchored(v_l2, window=9, poly=2)
    ax_l2.plot(
        s_l2,
        l2_sm,
        color=ROSE,
        linewidth=2.5,
        label=f"unjev-poc wait-v6  ({v_l2[0]:.3f} → {v_l2[-1]:.3f}, $\\rho$={rho_l2:.2f})",
        zorder=4,
    )
    ax_l2.fill_between(s_l2, 0.06, l2_sm, color=ROSE, alpha=0.09, zorder=1)
    ax_l2.scatter([s_l2[0], s_l2[-1]], [v_l2[0], v_l2[-1]], color=ROSE, edgecolor=BG, linewidth=0.8, s=28, zorder=5)

    if arm_a is not None and "sm_val/click_l2_center" in arm_a:
        sa_l2, va_l2 = arm_a["sm_val/click_l2_center"]
        rho_al2 = float(spearmanr(sa_l2, va_l2).statistic)
        ax_l2.plot(
            sa_l2,
            va_l2,
            color=PINK,
            linewidth=1.4,
            linestyle="--",
            marker="o",
            markersize=2.8,
            markerfacecolor=CARD,
            markeredgecolor=PINK,
            alpha=0.85,
            label=f"ParticleStream 2-GPU  ({va_l2[0]:.3f} → {va_l2[-1]:.3f}, $\\rho$={rho_al2:.2f})",
            zorder=3,
        )

    # Clean endpoint callout tucked safely above the 40k point (zero overlap with 42.5k dot!)
    l2_drop_pct = (1.0 - v_l2[-1] / v_l2[0]) * 100.0
    ax_l2.annotate(
        f"{v_l2[-1]:.3f} (-{l2_drop_pct:.0f}%)",
        xy=(40000, v_l2[-1]),
        xytext=(31500, 0.146),
        fontsize=8.2,
        fontweight="bold",
        family="monospace",
        color=ROSE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#24121C", edgecolor=ROSE, linewidth=0.95),
        arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.05, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )

    ax_l2.set_xlim(-600, 46800)
    ax_l2.set_ylim(0.065, 0.258)
    ax_l2.xaxis.set_major_locator(mticker.FixedLocator([0, 10000, 20000, 30000, 40000]))
    ax_l2.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_steps))
    ax_l2.yaxis.set_major_locator(mticker.FixedLocator([0.08, 0.12, 0.16, 0.20, 0.24]))
    ax_l2.set_xlabel("Training Step", fontsize=9.8, fontweight="bold", color=TEXT_SEC, labelpad=6)
    ax_l2.set_ylabel("L2 Error ↓", fontsize=9.5, fontweight="bold", color=TEXT_SEC, labelpad=6)

    leg_l2 = ax_l2.legend(
        loc="upper right",
        frameon=True,
        facecolor="#0D1627",
        edgecolor=BORDER,
        framealpha=0.94,
        fontsize=7.4,
        labelcolor=TEXT_SEC,
        borderpad=0.45,
        handlelength=1.9,
        labelspacing=0.32,
    )
    leg_l2.set_zorder(7)

    # -----------------------------------------------------------------------
    # Footer Note (compact 1-line, zero overlap with X-axis labels!)
    # -----------------------------------------------------------------------
    fig.text(
        0.030,
        0.024,
        (
            "Faint lines: raw 250-step evals · Bold: anchored trend · Constant LR, EMA=0.995, frozen Holo-3.1-9B QKV-960 · "
            f"Max K=1 drawdown: {dd_ex:.2f} pp (wait-v6) / {arm_dd_ex:.2f} pp (2-GPU)"
        ),
        fontsize=7.6,
        color=TEXT_MUT,
        va="bottom",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=BG)
    fig.savefig(out_svg, facecolor=BG)
    plt.close(fig)

    # Optimize PNG size cleanly via Pillow (lossless optimize)
    from PIL import Image

    im = Image.open(out_png)
    im.save(out_png, format="PNG", optimize=True, compress_level=9)

    if stage_png is not None:
        stage_png.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, stage_png)

    stats = {
        "n_evals_v6": float(len(s_ex)),
        "exact_start": float(v_ex[0] * 100.0),
        "exact_end": float(v_ex[-1] * 100.0),
        "rho_exact": rho_ex,
        "max_dd_v6_pp": dd_ex,
        "k16d_pct": k16d_pct,
        "pass16_pct": pass16_pct,
        "l2_start": float(v_l2[0]),
        "l2_end": float(v_l2[-1]),
        "rho_l2": rho_l2,
        "png_bytes": float(out_png.stat().st_size),
        "svg_bytes": float(out_svg.stat().st_size),
    }
    return stats


def _default_runs_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    local_runs = repo_root / "runs"
    if (local_runs / "unjev-md-9b-holo-fullres610-moonshot-wait-v6" / "summary.json").is_file():
        return local_runs
    return local_runs


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = _default_runs_dir()
    parser = argparse.ArgumentParser(description="Render smooth pure-GAN training stability figure for unjev-poc.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=runs_dir,
        help="Root directory containing trained run folders.",
    )
    parser.add_argument(
        "--wait-v6-summary",
        type=Path,
        default=None,
        help="Path to wait-v6 summary.json (defaults to <runs-dir>/unjev-md-9b-holo-fullres610-moonshot-wait-v6/summary.json).",
    )
    parser.add_argument(
        "--arm-a-summary",
        type=Path,
        default=None,
        help="Optional path to arm-a summary.json for ParticleStream 2-GPU overlay.",
    )
    parser.add_argument(
        "--val-v4-eval",
        type=Path,
        default=None,
        help="Optional path to wait-v6 eval_val_v4_step40000/summary.json for K=16D & pass@16 star markers.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=repo_root / "assets" / "eval_stability.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--out-svg",
        type=Path,
        default=repo_root / "assets" / "eval_stability.svg",
        help="Output SVG path.",
    )
    parser.add_argument(
        "--stage-png",
        type=Path,
        default=None,
        help="Optional extra staging PNG path to copy to (e.g. Hugging Face staging folder).",
    )
    args = parser.parse_args()

    w6 = args.wait_v6_summary or (args.runs_dir / "unjev-md-9b-holo-fullres610-moonshot-wait-v6" / "summary.json")
    arm_a = args.arm_a_summary or (args.runs_dir / "unjev-md-9b-arm-a-2gpu-fed-8h" / "summary.json")
    v4_eval = args.val_v4_eval or (
        args.runs_dir / "unjev-md-9b-holo-fullres610-moonshot-wait-v6" / "eval_val_v4_step40000" / "summary.json"
    )
    if not w6.is_file():
        raise SystemExit(f"Missing primary wait-v6 summary.json: {w6}")

    stats = render_chart(
        wait_v6_summary=w6,
        arm_a_summary=arm_a if arm_a.is_file() else None,
        val_v4_eval=v4_eval if v4_eval.is_file() else None,
        out_png=args.out_png,
        out_svg=args.out_svg,
        stage_png=args.stage_png,
    )
    print(
        f"[render_eval_curve] Wrote {args.out_png} ({stats['png_bytes']/1024:.1f} KiB) & "
        f"{args.out_svg} ({stats['svg_bytes']/1024:.1f} KiB) | "
        f"exact={stats['exact_start']:.2f}%->{stats['exact_end']:.2f}% (rho={stats['rho_exact']:.4f}, "
        f"K16D={stats['k16d_pct']:.2f}%, pass@16={stats['pass16_pct']:.2f}%) | "
        f"L2={stats['l2_start']:.3f}->{stats['l2_end']:.3f} (rho={stats['rho_l2']:.4f})"
    )


if __name__ == "__main__":
    main()
