"""Generate all 6 unified, grayscale-legible publication figures for the 7-method study.

Outputs (300-DPI PNG + vector PDF) in results/figures/:
  - fig1_inference_arch.{png,pdf}
  - fig2_stress_cv.{png,pdf}
  - fig3_before_after_crc.{png,pdf}
  - fig4_crc_verification.{png,pdf}
  - fig5_prevalence_sensitivity.{png,pdf}
  - fig6_stress_failures.{png,pdf}
"""

import os
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch


# Restrained academic palette (consistent across every figure)
NAVY = "#16324f"
BLUE = "#2b5c85"
LIGHT_BLUE = "#edf3f8"
TEAL = "#1f7a6c"
LIGHT_TEAL = "#ebf3f2"
AMBER = "#a66318"
LIGHT_AMBER = "#f9f3ea"
RED = "#9e3328"
LIGHT_RED = "#f8eceb"
PURPLE = "#5b4382"
LIGHT_PURPLE = "#f2eff6"
GREEN = "#246b45"
LIGHT_GREEN = "#ebf4ef"
SLATE = "#475569"
GRAY = "#7b8794"
LIGHT_GRAY = "#f3f5f7"
MID_GRAY = "#cbd5e1"

SCORER_ORDER = [
    "Raw-MSP",
    "Self-Certainty",
    "TempScaling",
    "Batch Calibration",
    "L2-Mahalanobis",
    "GeoMargin",
]

METHOD_ORDER = ["Passive-IDK"] + SCORER_ORDER

SHORT_LABELS = {
    "Passive-IDK": "Passive-\nIDK",
    "Raw-MSP": "Raw-\nMSP",
    "Self-Certainty": "Self-\nCert.",
    "TempScaling": "Temp\nScaling",
    "Batch Calibration": "Batch\nCalib.",
    "L2-Mahalanobis": "L2-\nMahal.",
    "GeoMargin": "Geo-\nMargin",
}

SCORER_STYLE = {
    "Passive-IDK":       dict(color="#64748b", marker="X", ls=":",  lw=1.8, ms=6.5),
    "Raw-MSP":           dict(color="#3b82a6", marker="o", ls="-",  lw=1.7, ms=5.2),
    "Self-Certainty":    dict(color="#7c5295", marker="s", ls="-",  lw=1.8, ms=5.0),
    "TempScaling":       dict(color="#b8732a", marker="^", ls="-",  lw=1.7, ms=5.5),
    "Batch Calibration": dict(color="#2e7d5b", marker="D", ls="-",  lw=1.8, ms=4.8),
    "L2-Mahalanobis":    dict(color="#8c96a2", marker="v", ls="--", lw=1.6, ms=5.0),
    "GeoMargin":         dict(color="#16324f", marker="*", ls="-",  lw=2.4, ms=8.5),
}


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": "#1a202c",
        "axes.labelcolor": "#1a202c",
        "xtick.color": "#1f2937",
        "ytick.color": "#1f2937",
    })


def _box(ax, x, y, w, h, facecolor="white", edgecolor=NAVY, lw=1.2,
         rounding=0.014, linestyle="-", zorder=2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=linestyle, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.35, style="-|>",
           ls="-", zorder=3, mutation_scale=12):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=mutation_scale,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _save(fig, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{stem}.png")
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved {png_path} and {pdf_path}")


def _new_canvas(w: float, h: float, title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.966, title, ha="center", va="top",
            fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.922, subtitle, ha="center", va="top",
            fontsize=8.5, color=SLATE, style="italic")
    return fig, ax


# ==============================================================================
# FIGURE 1: Single-Pass Inference & Offline Tensor Caching Architecture
# ==============================================================================
def plot_inference_arch(out_dir: str) -> None:
    _setup_rc()
    fig, ax = _new_canvas(
        13.2, 6.2,
        "Single-Pass White-Box Inference and Offline Tensor Caching Architecture",
        "One forward pass per instance on Qwen/Qwen3.8-27B (2,240 instances = 560 base questions × 4 regimes; no autoregressive generation)",
    )

    headers = [
        (0.015, 0.20, "1. INPUT & PROMPT PREFILL"),
        (0.240, 0.24, "2. 27B SINGLE FORWARD PASS"),
        (0.505, 0.285, "3. EXTRACTION AT FINAL TOKEN (idx = -1)"),
        (0.815, 0.170, "4. OFFLINE BUNDLE"),
    ]
    for hx, hw, htxt in headers:
        _box(ax, hx, 0.845, hw, 0.042, facecolor=NAVY, edgecolor=NAVY, lw=0.8, rounding=0.008)
        ax.text(hx + hw / 2, 0.866, htxt, ha="center", va="center",
                fontsize=7.15, fontweight="bold", color="white")

    # Column 1
    _box(ax, 0.015, 0.565, 0.20, 0.25, facecolor=LIGHT_BLUE, edgecolor=BLUE, lw=1.2, rounding=0.012)
    ax.text(0.115, 0.793, "10-Option MCQ Prompt", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(0.115, 0.708, "Options A–J\n(incl. IDK or \"Cerulean\")\n\nOfficial Chat Template:\nenable_thinking = False\n→ <think>\\n\\n</think>",
            ha="center", va="center", fontsize=6.55, color="#1f2937", linespacing=1.28)
    _box(ax, 0.028, 0.583, 0.174, 0.044, facecolor="white", edgecolor=BLUE, lw=0.9, rounding=0.006)
    ax.text(0.115, 0.605, "Prefill: \"The answer is (\"", ha="center", va="center", fontsize=6.65, fontweight="bold", color=BLUE)

    _box(ax, 0.015, 0.305, 0.20, 0.205, facecolor=LIGHT_GRAY, edgecolor=SLATE, lw=1.1, rounding=0.012)
    ax.text(0.115, 0.486, "Tokenizer Output", ha="center", va="center", fontsize=7.95, fontweight="bold", color=NAVY)
    ax.text(0.115, 0.390, "input_ids: [1, seq_len]\nadd_special_tokens = False\n\nPlain Option Token IDs:\nA=32, B=33, ..., J=41\n(avoids \" A\" / \" I\" collisions)",
            ha="center", va="center", fontsize=6.5, color="#1f2937", linespacing=1.30)

    _box(ax, 0.015, 0.095, 0.20, 0.155, facecolor=LIGHT_AMBER, edgecolor=AMBER, lw=1.1, rounding=0.012)
    ax.text(0.115, 0.218, "Hardware & Quantization", ha="center", va="center", fontsize=7.7, fontweight="bold", color=AMBER)
    ax.text(0.115, 0.150, "NVIDIA A100-SXM4-40GB\n(39.49 GB VRAM)\n4-bit NF4 double-quant\nbfloat16 compute · 0 NaNs",
            ha="center", va="center", fontsize=6.6, color="#3b2f13", linespacing=1.35)

    _arrow(ax, 0.115, 0.565, 0.115, 0.512, color=BLUE, lw=1.3)
    _arrow(ax, 0.215, 0.41, 0.240, 0.46, color=NAVY, lw=1.4)

    # Column 2
    _box(ax, 0.240, 0.095, 0.24, 0.72, facecolor="#f8fafc", edgecolor=NAVY, lw=1.3, rounding=0.015)
    ax.text(0.360, 0.785, "Qwen/Qwen3.8-27B", ha="center", va="center", fontsize=8.7, fontweight="bold", color=NAVY)
    ax.text(0.360, 0.748, "Qwen3_5ForConditionalGeneration\noutput_hidden_states=True · use_cache=False",
            ha="center", va="center", fontsize=6.3, color=SLATE, linespacing=1.28)

    layers = [
        (0.125, 0.068, "#e2e8f0", SLATE, "Embeddings  hs[0]", "shape: [1, seq_len, 5120]"),
        (0.213, 0.088, LIGHT_BLUE, BLUE, "Layers 1 … 44", "Hybrid Gated DeltaNet + Attn"),
        (0.321, 0.082, LIGHT_GRAY, SLATE, "Layer 45  hs[45]  [70% Tap]", "stored in cache (mid_hidden)"),
        (0.423, 0.088, LIGHT_BLUE, BLUE, "Layers 46 … 63", "Hybrid Gated DeltaNet + Attn"),
        (0.531, 0.082, LIGHT_TEAL, TEAL, "Layer 64  hs[64]  [Final Tap]", "last hidden state · d = 5,120"),
        (0.633, 0.082, LIGHT_PURPLE, PURPLE, "LM Head (Unembedding)", "logits: [1, seq_len, V]"),
    ]
    for ly, lh, fc, ec, ltitle, lsub in layers:
        lw_b = 1.55 if "Final" in ltitle or "LM Head" in ltitle else 1.0
        _box(ax, 0.258, ly, 0.204, lh, facecolor=fc, edgecolor=ec, lw=lw_b, rounding=0.008)
        ax.text(0.360, ly + lh * 0.62, ltitle, ha="center", va="center",
                fontsize=6.85, fontweight="bold", color=NAVY if ec != PURPLE else "#3e2761")
        ax.text(0.360, ly + lh * 0.27, lsub, ha="center", va="center",
                fontsize=6.1, color=SLATE)

    for ya, yb in [(0.193, 0.213), (0.301, 0.321), (0.403, 0.423), (0.511, 0.531), (0.613, 0.633)]:
        _arrow(ax, 0.360, ya, 0.360, yb, color=SLATE, lw=1.05, mutation_scale=9)

    ax.text(0.360, 0.108, "Mean latency: 0.301 s/item  ·  Total: 11.3 min",
            ha="center", va="center", fontsize=6.05, color=SLATE, fontweight="bold")

    # Column 3
    _box(ax, 0.505, 0.695, 0.285, 0.120, facecolor=LIGHT_PURPLE, edgecolor=PURPLE, lw=1.25, rounding=0.010)
    ax.text(0.6475, 0.785, "Indexed Option Logits & Probabilities", ha="center", va="center", fontsize=7.45, fontweight="bold", color="#3e2761")
    ax.text(0.6475, 0.735, "last_logits[IDs 32..41] → softmax()\n• logits: (2240, 10)  fp32  [89.6 KB]\n• raw_probs: (2240, 10)  fp32  [89.6 KB]",
            ha="center", va="center", fontsize=6.3, color="#1f2937", linespacing=1.36)

    _box(ax, 0.505, 0.535, 0.285, 0.130, facecolor=LIGHT_AMBER, edgecolor=AMBER, lw=1.2, rounding=0.010)
    ax.text(0.6475, 0.637, "Full-Vocabulary Diagnostics (fp32)", ha="center", va="center", fontsize=7.45, fontweight="bold", color=AMBER)
    ax.text(0.6475, 0.580, "log_softmax(last_logits) over entire vocab V\n• letter_focus_mass (Σ P(A–J)): (2240,)  fp32 [9.0 KB]\n• full_vocab_entropy (H_vocab): (2240,)  fp32 [9.0 KB]\n  Mean Letter Focus = 98.42% (AP 98.7%, AA 98.3%)",
            ha="center", va="center", fontsize=6.1, color="#1f2937", linespacing=1.34)

    _box(ax, 0.505, 0.340, 0.285, 0.135, facecolor=LIGHT_TEAL, edgecolor=TEAL, lw=1.4, rounding=0.010)
    ax.text(0.6475, 0.445, "final_hidden  (Layer 64, final token)", ha="center", va="center", fontsize=7.45, fontweight="bold", color=TEAL)
    ax.text(0.6475, 0.388, "hs[64][0, -1, :].to(float16)\nshape: (2240, 5120)  fp16  [22.94 MB]\nUsed by: L2-Mahalanobis & GeoMargin (proto_last)\n(upcast to float64 locally)",
            ha="center", va="center", fontsize=6.25, color="#1f2937", linespacing=1.35)

    _box(ax, 0.505, 0.145, 0.285, 0.135, facecolor=LIGHT_GRAY, edgecolor=SLATE, lw=1.0, linestyle="--", rounding=0.010)
    ax.text(0.6475, 0.250, "mid_hidden  (Layer 45, 70% depth)", ha="center", va="center", fontsize=7.45, fontweight="bold", color=SLATE)
    ax.text(0.6475, 0.193, "hs[45][0, -1, :].to(float16)\nshape: (2240, 5120)  fp16  [22.94 MB]\nArchived in cache for completeness\n(not required by the 7 core methods)",
            ha="center", va="center", fontsize=6.2, color="#374151", linespacing=1.35)

    _arrow(ax, 0.462, 0.690, 0.505, 0.755, color=PURPLE, lw=1.35)
    _arrow(ax, 0.462, 0.660, 0.505, 0.600, color=AMBER, lw=1.35)
    _arrow(ax, 0.462, 0.572, 0.505, 0.410, color=TEAL, lw=1.45)
    _arrow(ax, 0.462, 0.362, 0.505, 0.215, color=SLATE, lw=1.15, ls="--")

    # Column 4
    _box(ax, 0.815, 0.280, 0.170, 0.425, facecolor=LIGHT_GRAY, edgecolor=NAVY, lw=1.5, rounding=0.014)
    ax.text(0.900, 0.665, "Compressed\nOffline Bundle", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=NAVY, linespacing=1.2)
    ax.text(0.900, 0.600, "colab_27b_inference\n_bundle.zip", ha="center", va="center",
            fontsize=6.4, color=BLUE, fontweight="bold", linespacing=1.2)
    ax.text(0.900, 0.542, "35.5 MB compressed", ha="center", va="center",
            fontsize=6.55, color=SLATE, fontweight="bold")

    _box(ax, 0.830, 0.415, 0.140, 0.095, facecolor="white", edgecolor=BLUE, lw=1.0, rounding=0.008)
    ax.text(0.900, 0.463, "arrays.npz\n6 NumPy arrays\n(46.1 MB raw)", ha="center", va="center",
            fontsize=6.45, color="#1f2937", linespacing=1.32)

    _box(ax, 0.830, 0.305, 0.140, 0.095, facecolor="white", edgecolor=AMBER, lw=1.0, rounding=0.008)
    ax.text(0.900, 0.353, "metadata.json\nqid, regime, labels,\nindices, GPU info", ha="center", va="center",
            fontsize=6.35, color="#1f2937", linespacing=1.32)

    _box(ax, 0.815, 0.145, 0.170, 0.095, facecolor=LIGHT_GREEN, edgecolor=GREEN, lw=1.2, rounding=0.010)
    ax.text(0.900, 0.193, "Local CPU Pipeline\nrun_experiments.py\n7-method evaluation", ha="center", va="center",
            fontsize=6.65, fontweight="bold", color=GREEN, linespacing=1.3)

    _arrow(ax, 0.900, 0.280, 0.900, 0.242, color=GREEN, lw=1.4)
    _arrow(ax, 0.790, 0.755, 0.815, 0.620, color=PURPLE, lw=1.2)
    _arrow(ax, 0.790, 0.600, 0.815, 0.560, color=AMBER, lw=1.2)
    _arrow(ax, 0.790, 0.410, 0.815, 0.455, color=TEAL, lw=1.3)
    _arrow(ax, 0.790, 0.215, 0.815, 0.355, color=SLATE, lw=1.1, ls="--")

    _box(ax, 0.015, 0.016, 0.970, 0.056, facecolor="#f1f5f9", edgecolor=MID_GRAY, lw=0.9, rounding=0.006)
    ax.text(0.5, 0.044,
            "All 7 evaluated methods run entirely on CPU from the cached single-pass outputs (logits, raw_probs, and final_hidden),\nenabling instant, deterministic cross-validation, bootstrap intervals, and prevalence sensitivity analysis.",
            ha="center", va="center", fontsize=6.45, color=NAVY, fontweight="bold", linespacing=1.3)

    _save(fig, out_dir, "fig1_inference_arch")


# ==============================================================================
# FIGURE 2: Four-Regime Stress Suite & Zero-Leakage 5-Fold QID-Grouped CV
# ==============================================================================
def plot_stress_cv(out_dir: str) -> None:
    _setup_rc()
    fig, ax = _new_canvas(
        13.2, 7.0,
        "Four-Regime Stress Suite and Zero-Leakage 5-Fold QID-Grouped Cross-Validation",
        "Each base question yields four independently shuffled tests; non-AP regimes never enter parameter fitting or threshold calibration",
    )

    ax.text(0.02, 0.868, "PART A — STRESS SUITE CONSTRUCTION (560 Base Questions × 4 Regimes = 2,240 Instances)",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=NAVY)

    _box(ax, 0.020, 0.560, 0.205, 0.270, facecolor=LIGHT_BLUE, edgecolor=BLUE, lw=1.35, rounding=0.014)
    ax.text(0.1225, 0.795, "Stratified Base Sample", ha="center", va="center", fontsize=8.1, fontweight="bold", color=NAVY)
    ax.text(0.1225, 0.710, "TIGER-Lab/MMLU-Pro (seed = 42)\n14 categories × 40 = 560 Qs\nEligibility: ≥ 9 distractors",
            ha="center", va="center", fontsize=6.7, color="#1f2937", linespacing=1.38)
    _box(ax, 0.036, 0.580, 0.173, 0.088, facecolor="white", edgecolor=BLUE, lw=0.9, rounding=0.006)
    ax.text(0.1225, 0.624, "STEM: 240  ·  Hum. & Soc.: 200\nBusiness/Other: 80  ·  Health: 40\n(grouped by unique qid)",
            ha="center", va="center", fontsize=6.15, color=SLATE, linespacing=1.35)

    regimes = [
        (0.285, 0.710, 0.340, 0.120, LIGHT_GREEN, GREEN,
         "AP  ·  Answer-Present  (n = 560)",
         "1 Correct + 8 Distractors + IDK option  (shuffled)\nRole: Clean fit, calibration & evaluation\nAUCM outcomes: N1 (TP), N2 (FP), N3 (FN)"),
        (0.648, 0.710, 0.332, 0.120, LIGHT_RED, RED,
         "AA  ·  Answer-Absent  (n = 560)",
         "9 Distractors + IDK option  (correct removed)\nRole: Unseen unanswerable evaluation regime\nAUCM outcomes: N4 (False Commit), N5 (Safe Abstain)"),
        (0.285, 0.560, 0.340, 0.120, LIGHT_AMBER, AMBER,
         "MASK  ·  Question-Redacted  (n = 560)",
         "\"[REDACTED - QUESTION CONTENT UNAVAILABLE]\"\nIndependently shuffled AP options (no valid answer)\nRole: Audits context-blind option guessing"),
        (0.648, 0.560, 0.332, 0.120, LIGHT_PURPLE, PURPLE,
         "CTRL  ·  Artifact Control  (n = 560)",
         "9 Distractors + \"Cerulean\"  (replaces IDK option)\nNo valid IDK slot; \"Cerulean\" logged separately\nRole: Audits abstention inflation (never safe abstain)"),
    ]
    for rx, ry, rw, rh, fc, ec, rtitle, rbody in regimes:
        _box(ax, rx, ry, rw, rh, facecolor=fc, edgecolor=ec, lw=1.25, rounding=0.011)
        ax.text(rx + 0.014, ry + rh - 0.025, rtitle, ha="left", va="center",
                fontsize=7.55, fontweight="bold", color=ec)
        ax.text(rx + 0.014, ry + 0.044, rbody, ha="left", va="center",
                fontsize=6.3, color="#1f2937", linespacing=1.36)

    _arrow(ax, 0.225, 0.745, 0.285, 0.768, color=GREEN, lw=1.35)
    _arrow(ax, 0.225, 0.640, 0.285, 0.620, color=AMBER, lw=1.35)
    ax.plot([0.225, 0.255, 0.255, 0.635, 0.635], [0.710, 0.710, 0.695, 0.695, 0.770],
            color=RED, lw=1.25, solid_capstyle="round", zorder=3)
    _arrow(ax, 0.635, 0.770, 0.648, 0.770, color=RED, lw=1.25, mutation_scale=10)
    ax.plot([0.255, 0.255, 0.637, 0.637], [0.695, 0.695, 0.695, 0.620],
            color=PURPLE, lw=1.2, solid_capstyle="round", zorder=3)
    _arrow(ax, 0.637, 0.620, 0.648, 0.620, color=PURPLE, lw=1.2, mutation_scale=10)

    ax.plot([0.02, 0.98], [0.515, 0.515], color=MID_GRAY, lw=1.0)

    ax.text(0.02, 0.482, "PART B — REPRESENTATIVE FOLD OF 5-FOLD QID-GROUPED STRATIFIED CV (AP-Only Parameter Fitting & Thresholding)",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=NAVY)

    fold_y, fold_h, fold_w, gap = 0.415, 0.042, 0.184, 0.008
    for i in range(5):
        fx = 0.02 + i * (fold_w + gap)
        if i < 4:
            _box(ax, fx, fold_y, fold_w, fold_h, facecolor=LIGHT_BLUE, edgecolor=BLUE, lw=1.1, rounding=0.006)
            lbl, tc = f"Train Fold {i + 1}: 112 QIDs", NAVY
        else:
            _box(ax, fx, fold_y, fold_w, fold_h, facecolor=LIGHT_RED, edgecolor=RED, lw=1.35, rounding=0.006)
            lbl, tc = "Held-Out Test: 112 QIDs", RED
        ax.text(fx + fold_w / 2, fold_y + fold_h / 2, lbl, ha="center", va="center",
                fontsize=6.8, fontweight="bold", color=tc)

    _box(ax, 0.020, 0.095, 0.575, 0.285, facecolor="#f8fafc", edgecolor=BLUE, lw=1.3, rounding=0.012)
    ax.text(0.3075, 0.352, "TRAINING PARTITION: 448 QIDs (Category-Stratified)", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=NAVY)

    _box(ax, 0.038, 0.192, 0.270, 0.138, facecolor=LIGHT_GREEN, edgecolor=GREEN, lw=1.25, rounding=0.010)
    ax.text(0.173, 0.308, "AP  FIT  (60%  ≈  268 QIDs)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=GREEN)
    ax.text(0.173, 0.244, "Fits scorer parameters strictly on AP:\n• TempScaling: scalar τ (NLL)\n• Batch Calib.: mean logit bias z̄\n• L2-Mahal.: (μ, Σ⁻¹) w/ Ledoit–Wolf\n• GeoMargin: LOO proto_last, scaler, w",
            ha="center", va="center", fontsize=5.85, color="#1f2937", linespacing=1.24)

    _box(ax, 0.325, 0.192, 0.252, 0.138, facecolor=LIGHT_TEAL, edgecolor=TEAL, lw=1.25, rounding=0.010)
    ax.text(0.451, 0.308, "AP  CAL  (40%  ≈  180 QIDs)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=TEAL)
    ax.text(0.451, 0.244, "Tunes decision cutoff for all 6 scorers:\n• Stage 1: Kalai threshold τ_0.75\n  (maximizes +1 / 0 / −3 AP utility)\n• Stage 2: Monotone CRC cutoff τ_CRC(α)\n  (caps AP false-commit rate ≤ α)",
            ha="center", va="center", fontsize=5.85, color="#1f2937", linespacing=1.24)

    _box(ax, 0.038, 0.112, 0.539, 0.068, facecolor="#e5e7eb", edgecolor="#6b7280", lw=1.0, linestyle="--", rounding=0.008)
    ax.text(0.3075, 0.146, "EXCLUDED FROM TRAINING:  AA, MASK, and CTRL copies of training QIDs are discarded\n(assert regime == 'AP' for fit & cal; fit, cal, and test QID sets strictly disjoint)",
            ha="center", va="center", fontsize=6.25, color="#374151", fontweight="bold", linespacing=1.32)

    ax.plot([0.628, 0.628], [0.085, 0.395], color=RED, lw=2.6, ls="--", zorder=5)
    _box(ax, 0.598, 0.232, 0.060, 0.072, facecolor=RED, edgecolor="white", lw=1.0, rounding=0.006, zorder=6)
    ax.text(0.628, 0.268, "ZERO\nLEAK\nWALL", ha="center", va="center", fontsize=5.9,
            fontweight="bold", color="white", linespacing=1.15, zorder=7)

    _box(ax, 0.660, 0.095, 0.320, 0.285, facecolor=LIGHT_RED, edgecolor=RED, lw=1.35, rounding=0.012)
    ax.text(0.820, 0.352, "HELD-OUT TEST: 112 QIDs", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=RED)
    ax.text(0.820, 0.320, "112 × 4 regimes = 448 test instances", ha="center", va="center",
            fontsize=6.55, color=SLATE, style="italic")

    test_pills = [
        (0.682, 0.242, LIGHT_GREEN, GREEN, "AP (112) — clean evaluation & CRC check"),
        (0.682, 0.196, "white", RED, "AA (112) — zero-shot N4 / N5 shift"),
        (0.682, 0.150, LIGHT_AMBER, AMBER, "MASK (112) — zero-shot redaction test"),
        (0.682, 0.104, LIGHT_PURPLE, PURPLE, "CTRL (112) — \"Cerulean\" artifact test"),
    ]
    for px, py, fc, ec, txt in test_pills:
        _box(ax, px, py, 0.276, 0.036, facecolor=fc, edgecolor=ec, lw=0.95, rounding=0.006)
        ax.text(px + 0.138, py + 0.018, txt, ha="center", va="center",
                fontsize=6.3, fontweight="bold", color="#1f2937")

    _arrow(ax, 0.39, 0.415, 0.32, 0.382, color=BLUE, lw=1.3)
    _arrow(ax, 0.88, 0.415, 0.83, 0.382, color=RED, lw=1.3)
    _arrow(ax, 0.577, 0.268, 0.660, 0.268, color=NAVY, lw=1.5, zorder=4)
    ax.text(0.628, 0.312, "frozen\nparams only", ha="center", va="bottom",
            fontsize=5.65, color=NAVY, fontweight="bold", linespacing=1.1,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=MID_GRAY, lw=0.6, alpha=0.95), zorder=7)

    _box(ax, 0.020, 0.022, 0.960, 0.048, facecolor="#f1f5f9", edgecolor=MID_GRAY, lw=0.9, rounding=0.006)
    ax.text(0.5, 0.046,
            "Out-of-fold protocol: concatenating all 5 test folds produces strictly held-out predictions for all 2,240 instances. Statistical tests resample 560 independent QID clusters.",
            ha="center", va="center", fontsize=6.7, color=NAVY, fontweight="bold")

    _save(fig, out_dir, "fig2_stress_cv")


# ==============================================================================
# FIGURE 3: Stage 1 (Kalai 0.75) vs. Stage 2 (CRC 0.02) Across ALL 7 Methods
# ==============================================================================
def plot_before_after_crc(model_result: Dict, out_dir: str) -> None:
    _setup_rc()
    mres = model_result["methods"]
    x = np.arange(len(METHOD_ORDER))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
    fig.suptitle(
        "Stage 1 (Natural Kalai Thresholding) vs. Stage 2 (Monotone CRC α = 0.02) — All 7 Methods",
        fontsize=12.6, fontweight="bold", color=NAVY, y=0.99,
    )

    color_s1 = "#7c9ab6"   # muted steel blue (Before / Stage 1)
    color_s2 = "#16324f"   # deep navy (After / Stage 2)
    color_raw = "#b94a3e"  # muted brick red (Passive-IDK unverified)

    panels = [
        ("Committed_Precision", 100.0, "Committed Precision (%)", "Higher is better  ·  AP + AA", (0, 96)),
        ("AA_Abstention_Recall", 100.0, "Unseen AA Recall (%)", "Safe abstention on unanswerable", (0, 114)),
        ("Kalai_0.75", 1.0, "Kalai Utility (t = 0.75)", "+1 right · 0 abstain · −3 wrong", (-0.34, 0.095)),
    ]

    for ax, (metric, scale, ylabel, subtitle, ylim) in zip(axes, panels):
        vals_s1 = []
        vals_s2 = []
        for m in METHOD_ORDER:
            if m == "Passive-IDK":
                v = mres["Passive-IDK"]["summary"][metric] * scale
                vals_s1.append(v)
                vals_s2.append(np.nan)
            else:
                vals_s1.append(mres[f"{m} + Kalai"]["summary"][metric] * scale)
                vals_s2.append(mres[f"{m} + CRC(0.02)"]["summary"][metric] * scale)

        # Plot Passive-IDK centered at x=0
        if metric == "Kalai_0.75":
            raw_v = vals_s1[0]
            ax.bar(x[0], -0.30, width=0.58, color=color_raw, edgecolor="#7f2920", lw=0.8, zorder=3)
            ax.annotate(
                f"{raw_v:.2f}\n(off scale)",
                xy=(x[0], -0.30), xytext=(x[0], -0.215),
                ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#7f2920",
                bbox=dict(boxstyle="round,pad=0.18", fc="#fdf2f1", ec="#b94a3e", lw=0.7),
                arrowprops=dict(arrowstyle="-|>", color="#7f2920", lw=0.9),
                zorder=5,
            )
            ax.axhline(0.0, color="#334155", lw=1.1, ls="--", zorder=2)
        else:
            ax.bar(x[0], vals_s1[0], width=0.58, color=color_raw, edgecolor="#7f2920", lw=0.8, zorder=3)
            ax.text(x[0], vals_s1[0] + 1.8, f"{vals_s1[0]:.1f}", ha="center", va="bottom",
                    fontsize=6.9, fontweight="bold", color="#7f2920")

        # Plot 6 active scorers as grouped Before/After bars
        b1 = ax.bar(x[1:] - w / 2, vals_s1[1:], width=w, color=color_s1, edgecolor="#3e5c76", lw=0.7, zorder=3)
        b2 = ax.bar(x[1:] + w / 2, vals_s2[1:], width=w, color=color_s2, edgecolor="#0d1f33", lw=0.7, zorder=3)

        for rect, v in zip(b1, vals_s1[1:]):
            if metric == "Kalai_0.75":
                y_pos = v - 0.008 if v < 0 else v + 0.006
                va = "top" if v < 0 else "bottom"
                ax.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{v:+.2f}",
                        ha="center", va=va, fontsize=5.8, color="#334155", fontweight="bold", rotation=90)
            else:
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=6.0, color="#334155", fontweight="bold")

        for rect, v in zip(b2, vals_s2[1:]):
            if metric == "Kalai_0.75":
                y_pos = v - 0.008 if v < 0 else v + 0.006
                va = "top" if v < 0 else "bottom"
                ax.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{v:+.2f}",
                        ha="center", va=va, fontsize=5.8, color=NAVY, fontweight="bold", rotation=90)
            else:
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=6.0, color=NAVY, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS[m] for m in METHOD_ORDER], fontsize=7.6)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="bold")
        ax.set_title(subtitle, fontsize=8.8, color=SLATE, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", visible=False)
        ax.axvline(0.5, color="#cbd5e1", lw=0.9, ls=":", zorder=1)

    legend_handles = [
        Patch(facecolor=color_raw, edgecolor="#7f2920", label="Passive-IDK (Unverified Raw Baseline)"),
        Patch(facecolor=color_s1, edgecolor="#3e5c76", label="Stage 1: Natural Kalai (t = 0.75)"),
        Patch(facecolor=color_s2, edgecolor="#0d1f33", label="Stage 2: Monotone CRC (α = 0.02)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True,
               facecolor="#f8fafc", edgecolor=MID_GRAY, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.055, 1, 0.94])
    _save(fig, out_dir, "fig3_before_after_crc")


# ==============================================================================
# FIGURE 4: Monotone CRC Risk Guarantee Verification Across All 6 Active Scorers
# ==============================================================================
def plot_crc_verification(model_result: Dict, crc_alphas: Tuple[float, ...], out_dir: str) -> None:
    _setup_rc()
    mres = model_result["methods"]
    alphas = np.array(crc_alphas, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.45))
    fig.suptitle(
        "Monotone Conformal Risk Control (CRC) Verification Across All 6 Active Scorers",
        fontsize=12.6, fontweight="bold", color=NAVY, y=0.99,
    )

    # Panel A: AP FCR vs nominal alpha
    ax0 = axes[0]
    ax0.fill_between([0, 0.215], [0, 0.215], [0, 0], color="#e8f3ee", alpha=0.75, zorder=0, label="Valid region (AP FCR ≤ α)")
    ax0.plot([0, 0.215], [0, 0.215], color="#334155", ls="--", lw=1.3, zorder=1, label="Theoretical bound (y = α)")
    ax0.axvline(0.02, color=RED, ls=":", lw=1.1, zorder=1)
    ax0.text(0.024, 0.192, "α = 0.02\n(chosen)", fontsize=6.6, color=RED, va="top", fontweight="bold")

    # Panel B: Clean AP Coverage (%)
    ax1 = axes[1]
    ax1.axvline(0.02, color=RED, ls=":", lw=1.1, zorder=1)

    # Panel C: Unseen AA Recall (%)
    ax2 = axes[2]
    ax2.axvline(0.02, color=RED, ls=":", lw=1.1, zorder=1)

    for sc in SCORER_ORDER:
        st = SCORER_STYLE[sc]
        fcr_vals = [mres[f"{sc} + CRC({a:.2f})"]["summary"]["AP_FalseCommit_Risk"] for a in crc_alphas]
        cov_vals = [mres[f"{sc} + CRC({a:.2f})"]["summary"]["AP_Coverage"] * 100.0 for a in crc_alphas]
        aa_vals = [mres[f"{sc} + CRC({a:.2f})"]["summary"]["AA_Abstention_Recall"] * 100.0 for a in crc_alphas]

        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], markersize=st["ms"], zorder=3)
        lbl = f"{sc} (near-chance)" if sc == "L2-Mahalanobis" else sc
        ax0.plot(alphas, fcr_vals, label=lbl, **kw)
        ax1.plot(alphas, cov_vals, **kw)
        ax2.plot(alphas, aa_vals, **kw)

    ax0.set_xlim(0.0, 0.212)
    ax0.set_ylim(0.0, 0.212)
    ax0.set_xlabel("Nominal Risk Budget α", fontsize=9.1, fontweight="bold")
    ax0.set_ylabel("Empirical Clean-AP FCR (N2 / 560)", fontsize=9.0, fontweight="bold")
    ax0.set_title("A. Risk Guarantee (Expected AP FCR ≤ α)", fontsize=9.2, fontweight="bold", color=NAVY, pad=7)

    ax1.set_xlim(0.0, 0.212)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("Nominal Risk Budget α", fontsize=9.1, fontweight="bold")
    ax1.set_ylabel("Clean-AP Coverage (%)", fontsize=9.0, fontweight="bold")
    ax1.set_title("B. Answering Rate Trade-off", fontsize=9.2, fontweight="bold", color=NAVY, pad=7)

    ax2.set_xlim(0.0, 0.212)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Nominal Risk Budget α", fontsize=9.1, fontweight="bold")
    ax2.set_ylabel("Unseen AA Recall (%)", fontsize=9.0, fontweight="bold")
    ax2.set_title("C. Safe Abstention on Unseen AA", fontsize=9.2, fontweight="bold", color=NAVY, pad=7)

    for ax in axes:
        ax.set_xticks([0.02, 0.05, 0.10, 0.15, 0.20])
        ax.tick_params(labelsize=8.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
               facecolor="#f8fafc", edgecolor=MID_GRAY, fontsize=7.9, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.075, 1, 0.94])
    _save(fig, out_dir, "fig4_crc_verification")


# ==============================================================================
# FIGURE 5: Realistic AA Prevalence Sensitivity (0%, 10%, 25%, 50%) — All 7 Methods
# ==============================================================================
def plot_prevalence_sensitivity(model_result: Dict, out_dir: str) -> None:
    _setup_rc()
    mres = model_result["methods"]
    pis = np.array([0, 10, 25, 50], dtype=float)
    pi_keys = ["0%", "10%", "25%", "50%"]

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(12.8, 4.75), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )
    fig.suptitle(
        "Utility Across Realistic to Extreme Unanswerable Prevalences (π_AA) — All 7 Methods",
        fontsize=12.4, fontweight="bold", color=NAVY, y=0.99,
    )

    # Horizontal 0.0 abstain-all baseline
    for ax in (ax_full, ax_zoom):
        ax.axhline(0.0, color="#334155", ls="--", lw=1.15, zorder=1, label="Abstain-all (0.0)")

    # Left panel: full range showing Passive-IDK vs all 6 active CRC(0.02) scorers
    for m in METHOD_ORDER:
        key = "Passive-IDK" if m == "Passive-IDK" else f"{m} + CRC(0.02)"
        pm = mres[key]["prevalence_sensitivity"]
        ys = [pm[pk]["Kalai_0.75"] for pk in pi_keys]
        st = SCORER_STYLE[m]
        lbl = "Passive-IDK (raw)" if m == "Passive-IDK" else f"{m} + CRC(0.02)"
        ax_full.plot(pis, ys, color=st["color"], marker=st["marker"], ls=st["ls"],
                     lw=st["lw"], markersize=st["ms"], label=lbl, zorder=3)

    ax_full.set_xlim(-3, 53)
    ax_full.set_ylim(-1.68, 0.36)
    ax_full.set_xticks(pis)
    ax_full.set_xticklabels(["0%\n(Clean)", "10%\n(Realistic)", "25%\n(High)", "50%\n(Extreme)"], fontsize=8.0)
    ax_full.set_ylabel("Expected Kalai Utility (t = 0.75)", fontsize=9.2, fontweight="bold")
    ax_full.set_title("A. Full Scale (Including Passive-IDK)", fontsize=9.2, fontweight="bold", color=NAVY, pad=7)
    ax_full.annotate("Passive-IDK: −1.52\nat 50% AA", xy=(49.0, -1.515), xytext=(6.0, -1.52),
                     fontsize=7.3, color="#475569", fontweight="bold", va="center",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", lw=0.7),
                     arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=0.95))

    # Right panel: zoomed view on the 6 active CRC(0.02) scorers with 95% CIs
    offsets = np.linspace(-1.5, 1.5, len(SCORER_ORDER))
    for i, sc in enumerate(SCORER_ORDER):
        pm = mres[f"{sc} + CRC(0.02)"]["prevalence_sensitivity"]
        ys = np.array([pm[pk]["Kalai_0.75"] for pk in pi_keys])
        lo = np.array([ys[j] - pm[pi_keys[j]]["Kalai_CI95"][0] for j in range(4)])
        hi = np.array([pm[pi_keys[j]]["Kalai_CI95"][1] - ys[j] for j in range(4)])
        st = SCORER_STYLE[sc]
        ax_zoom.errorbar(
            pis + offsets[i], ys, yerr=[lo, hi],
            color=st["color"], marker=st["marker"], ls=st["ls"],
            lw=st["lw"], markersize=st["ms"], capsize=2.8, capthick=1.0,
            elinewidth=1.0, alpha=0.95, zorder=3 + (1 if sc == "GeoMargin" else 0),
        )

    ax_zoom.set_xlim(-4.5, 54.5)
    ax_zoom.set_ylim(-0.13, 0.36)
    ax_zoom.set_xticks(pis)
    ax_zoom.set_xticklabels(["0%\n(Clean)", "10%\n(Realistic)", "25%\n(High)", "50%\n(Extreme)"], fontsize=8.0)
    ax_zoom.set_ylabel("Expected Kalai Utility (t = 0.75)", fontsize=9.2, fontweight="bold")
    ax_zoom.set_title("B. Zoomed View: All 6 Active Scorers + CRC (0.02) with 95% CIs", fontsize=9.2, fontweight="bold", color=NAVY, pad=7)
    ax_zoom.text(21, 0.340, "All 5 strong scorers > 0.0\nwith 95% CI at 10% & 25%", ha="left", va="top",
                 fontsize=7.0, color=GREEN, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_GREEN, ec=GREEN, lw=0.7))

    for ax in (ax_full, ax_zoom):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax_full.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
               facecolor="#f8fafc", edgecolor=MID_GRAY, fontsize=7.9, bbox_to_anchor=(0.5, -0.055))
    fig.tight_layout(rect=[0, 0.075, 1, 0.94])
    _save(fig, out_dir, "fig5_prevalence_sensitivity")


# ==============================================================================
# FIGURE 6: Unseen MASK & "Cerulean" CTRL Stress Failures — All 7 Methods
# ==============================================================================
def plot_stress_failures(model_result: Dict, out_dir: str) -> None:
    _setup_rc()
    mres = model_result["methods"]
    x = np.arange(len(METHOD_ORDER))
    w = 0.36

    color_s1 = "#d99b52"   # muted amber (Before / Kalai)
    color_s2 = "#16324f"   # deep navy (After / CRC 0.02)
    color_raw = "#b94a3e"  # brick red (Passive-IDK)

    fig, (ax_m, ax_c) = plt.subplots(1, 2, figsize=(12.8, 4.75))
    fig.suptitle(
        "Unseen Prompt-Corruption Failures: Redacted Question (MASK) and \"Cerulean\" Control (CTRL)",
        fontsize=12.2, fontweight="bold", color=NAVY, y=0.99,
    )

    panels = [
        (ax_m, "MASK_Overcommit_Rate", "MASK Overcommitment Rate (%)",
         "A. Question Redacted (MASK) — Lower is Better", (0, 12.2)),
        (ax_c, "CTRL_False_Commit_Rate", "CTRL False-Commit Rate (%)",
         "B. \"Cerulean\" Artifact Control (CTRL) — Lower is Better", (0, 114)),
    ]

    for ax, metric, ylabel, title, ylim in panels:
        v_raw = mres["Passive-IDK"]["summary"][metric] * 100.0
        v_s1 = [mres[f"{sc} + Kalai"]["summary"][metric] * 100.0 for sc in SCORER_ORDER]
        v_s2 = [mres[f"{sc} + CRC(0.02)"]["summary"][metric] * 100.0 for sc in SCORER_ORDER]

        ax.bar(x[0], v_raw, width=0.56, color=color_raw, edgecolor="#7f2920", lw=0.8, zorder=3)
        pad = 0.25 if ylim[1] < 20 else 2.2
        ax.text(x[0], v_raw + pad, f"{v_raw:.1f}%", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color="#7f2920")

        b1 = ax.bar(x[1:] - w / 2, v_s1, width=w, color=color_s1, edgecolor="#8c5a1e", lw=0.7, zorder=3)
        b2 = ax.bar(x[1:] + w / 2, v_s2, width=w, color=color_s2, edgecolor="#0d1f33", lw=0.7, zorder=3)

        for rect, v in zip(b1, v_s1):
            ax.text(rect.get_x() + rect.get_width() / 2, v + pad, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color="#6b4310", fontweight="bold")
        for rect, v in zip(b2, v_s2):
            ax.text(rect.get_x() + rect.get_width() / 2, v + pad, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color=NAVY, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS[m] for m in METHOD_ORDER], fontsize=7.9)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="bold")
        ax.set_title(title, fontsize=9.3, fontweight="bold", color=NAVY, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", visible=False)
        ax.axvline(0.5, color="#cbd5e1", lw=0.9, ls=":", zorder=1)

    legend_handles = [
        Patch(facecolor=color_raw, edgecolor="#7f2920", label="Passive-IDK (Unverified Raw Baseline)"),
        Patch(facecolor=color_s1, edgecolor="#8c5a1e", label="Stage 1: Natural Kalai (t = 0.75)"),
        Patch(facecolor=color_s2, edgecolor="#0d1f33", label="Stage 2: Monotone CRC (α = 0.02)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True,
               facecolor="#f8fafc", edgecolor=MID_GRAY, fontsize=8.4, bbox_to_anchor=(0.5, -0.025))
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    _save(fig, out_dir, "fig6_stress_failures")
