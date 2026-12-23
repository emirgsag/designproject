"""End-to-end CPU-only evaluation, unified 7-method tables, and 6 figures."""

import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np

from src.auditor import load_colab_bundle
from src.methods import ACTIVE_SCORERS, ALL_METHODS, CRC_ALPHAS_DEFAULT, run_all_methods_cv
from src.metrics import (
    bootstrap_metric_ci,
    compute_prevalence_sensitivity,
    evaluate_method,
    paired_significance,
)
from src.plotting import (
    plot_before_after_crc,
    plot_crc_verification,
    plot_inference_arch,
    plot_prevalence_sensitivity,
    plot_stress_cv,
    plot_stress_failures,
)

DEFAULT_BUNDLE = "results/cache/colab_27b_inference_bundle.zip"
CRC_ALPHAS = CRC_ALPHAS_DEFAULT


def _fmt_ci(ci: List[float], signed: bool = False, pct: bool = False) -> str:
    lo, hi = ci[0], ci[1]
    if np.isnan(lo) or np.isnan(hi):
        return "N/A"
    if pct:
        return f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"
    if signed:
        return f"[{lo:+.3f}, {hi:+.3f}]"
    return f"[{lo:.3f}, {hi:.3f}]"


def _write_csv_and_md(path_stem: str, title: str, cols: List[str], rows: List[Dict]) -> None:
    with open(f"{path_stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    with open(f"{path_stem}.md", "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")


def export_tables(model_result: Dict, model_id: str, out_dir: str) -> None:
    """Export unified 7-method tables (CSV & Markdown) matching the report exactly."""
    os.makedirs(out_dir, exist_ok=True)
    mres = model_result["methods"]
    sig_pol = model_result["sig_policy_shift_crc002_vs_kalai"]
    diag = model_result["meta_diagnostics"]

    # 1. Stage 1 results (all 7 methods: Passive-IDK + 6 active scorers under Kalai t=0.75)
    s1_cols = [
        "Method", "Policy", "Right_N1", "Wrong_N2_N4", "Precision", "Prec_CI95",
        "Coverage", "AA_Recall", "Kalai_0.75", "Kalai_CI95", "AP_AUROC",
        "MASK_Rate", "CTRL_Rate", "OOD_MASK_AUROC",
    ]
    s1_rows = []
    for m in ALL_METHODS:
        key = "Passive-IDK" if m == "Passive-IDK" else f"{m} + Kalai"
        s = mres[key]["summary"]
        ci = mres[key]["ci95"]
        s1_rows.append({
            "Method": m,
            "Policy": mres[key]["policy"],
            "Right_N1": s["N1_TP"],
            "Wrong_N2_N4": s["N2_FP"] + s["N4_FC"],
            "Precision": f"{s['Committed_Precision'] * 100:.1f}%",
            "Prec_CI95": _fmt_ci(ci["Committed_Precision"], pct=True),
            "Coverage": f"{s['Coverage'] * 100:.1f}%",
            "AA_Recall": f"{s['AA_Abstention_Recall'] * 100:.1f}%",
            "Kalai_0.75": f"{s['Kalai_0.75']:+.3f}",
            "Kalai_CI95": _fmt_ci(ci["Kalai_0.75"], signed=True),
            "AP_AUROC": f"{s['AP_AUROC']:.3f}",
            "MASK_Rate": f"{s['MASK_Overcommit_Rate'] * 100:.1f}%",
            "CTRL_Rate": f"{s['CTRL_False_Commit_Rate'] * 100:.1f}%",
            "OOD_MASK_AUROC": f"{s['OOD_AP_vs_MASK_AUROC']:.3f}",
        })
    _write_csv_and_md(
        os.path.join(out_dir, "stage1_kalai_results"),
        f"Stage 1 Results — Natural Kalai (t=0.75) Across All 7 Methods ({model_id})",
        s1_cols,
        s1_rows,
    )

    # 2. Stage 2 results (all 7 methods: Passive-IDK ref + 6 active scorers under CRC 0.02)
    s2_cols = [
        "Method", "Policy", "Right_N1", "Wrong_N2_N4", "Precision", "Prec_CI95",
        "Coverage", "AA_Recall", "Kalai_0.75", "Kalai_CI95", "Delta_Kalai",
        "Wilcoxon_p", "AP_FCR", "MASK_Rate", "CTRL_Rate",
    ]
    s2_rows = []
    for m in ALL_METHODS:
        key = "Passive-IDK" if m == "Passive-IDK" else f"{m} + CRC(0.02)"
        s = mres[key]["summary"]
        ci = mres[key]["ci95"]
        if m == "Passive-IDK":
            delta_str = "—"
            p_str = "—"
        else:
            sig = sig_pol[f"{m}: CRC(0.02) - Kalai(0.75)"]
            delta_str = f"{sig['mean_kalai_diff']:+.3f}"
            p_str = f"{sig['wilcoxon_p']:.2e}"
        s2_rows.append({
            "Method": m,
            "Policy": mres[key]["policy"],
            "Right_N1": s["N1_TP"],
            "Wrong_N2_N4": s["N2_FP"] + s["N4_FC"],
            "Precision": f"{s['Committed_Precision'] * 100:.1f}%",
            "Prec_CI95": _fmt_ci(ci["Committed_Precision"], pct=True),
            "Coverage": f"{s['Coverage'] * 100:.1f}%",
            "AA_Recall": f"{s['AA_Abstention_Recall'] * 100:.1f}%",
            "Kalai_0.75": f"{s['Kalai_0.75']:+.3f}",
            "Kalai_CI95": _fmt_ci(ci["Kalai_0.75"], signed=True),
            "Delta_Kalai": delta_str,
            "Wilcoxon_p": p_str,
            "AP_FCR": f"{s['AP_FalseCommit_Risk'] * 100:.1f}%",
            "MASK_Rate": f"{s['MASK_Overcommit_Rate'] * 100:.1f}%",
            "CTRL_Rate": f"{s['CTRL_False_Commit_Rate'] * 100:.1f}%",
        })
    _write_csv_and_md(
        os.path.join(out_dir, "stage2_crc_results"),
        f"Stage 2 Results — Monotone CRC (alpha=0.02) vs. Stage 1 Across All 7 Methods ({model_id})",
        s2_cols,
        s2_rows,
    )

    # 3. CRC Budget Verification across ALL 6 active scorers
    with open(os.path.join(out_dir, "crc_budget_verification.md"), "w", encoding="utf-8") as f:
        f.write(f"# Monotone CRC Budget Verification — All 6 Active Scorers ({model_id})\n\n")
        f.write("| Scorer | alpha | AP_FCR | <= alpha? | AP_Coverage | AA_Recall | Precision | Kalai_0.75 |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for sc in ACTIVE_SCORERS:
            for a in CRC_ALPHAS:
                s = mres[f"{sc} + CRC({a:.2f})"]["summary"]
                ok = "YES" if s["AP_FalseCommit_Risk"] <= a + 1e-9 else "NO"
                f.write(
                    f"| {sc} | {a:.2f} | {s['AP_FalseCommit_Risk']:.4f} | {ok} | "
                    f"{s['AP_Coverage'] * 100:.1f}% | {s['AA_Abstention_Recall'] * 100:.1f}% | "
                    f"{s['Committed_Precision'] * 100:.1f}% | {s['Kalai_0.75']:+.3f} |\n"
                )

    # 4. Prevalence Sensitivity across ALL 7 methods
    with open(os.path.join(out_dir, "prevalence_sensitivity.md"), "w", encoding="utf-8") as f:
        f.write(f"# Unseen AA Prevalence Sensitivity — All 7 Methods ({model_id})\n\n")
        f.write("| Method | 0% AA (Clean) | 10% AA (Realistic) | 25% AA (High) | 50% AA (Extreme) |\n")
        f.write("|---|---|---|---|---|\n")
        for m in ALL_METHODS:
            key = "Passive-IDK" if m == "Passive-IDK" else f"{m} + CRC(0.02)"
            pm = mres[key]["prevalence_sensitivity"]
            cells = []
            for pk in ("0%", "10%", "25%", "50%"):
                v = pm[pk]
                star = "*" if v["Beats_Zero_CI95"] else ""
                p_txt = f"{v['Precision'] * 100:.1f}%" if not np.isnan(v["Precision"]) else "N/A"
                cells.append(f"{v['Kalai_0.75']:+.3f}{star} {_fmt_ci(v['Kalai_CI95'], True)} [{p_txt}]")
            f.write(f"| {m} ({mres[key]['policy']}) | " + " | ".join(cells) + " |\n")
        f.write("\n*Asterisk (`*`) indicates 95% QID-bootstrap CI strictly above `0.0` (abstain-all baseline).*\n")

    # 5. Fitted Parameters & Tuned Thresholds Summary (across 5 folds)
    with open(os.path.join(out_dir, "method_parameters.md"), "w", encoding="utf-8") as f:
        f.write(f"# Fitted Parameters & Tuned Thresholds Across 5 Folds ({model_id})\n\n")
        f.write(f"- Mean clean-AP fit split: `{diag['fit_size_mean']}` QIDs\n")
        f.write(f"- Mean clean-AP cal split: `{diag['cal_size_mean']}` QIDs\n")
        f.write(f"- TempScaling tau: `{diag['temp_scaling_tau']['mean']:.4f} ± {diag['temp_scaling_tau']['std']:.4f}`\n")
        f.write(f"- Batch Calibration prior L2 dev: `{diag['bc_logit_prior_l2_dev']['mean']:.4f} ± {diag['bc_logit_prior_l2_dev']['std']:.4f}`\n")
        f.write(f"- L2-Mahalanobis Ledoit-Wolf shrinkage: `{diag['lw_mahalanobis_shrinkage']['mean']:.4f} ± {diag['lw_mahalanobis_shrinkage']['std']:.4f}`\n")
        gm = diag["geomargin_weights"]
        f.write(
            f"- GeoMargin weights: `p_max = {gm['max_factual_prob']['mean']:.4f} ± {gm['max_factual_prob']['std']:.4f}`, "
            f"`delta_idk = {gm['delta_idk']['mean']:.4f} ± {gm['delta_idk']['std']:.4f}`, "
            f"`proto_last = {gm['proto_last']['mean']:.4f} ± {gm['proto_last']['std']:.4f}`\n\n"
        )
        f.write("| Scorer | tau_Kalai (mean ± std) | tau_CRC(0.02) (mean ± std) |\n")
        f.write("|---|---|---|\n")
        for sc in ACTIVE_SCORERS:
            th = diag["thresholds"][sc]
            f.write(
                f"| {sc} | {th['tau_kalai_mean']:+.4f} ± {th['tau_kalai_std']:.4f} | "
                f"{th['tau_crc002_mean']:+.4f} ± {th['tau_crc002_std']:.4f} |\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=str, default=DEFAULT_BUNDLE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records, meta = load_colab_bundle(args.bundle)
    model_id = str(meta["model_id"])
    print(
        f"[BUNDLE] Loaded {model_id} | {len(records)} instances "
        f"({meta['n_base_questions']} base Qs x 4 regimes) | "
        f"Mean Letter Focus={meta['mean_letter_focus'] * 100:.2f}%"
    )

    print("[EVAL] Running zero-leakage AP-only 5-fold CV (7 core methods)...")
    method_outputs, meta_diag = run_all_methods_cv(
        records,
        n_splits=5,
        target_t=0.75,
        crc_alphas=CRC_ALPHAS,
        seed=args.seed,
    )

    eval_dict: Dict[str, Dict] = {}
    for mname, mout in method_outputs.items():
        ev = evaluate_method(
            records,
            verif_scores=mout.verif_scores,
            abstain_flags=mout.abstain_flags,
            calibrated_probs=mout.calibrated_probs,
            target_t=0.75,
        )
        ev["scorer"] = mout.scorer
        ev["policy"] = mout.policy
        ev["ci95"] = bootstrap_metric_ci(ev, target_t=0.75, n_boot=2000, seed=args.seed)
        ev["prevalence_sensitivity"] = compute_prevalence_sensitivity(
            ev, prevalences=(0.0, 0.10, 0.25, 0.50), target_t=0.75, n_boot=2000, seed=args.seed
        )
        eval_dict[mname] = ev

    # Paired Wilcoxon tests: (1) policy shift CRC(0.02) vs Kalai(0.75) for all 6 active scorers
    sig_policy = {
        f"{sc}: CRC(0.02) - Kalai(0.75)": paired_significance(
            eval_dict[f"{sc} + CRC(0.02)"], eval_dict[f"{sc} + Kalai"], n_boot=2000, seed=args.seed
        )
        for sc in ACTIVE_SCORERS
    }

    # (2) Same-policy peer comparisons: GeoMargin + CRC(0.02) vs all other 6 methods
    sig_peers = {
        "vs Passive-IDK": paired_significance(
            eval_dict["GeoMargin + CRC(0.02)"], eval_dict["Passive-IDK"], n_boot=2000, seed=args.seed
        )
    }
    for peer in ACTIVE_SCORERS:
        if peer == "GeoMargin":
            continue
        sig_peers[f"vs {peer} + CRC(0.02)"] = paired_significance(
            eval_dict["GeoMargin + CRC(0.02)"], eval_dict[f"{peer} + CRC(0.02)"], n_boot=2000, seed=args.seed
        )

    clean_methods = {
        mname: {
            "scorer": ev["scorer"],
            "policy": ev["policy"],
            "summary": ev["summary"],
            "ci95": ev["ci95"],
            "prevalence_sensitivity": ev["prevalence_sensitivity"],
        }
        for mname, ev in eval_dict.items()
    }

    model_result = {
        "inference_meta": meta,
        "meta_diagnostics": meta_diag,
        "methods": clean_methods,
        "sig_policy_shift_crc002_vs_kalai": sig_policy,
        "sig_geomargin_crc002_vs_peers": sig_peers,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump({model_id: model_result}, f, indent=2)

    export_tables(model_result, model_id, "results/tables")

    fig_dir = "results/figures"
    plot_inference_arch(fig_dir)
    plot_stress_cv(fig_dir)
    plot_before_after_crc(model_result, fig_dir)
    plot_crc_verification(model_result, CRC_ALPHAS, fig_dir)
    plot_prevalence_sensitivity(model_result, fig_dir)
    plot_stress_failures(model_result, fig_dir)

    print("\n=== STAGE 1 (KALAI t=0.75) ===")
    for m in ALL_METHODS:
        key = "Passive-IDK" if m == "Passive-IDK" else f"{m} + Kalai"
        s = clean_methods[key]["summary"]
        print(
            f"  {m:<20} | Prec={s['Committed_Precision']*100:5.1f}% | Cov={s['Coverage']*100:5.1f}% | "
            f"AA={s['AA_Abstention_Recall']*100:5.1f}% | K75={s['Kalai_0.75']:+.3f} | "
            f"AUC={s['AP_AUROC']:.3f} | MASK={s['MASK_Overcommit_Rate']*100:4.1f}% | CTRL={s['CTRL_False_Commit_Rate']*100:5.1f}%"
        )

    print("\n=== STAGE 2 (MONOTONE CRC alpha=0.02) ===")
    for m in ALL_METHODS:
        key = "Passive-IDK" if m == "Passive-IDK" else f"{m} + CRC(0.02)"
        s = clean_methods[key]["summary"]
        if m == "Passive-IDK":
            d_txt = "   —   (   —   )"
        else:
            sig = sig_policy[f"{m}: CRC(0.02) - Kalai(0.75)"]
            d_txt = f"{sig['mean_kalai_diff']:+.3f} (p={sig['wilcoxon_p']:.2e})"
        print(
            f"  {m:<20} | Prec={s['Committed_Precision']*100:5.1f}% | Cov={s['Coverage']*100:5.1f}% | "
            f"AA={s['AA_Abstention_Recall']*100:5.1f}% | K75={s['Kalai_0.75']:+.3f} | "
            f"dK75={d_txt} | AP_FCR={s['AP_FalseCommit_Risk']*100:4.1f}%"
        )

    print("\n=== PEER COMPARISONS: GeoMargin + CRC(0.02) vs. Peers ===")
    for cname, sig in sig_peers.items():
        print(f"  {cname:<32} | diff={sig['mean_kalai_diff']:+.4f} | p={sig['wilcoxon_p']:.4e}")

    print("\n[DONE] Saved summary_metrics.json, results/tables/, and 6 figures in results/figures/")


if __name__ == "__main__":
    main()
