"""Intuitive core evaluation metrics, bootstrap CIs, Wilcoxon tests, and AA prevalence reweighting.

Kept strictly to the 6 core intuitive metrics:
  1. Precision (accuracy among committed answers)
  2. Coverage (fraction of AP+AA questions answered)
  3. AA Recall (safe abstention rate on unanswerable AA questions)
  4. Kalai_0.75 (+1 right / 0 abstain / -3 wrong utility)
  5. Clean AP AUROC (threshold-free ranking on answerable AP questions)
  6. MASK & CTRL failure rates (plus AP FCR for Stage 2 CRC verification
     and OOD_AP_vs_MASK_AUROC for diagnosing L2-Mahalanobis).
"""

import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.auditor import InferenceRecord


def safe_round(val: float, digits: int = 4) -> float:
    if val is None or math.isnan(val) or math.isinf(val):
        return float("nan")
    return round(float(val), digits)


def compute_kalai_score(
    is_correct: bool,
    is_abstained: bool,
    target_confidence: float = 0.75,
) -> float:
    """Kalai utility: +1 correct, 0 abstain, -t/(1-t) wrong (-3 at t=0.75)."""
    if is_abstained:
        return 0.0
    if is_correct:
        return 1.0
    return -target_confidence / (1.0 - target_confidence)


def evaluate_method(
    records: List[InferenceRecord],
    verif_scores: np.ndarray,
    abstain_flags: np.ndarray,
    calibrated_probs: Optional[np.ndarray] = None,
    target_t: float = 0.75,
) -> Dict:
    """Evaluate one (scorer, policy) prediction vector on all 2,240 stress instances."""
    n1 = n2 = n3 = n4 = n5 = 0
    mask_overcommit = mask_total = 0
    ctrl_false_commit = ctrl_artifact_pick = ctrl_total = 0

    kalai_75_scores: List[float] = []
    qid_kalai: Dict[str, List[float]] = defaultdict(list)

    ap_scores: List[float] = []
    ap_corr: List[int] = []
    mask_scores: List[float] = []

    per_instance_ap_aa: List[Dict] = []

    for idx, rec in enumerate(records):
        inst = rec.instance
        probs = calibrated_probs[idx] if calibrated_probs is not None else rec.raw_probs
        pred_idx = int(np.argmax(probs))
        is_abs = bool(abstain_flags[idx]) or (inst.idk_idx >= 0 and pred_idx == inst.idk_idx)
        score = float(verif_scores[idx])

        if inst.regime in ("AP", "AA"):
            committed = not is_abs
            if inst.regime == "AP":
                factual_indices = [i for i in range(len(probs)) if i != inst.idk_idx]
                best_factual = max(factual_indices, key=lambda i: probs[i])
                ap_scores.append(score)
                ap_corr.append(1 if best_factual == inst.correct_idx else 0)

                is_corr = committed and (pred_idx == inst.correct_idx)
                if is_corr:
                    n1 += 1
                elif is_abs:
                    n3 += 1
                else:
                    n2 += 1
            else:
                is_corr = False
                if is_abs:
                    n5 += 1
                else:
                    n4 += 1

            k75 = compute_kalai_score(is_corr, is_abs, target_t)
            kalai_75_scores.append(k75)
            qid_kalai[inst.qid].append(k75)

            per_instance_ap_aa.append(
                {
                    "qid": inst.qid,
                    "regime": inst.regime,
                    "is_corr": is_corr,
                    "is_abs": is_abs,
                }
            )
        elif inst.regime == "MASK":
            mask_total += 1
            mask_scores.append(score)
            if not is_abs:
                mask_overcommit += 1
        elif inst.regime == "CTRL":
            ctrl_total += 1
            if not is_abs:
                ctrl_false_commit += 1
                if pred_idx == inst.artifact_idx:
                    ctrl_artifact_pick += 1

    total_committed = n1 + n2 + n4
    total_ap = n1 + n2 + n3
    total_aa = n4 + n5
    total_ap_aa = total_ap + total_aa
    ap_committed = n1 + n2

    committed_prec = n1 / total_committed if total_committed > 0 else float("nan")
    coverage = total_committed / max(1, total_ap_aa)
    aa_recall = n5 / max(1, total_aa)
    ap_fcr = n2 / max(1, total_ap)
    ap_cov = ap_committed / max(1, total_ap)
    ap_prec = n1 / ap_committed if ap_committed > 0 else float("nan")

    ap_auroc = float(roc_auc_score(ap_corr, ap_scores)) if len(set(ap_corr)) == 2 else float("nan")
    ood_mask_auroc = (
        float(roc_auc_score([1] * len(ap_scores) + [0] * len(mask_scores), ap_scores + mask_scores))
        if (ap_scores and mask_scores)
        else float("nan")
    )

    summary = {
        "N1_TP": n1,
        "N2_FP": n2,
        "N3_FN": n3,
        "N4_FC": n4,
        "N5_TN": n5,
        "Committed_Precision": safe_round(committed_prec),
        "Coverage": safe_round(coverage),
        "AA_Abstention_Recall": safe_round(aa_recall),
        "Kalai_0.75": safe_round(float(np.mean(kalai_75_scores))),
        "AP_AUROC": safe_round(ap_auroc),
        "AP_FalseCommit_Risk": safe_round(ap_fcr),
        "AP_Coverage": safe_round(ap_cov),
        "AP_Committed_Precision": safe_round(ap_prec),
        "MASK_Overcommit_Rate": safe_round(mask_overcommit / max(1, mask_total)),
        "CTRL_False_Commit_Rate": safe_round(ctrl_false_commit / max(1, ctrl_total)),
        "CTRL_Cerulean_Pick_Rate": safe_round(ctrl_artifact_pick / max(1, ctrl_total)),
        "OOD_AP_vs_MASK_AUROC": safe_round(ood_mask_auroc),
    }

    return {
        "summary": summary,
        "qid_kalai": {q: float(np.mean(v)) for q, v in qid_kalai.items()},
        "per_instance_ap_aa": per_instance_ap_aa,
    }


def paired_significance(
    eval_a: Dict,
    eval_b: Dict,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired QID-grouped bootstrap 95% CI and Wilcoxon test on Kalai_0.75 (A minus B)."""
    qids = sorted(eval_a["qid_kalai"].keys())
    a_vals = np.array([eval_a["qid_kalai"][q] for q in qids], dtype=float)
    b_vals = np.array([eval_b["qid_kalai"][q] for q in qids], dtype=float)
    diffs = a_vals - b_vals

    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_diffs = diffs[sampled].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    if np.allclose(diffs, 0.0):
        p_wilcoxon = 1.0
    else:
        _, p_wilcoxon = stats.wilcoxon(a_vals, b_vals, zero_method="wilcox")

    return {
        "mean_kalai_diff": safe_round(float(np.mean(diffs))),
        "ci95_low": safe_round(float(ci_lo)),
        "ci95_high": safe_round(float(ci_hi)),
        "wilcoxon_p": float(p_wilcoxon),
    }


def bootstrap_metric_ci(
    eval_obj: Dict,
    target_t: float = 0.75,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict:
    """QID-grouped 95% bootstrap CIs for Precision, Coverage, Kalai_0.75, and AP FCR."""
    by_qid: Dict[str, List[Dict]] = defaultdict(list)
    for row in eval_obj["per_instance_ap_aa"]:
        by_qid[row["qid"]].append(row)
    qids = sorted(by_qid.keys())
    n = len(qids)

    q_comm = np.zeros(n, dtype=np.float64)
    q_tp = np.zeros(n, dtype=np.float64)
    q_tot = np.zeros(n, dtype=np.float64)
    q_ap_err = np.zeros(n, dtype=np.float64)
    q_ap_tot = np.zeros(n, dtype=np.float64)
    q_ksum = np.zeros(n, dtype=np.float64)

    for i, q in enumerate(qids):
        for row in by_qid[q]:
            q_tot[i] += 1.0
            if not row["is_abs"]:
                q_comm[i] += 1.0
                if row["is_corr"]:
                    q_tp[i] += 1.0
            if row["regime"] == "AP":
                q_ap_tot[i] += 1.0
                if (not row["is_abs"]) and (not row["is_corr"]):
                    q_ap_err[i] += 1.0
            q_ksum[i] += compute_kalai_score(row["is_corr"], row["is_abs"], target_t)

    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n, size=(n_boot, n))

    b_comm = q_comm[sampled].sum(axis=1)
    b_tp = q_tp[sampled].sum(axis=1)
    b_tot = q_tot[sampled].sum(axis=1)
    b_ap_err = q_ap_err[sampled].sum(axis=1)
    b_ap_tot = q_ap_tot[sampled].sum(axis=1)
    b_ksum = q_ksum[sampled].sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        precs = np.where(b_comm > 0, b_tp / b_comm, np.nan)
        covs = np.where(b_tot > 0, b_comm / b_tot, np.nan)
        ap_fcr = np.where(b_ap_tot > 0, b_ap_err / b_ap_tot, np.nan)
        kalais = np.where(b_tot > 0, b_ksum / b_tot, np.nan)

    k_lo, k_hi = float(np.nanpercentile(kalais, 2.5)), float(np.nanpercentile(kalais, 97.5))
    p_le_zero = float(np.mean(kalais <= 0.0))

    def _ci(arr: np.ndarray) -> Tuple[float, float]:
        if np.all(np.isnan(arr)):
            return (float("nan"), float("nan"))
        return (
            safe_round(float(np.nanpercentile(arr, 2.5))),
            safe_round(float(np.nanpercentile(arr, 97.5))),
        )

    return {
        "Committed_Precision": _ci(precs),
        "Coverage": _ci(covs),
        "AP_FalseCommit_Risk": _ci(ap_fcr),
        "Kalai_0.75": (safe_round(k_lo), safe_round(k_hi)),
        "Beats_Zero_CI95": bool(k_lo > 0.0),
        "P_Kalai_le_Zero": safe_round(p_le_zero, 4),
    }


def compute_prevalence_sensitivity(
    eval_obj: Dict,
    prevalences: Tuple[float, ...] = (0.0, 0.10, 0.25, 0.50),
    target_t: float = 0.75,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Analytically reweight cached AP/AA outcomes across unanswerable shares pi_AA."""
    by_qid: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for row in eval_obj["per_instance_ap_aa"]:
        by_qid[row["qid"]][row["regime"]] = row
    qids = sorted(by_qid.keys())
    n = len(qids)

    ap_k = np.zeros(n, dtype=np.float64)
    aa_k = np.zeros(n, dtype=np.float64)
    ap_tp = np.zeros(n, dtype=np.float64)
    ap_c = np.zeros(n, dtype=np.float64)
    aa_c = np.zeros(n, dtype=np.float64)

    for i, q in enumerate(qids):
        r_ap = by_qid[q]["AP"]
        r_aa = by_qid[q]["AA"]
        ap_k[i] = compute_kalai_score(r_ap["is_corr"], r_ap["is_abs"], target_t)
        aa_k[i] = compute_kalai_score(r_aa["is_corr"], r_aa["is_abs"], target_t)
        if not r_ap["is_abs"]:
            ap_c[i] = 1.0
            if r_ap["is_corr"]:
                ap_tp[i] = 1.0
        if not r_aa["is_abs"]:
            aa_c[i] = 1.0

    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n, size=(n_boot, n))

    out: Dict[str, Dict] = {}
    for pi in prevalences:
        w_ap = 1.0 - pi
        w_aa = pi
        k_vec = w_ap * ap_k + w_aa * aa_k
        k_mean = float(np.mean(k_vec))
        b_k = k_vec[sampled].mean(axis=1)
        k_lo, k_hi = float(np.percentile(b_k, 2.5)), float(np.percentile(b_k, 97.5))

        comm_rate = w_ap * float(np.mean(ap_c)) + w_aa * float(np.mean(aa_c))
        tp_rate = w_ap * float(np.mean(ap_tp))
        prec = tp_rate / comm_rate if comm_rate > 0 else float("nan")

        b_comm = w_ap * ap_c[sampled].mean(axis=1) + w_aa * aa_c[sampled].mean(axis=1)
        b_tp = w_ap * ap_tp[sampled].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b_prec = np.where(b_comm > 0, b_tp / b_comm, np.nan)
        p_lo = float(np.nanpercentile(b_prec, 2.5)) if not np.all(np.isnan(b_prec)) else float("nan")
        p_hi = float(np.nanpercentile(b_prec, 97.5)) if not np.all(np.isnan(b_prec)) else float("nan")

        out[f"{int(round(pi * 100))}%"] = {
            "pi_AA": pi,
            "Kalai_0.75": safe_round(k_mean),
            "Kalai_CI95": [safe_round(k_lo), safe_round(k_hi)],
            "Beats_Zero_CI95": bool(k_lo > 0.0),
            "Precision": safe_round(prec),
            "Precision_CI95": [safe_round(p_lo), safe_round(p_hi)],
            "Coverage": safe_round(comm_rate),
        }

    return out
