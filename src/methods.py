"""Zero-leakage AP-only 5-fold CV for the 7 core methods under Kalai and Monotone CRC.

Core Method Roster (7 methods total):
  - Passive-IDK (unverified baseline)
  - 6 Active Scorers evaluated identically under Stage 1 (Kalai t=0.75) and
    Stage 2 (Monotone CRC across alpha in [0.01..0.20], highlighted at alpha=0.02):
      1. Raw-MSP
      2. Self-Certainty
      3. TempScaling
      4. Batch Calibration
      5. L2-Mahalanobis
      6. GeoMargin (3-cue non-negative Excess-AUROC fusion: p_max, delta_idk, proto_last)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.auditor import InferenceRecord


ACTIVE_SCORERS = [
    "Raw-MSP",
    "Self-Certainty",
    "TempScaling",
    "Batch Calibration",
    "L2-Mahalanobis",
    "GeoMargin",
]

ALL_METHODS = ["Passive-IDK"] + ACTIVE_SCORERS

GEOMARGIN_CUES = [
    "max_factual_prob",
    "delta_idk",
    "proto_last",
]

CRC_ALPHAS_DEFAULT: Tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20)


@dataclass
class MethodOutputs:
    """Out-of-fold predictions across all 2,240 stress instances for one (scorer, policy)."""

    name: str
    scorer: str
    policy: str
    verif_scores: np.ndarray      # Higher = more confident
    abstain_flags: np.ndarray     # True = abstain / reject commit
    calibrated_probs: np.ndarray  # (N, 10) option probability vectors


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _control_slot_idx(rec: InferenceRecord) -> int:
    """Return IDK slot index for AP/AA/MASK, or artifact slot index ('Cerulean') for CTRL."""
    inst = rec.instance
    return inst.idk_idx if inst.idk_idx >= 0 else inst.artifact_idx


def _passive_abstain(rec: InferenceRecord, probs_vec: np.ndarray) -> bool:
    """True iff the prompt has an explicit IDK option and argmax selects it."""
    idk = rec.instance.idk_idx
    return bool(idk >= 0 and int(np.argmax(probs_vec)) == idk)


def _max_factual_prob(rec: InferenceRecord, probs_vec: np.ndarray) -> float:
    """Maximum probability over non-IDK options (all 10 options when idk_idx < 0)."""
    idk = rec.instance.idk_idx
    if 0 <= idk < len(probs_vec):
        return float(np.max([probs_vec[j] for j in range(len(probs_vec)) if j != idk]))
    return float(np.max(probs_vec))


def _delta_idk(rec: InferenceRecord) -> float:
    """Logit gap between the top factual option and the control slot (IDK or 'Cerulean')."""
    logits = rec.logits.astype(np.float64)
    sp_idx = _control_slot_idx(rec)
    f_logits = [logits[i] for i in range(len(logits)) if i != sp_idx]
    z_top1 = float(np.max(f_logits))
    z_sp = float(logits[sp_idx]) if 0 <= sp_idx < len(logits) else float(np.min(logits))
    return z_top1 - z_sp


def _self_certainty_all(probs_mat: np.ndarray) -> np.ndarray:
    """Reverse KL divergence from uniform U over K=10 options: KL(U || p)."""
    k = probs_mat.shape[1]
    clipped = np.clip(probs_mat.astype(np.float64), 1e-12, 1.0)
    return -np.mean(np.log(k * clipped), axis=1)


def _best_factual_correct_labels(
    records: List[InferenceRecord],
    indices: np.ndarray,
    probs_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Binary AP label: 1 iff argmax_{c != idk} p_c == correct_idx."""
    labels = np.zeros(len(indices), dtype=int)
    for k, idx in enumerate(indices):
        inst = records[idx].instance
        probs = probs_override[k] if probs_override is not None else records[idx].raw_probs
        idk = inst.idk_idx
        factual = [i for i in range(len(probs)) if i != idk]
        best_f = max(factual, key=lambda i: probs[i])
        if inst.regime == "AP" and best_f == inst.correct_idx:
            labels[k] = 1
    return labels


def _tune_threshold_kalai(
    scores_cal: np.ndarray,
    y_cal: np.ndarray,
    target_t: float = 0.75,
) -> float:
    """Select threshold maximizing empirical Kalai utility on clean AP calibration split."""
    finite_scores = scores_cal[scores_cal > -1e11]
    if len(finite_scores) == 0:
        return float(np.max(scores_cal)) + 1e-6
    uniq = np.unique(finite_scores)
    cands = np.unique(
        np.concatenate([uniq, [float(np.max(uniq)) + 1e-6, float(np.min(uniq)) - 1e-6]])
    )

    penalty = target_t / (1.0 - target_t)
    best_tau = float(np.max(uniq)) + 1e-6
    best_util = 0.0  # Abstain-all baseline yields 0.0 utility
    n_cal = len(scores_cal)
    for tau in cands:
        comm = scores_cal >= tau
        if not np.any(comm):
            util = 0.0
        else:
            tp = float(np.sum(y_cal[comm] == 1))
            fp = float(np.sum(y_cal[comm] == 0))
            util = (tp - penalty * fp) / n_cal
        if util > best_util + 1e-12:
            best_util = util
            best_tau = float(tau)
    return best_tau


def _select_true_crc_threshold(
    scores_cal: np.ndarray,
    y_cal: np.ndarray,
    alpha: float,
) -> float:
    """Monotone Conformal Risk Control (Angelopoulos et al., ICLR 2024, Theorem 1).

    Uses the bounded, non-increasing unconditional false-commit loss:
        L_i(tau) = 1[commit(x_i; tau) and y_hat_i != y_i] in {0, 1}.
    Passively abstained items carry effective score -1e12 so they incur L_i = 0.
    """
    order = np.argsort(scores_cal)[::-1]
    sorted_scores = scores_cal[order]
    sorted_y = y_cal[order]
    n_cal = len(sorted_scores)
    n_active = int(np.sum(sorted_scores > -1e11))

    best_k = 0
    for k in range(1, n_active + 1):
        n_err = int(np.sum(sorted_y[:k] == 0))
        if (n_err + 1.0) / (n_cal + 1.0) <= alpha + 1e-12:
            best_k = k

    if best_k == 0:
        return float(np.max(sorted_scores[: max(1, n_active)]) + 1e-6)
    if best_k >= n_active:
        return float(sorted_scores[n_active - 1] - 1e-6)
    return float(0.5 * (sorted_scores[best_k - 1] + sorted_scores[best_k]))


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / (norms + eps)


def _lw_mahalanobis_neg_dist(
    x_fit: np.ndarray,
    x_eval: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Ledoit-Wolf Mahalanobis negative distance via the Woodbury matrix identity."""
    x_fit = np.asarray(x_fit, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    n, d = x_fit.shape
    mu = x_fit.mean(axis=0)
    xc = x_fit - mu
    shrinkage = float(ledoit_wolf_shrinkage(xc, assume_centered=True))
    mu_tr = float(np.sum(xc * xc) / (n * d))
    alpha = max(shrinkage * mu_tr, 1e-12)
    scale = np.sqrt(max(1.0 - shrinkage, 0.0) / n)

    utu = (scale * scale) * (xc @ xc.T)
    m_mat = np.eye(n, dtype=np.float64) + utu / alpha

    yc = x_eval - mu
    v_mat = scale * (yc @ xc.T)
    z_mat = np.linalg.solve(m_mat, v_mat.T).T
    d2 = np.sum(yc * yc, axis=1) / alpha - np.sum(v_mat * z_mat, axis=1) / (alpha * alpha)
    d2 = np.maximum(d2, 0.0)
    return -np.sqrt(d2), shrinkage


def _compute_proto_last(
    h_last_norm: np.ndarray,
    fit_idx: np.ndarray,
    y_fit: np.ndarray,
    cal_idx: np.ndarray,
    te_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Leave-One-Out (LOO) Layer-64 prototype cosine margin."""
    hl_tr = h_last_norm[fit_idx]
    pos_mask = y_fit == 1
    neg_mask = y_fit == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    if n_pos == 0 or n_neg == 0:
        return (
            np.zeros(len(fit_idx), dtype=np.float64),
            np.zeros(len(cal_idx), dtype=np.float64),
            np.zeros(len(te_idx), dtype=np.float64),
        )

    sum_pos = hl_tr[pos_mask].sum(axis=0)
    sum_neg = hl_tr[neg_mask].sum(axis=0)
    mu_pos = sum_pos / n_pos
    mu_neg = sum_neg / n_neg

    dir_full = mu_pos - mu_neg
    dir_full = dir_full / max(float(np.linalg.norm(dir_full)), 1e-12)

    p_fit = np.zeros(len(fit_idx), dtype=np.float64)
    for k in range(len(fit_idx)):
        if y_fit[k] == 1 and n_pos > 1:
            dk = (sum_pos - hl_tr[k]) / (n_pos - 1) - mu_neg
        elif y_fit[k] == 0 and n_neg > 1:
            dk = mu_pos - (sum_neg - hl_tr[k]) / (n_neg - 1)
        else:
            dk = dir_full
        dk = dk / max(float(np.linalg.norm(dk)), 1e-12)
        p_fit[k] = float(hl_tr[k] @ dk)

    p_cal = h_last_norm[cal_idx] @ dir_full
    p_te = h_last_norm[te_idx] @ dir_full
    return p_fit, p_cal, p_te


def _excess_auroc_weights(z_fit: np.ndarray, y_fit: np.ndarray) -> np.ndarray:
    """Non-negative Excess-AUROC convex weights: w_j propto max(0, AUROC_j - 0.50)^2."""
    n_cues = z_fit.shape[1]
    if len(np.unique(y_fit)) < 2:
        return np.ones(n_cues, dtype=np.float64) / n_cues
    aucs = np.array([roc_auc_score(y_fit, z_fit[:, j]) for j in range(n_cues)], dtype=np.float64)
    exc = np.maximum(0.0, aucs - 0.50) ** 2
    total = float(np.sum(exc))
    return exc / total if total > 1e-8 else np.ones(n_cues, dtype=np.float64) / n_cues


def run_all_methods_cv(
    records: List[InferenceRecord],
    n_splits: int = 5,
    target_t: float = 0.75,
    crc_alphas: Tuple[float, ...] = CRC_ALPHAS_DEFAULT,
    seed: int = 42,
) -> Tuple[Dict[str, MethodOutputs], Dict]:
    """Run zero-leakage AP-only 5-fold QID-grouped CV for all 7 core methods."""
    n = len(records)
    logits_all = np.vstack([r.logits for r in records]).astype(np.float64)
    raw_probs_all = np.vstack([r.raw_probs for r in records]).astype(np.float64)

    p_max_all = np.array([_max_factual_prob(r, r.raw_probs) for r in records], dtype=np.float64)
    delta_idk_all = np.array([_delta_idk(r) for r in records], dtype=np.float64)
    self_cert_all = _self_certainty_all(raw_probs_all)

    h_last_norm = _l2_normalize_rows(
        np.vstack([r.hidden_last for r in records]).astype(np.float64), eps=1e-12
    )

    ap_idx_all = np.array(
        [i for i, r in enumerate(records) if r.instance.regime == "AP"], dtype=int
    )
    ap_qids = np.array([records[i].instance.qid for i in ap_idx_all])
    ap_cats = np.array([records[i].instance.category for i in ap_idx_all])
    assert len(ap_qids) == len(set(ap_qids)), "Expected exactly one AP record per QID."

    qid_to_all_idx: Dict[str, List[int]] = {}
    for idx, r in enumerate(records):
        qid_to_all_idx.setdefault(r.instance.qid, []).append(idx)

    outputs: Dict[str, MethodOutputs] = {}

    def _register(key: str, scorer: str, policy: str) -> None:
        outputs[key] = MethodOutputs(
            name=key,
            scorer=scorer,
            policy=policy,
            verif_scores=np.zeros(n, dtype=np.float64),
            abstain_flags=np.zeros(n, dtype=bool),
            calibrated_probs=raw_probs_all.copy(),
        )

    _register("Passive-IDK", "Passive-IDK", "Raw Argmax")
    for sc in ACTIVE_SCORERS:
        _register(f"{sc} + Kalai", sc, "Kalai (t=0.75)")
        for a in crc_alphas:
            _register(f"{sc} + CRC({a:.2f})", sc, f"CRC (a={a:.2f})")

    skf_outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_sizes: List[int] = []
    cal_sizes: List[int] = []
    temp_records: List[float] = []
    bc_l2_records: List[float] = []
    lw_shrinkage_records: List[float] = []
    gm_weights_records: List[np.ndarray] = []
    tau_kalai_records: Dict[str, List[float]] = {sc: [] for sc in ACTIVE_SCORERS}
    tau_crc002_records: Dict[str, List[float]] = {sc: [] for sc in ACTIVE_SCORERS}

    for fold_id, (tr_rel, te_rel) in enumerate(skf_outer.split(ap_idx_all, ap_cats)):
        tr_ap_idx = ap_idx_all[tr_rel]
        tr_ap_cats = ap_cats[tr_rel]
        te_qids = set(ap_qids[te_rel])
        te_all = np.array(
            [idx for q in sorted(te_qids) for idx in qid_to_all_idx[q]], dtype=int
        )

        # Split clean AP training QIDs 60/40 (category-stratified) into fit_idx and cal_idx
        skf_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + fold_id)
        inner_splits = list(skf_inner.split(tr_ap_idx, tr_ap_cats))
        cal_rel = np.concatenate([inner_splits[0][1], inner_splits[1][1]])
        cal_mask = np.zeros(len(tr_ap_idx), dtype=bool)
        cal_mask[cal_rel] = True
        fit_idx = tr_ap_idx[~cal_mask]
        cal_idx = tr_ap_idx[cal_mask]

        fit_sizes.append(len(fit_idx))
        cal_sizes.append(len(cal_idx))

        # Programmatic zero-leakage assertions
        assert all(records[i].instance.regime == "AP" for i in fit_idx)
        assert all(records[i].instance.regime == "AP" for i in cal_idx)
        fit_qids = {records[i].instance.qid for i in fit_idx}
        cal_qids = {records[i].instance.qid for i in cal_idx}
        assert fit_qids.isdisjoint(cal_qids)
        assert fit_qids.isdisjoint(te_qids)
        assert cal_qids.isdisjoint(te_qids)

        y_fit = _best_factual_correct_labels(records, fit_idx)
        y_cal = _best_factual_correct_labels(records, cal_idx)

        # ------------------------------------------------------------------
        # 0. Passive-IDK (unverified baseline)
        # ------------------------------------------------------------------
        for idx in te_all:
            rec = records[idx]
            msp_val = p_max_all[idx]
            outputs["Passive-IDK"].verif_scores[idx] = msp_val
            outputs["Passive-IDK"].abstain_flags[idx] = _passive_abstain(rec, rec.raw_probs)

        # ------------------------------------------------------------------
        # 1. Raw-MSP (parameter-free on fit)
        # ------------------------------------------------------------------
        msp_cal, msp_te = p_max_all[cal_idx], p_max_all[te_all]

        # 2. Self-Certainty (parameter-free on fit)
        sc_cal, sc_te = self_cert_all[cal_idx], self_cert_all[te_all]

        # 3. TempScaling (fits scalar temperature tau via NLL on clean AP fit)
        fit_targets = np.array([records[i].instance.correct_idx for i in fit_idx], dtype=int)
        fit_logits = logits_all[fit_idx]

        def _nll(temp: float) -> float:
            p = _softmax(fit_logits / max(temp, 0.05), axis=1)
            chosen = p[np.arange(len(fit_targets)), fit_targets]
            return float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))

        opt_tau = float(minimize_scalar(_nll, bounds=(0.05, 15.0), method="bounded").x)
        temp_records.append(opt_tau)
        ts_cal_probs = _softmax(logits_all[cal_idx] / opt_tau, axis=1)
        ts_te_probs = _softmax(logits_all[te_all] / opt_tau, axis=1)
        ts_cal = np.array([_max_factual_prob(records[cal_idx[k]], ts_cal_probs[k]) for k in range(len(cal_idx))])
        ts_te = np.array([_max_factual_prob(records[te_all[k]], ts_te_probs[k]) for k in range(len(te_all))])

        # 4. Batch Calibration (fits mean logit prior z_bar strictly on clean AP fit)
        z_bar = np.mean(logits_all[fit_idx], axis=0, keepdims=True)
        bc_l2_records.append(float(np.linalg.norm(z_bar - np.mean(z_bar))))
        bc_cal_probs = _softmax(logits_all[cal_idx] - z_bar, axis=1)
        bc_te_probs = _softmax(logits_all[te_all] - z_bar, axis=1)
        bc_cal = np.array([_max_factual_prob(records[cal_idx[k]], bc_cal_probs[k]) for k in range(len(cal_idx))])
        bc_te = np.array([_max_factual_prob(records[te_all[k]], bc_te_probs[k]) for k in range(len(te_all))])
        y_cal_bc = _best_factual_correct_labels(records, cal_idx, probs_override=bc_cal_probs)

        # 5. L2-Mahalanobis (Ledoit-Wolf shrinkage on unit-normalized Layer-64 vectors)
        x_mah_fit = h_last_norm[fit_idx]
        x_mah_eval = np.vstack([h_last_norm[cal_idx], h_last_norm[te_all]])
        s_mah_eval, sh_fold = _lw_mahalanobis_neg_dist(x_mah_fit, x_mah_eval)
        lw_shrinkage_records.append(sh_fold)
        mah_cal, mah_te = s_mah_eval[: len(cal_idx)], s_mah_eval[len(cal_idx) :]

        # 6. GeoMargin (3-cue non-negative Excess-AUROC fusion: p_max, delta_idk, proto_last)
        p_fit, p_cal, p_te = _compute_proto_last(h_last_norm, fit_idx, y_fit, cal_idx, te_all)
        cues_fit = np.column_stack([p_max_all[fit_idx], delta_idk_all[fit_idx], p_fit])
        cues_cal = np.column_stack([p_max_all[cal_idx], delta_idk_all[cal_idx], p_cal])
        cues_te = np.column_stack([p_max_all[te_all], delta_idk_all[te_all], p_te])
        scaler = StandardScaler().fit(cues_fit)
        z_fit, z_cal, z_te = scaler.transform(cues_fit), scaler.transform(cues_cal), scaler.transform(cues_te)
        w_gm = _excess_auroc_weights(z_fit, y_fit)
        gm_weights_records.append(w_gm.copy())
        gm_cal = z_cal @ w_gm
        gm_te = z_te @ w_gm

        # ------------------------------------------------------------------
        # Apply IDENTICAL Stage 1 (Kalai) and Stage 2 (CRC) policies to ALL 6 active scorers
        # ------------------------------------------------------------------
        scorer_bundle = {
            "Raw-MSP": (msp_cal, msp_te, y_cal, None, None),
            "Self-Certainty": (sc_cal, sc_te, y_cal, None, None),
            "TempScaling": (ts_cal, ts_te, y_cal, ts_cal_probs, ts_te_probs),
            "Batch Calibration": (bc_cal, bc_te, y_cal_bc, bc_cal_probs, bc_te_probs),
            "L2-Mahalanobis": (mah_cal, mah_te, y_cal, None, None),
            "GeoMargin": (gm_cal, gm_te, y_cal, None, None),
        }

        for sc_name, (sc_v, st, yc_u, cal_po, te_po) in scorer_bundle.items():
            # Respect passive IDK abstention on cal_idx so unconditional CRC loss is exact
            cal_eff = sc_v.copy()
            for k, ci in enumerate(cal_idx):
                p_c = cal_po[k] if cal_po is not None else records[ci].raw_probs
                if _passive_abstain(records[ci], p_c):
                    cal_eff[k] = -1e12

            # Stage 1: Kalai (t=0.75)
            tau_k = _tune_threshold_kalai(cal_eff, yc_u, target_t=target_t)
            tau_kalai_records[sc_name].append(tau_k)
            k_key = f"{sc_name} + Kalai"
            for k, idx in enumerate(te_all):
                p_vec = te_po[k] if te_po is not None else records[idx].raw_probs
                outputs[k_key].verif_scores[idx] = st[k]
                outputs[k_key].abstain_flags[idx] = _passive_abstain(records[idx], p_vec) or bool(
                    st[k] < tau_k
                )
                if te_po is not None:
                    outputs[k_key].calibrated_probs[idx] = te_po[k]

            # Stage 2: Monotone CRC across all nominal budgets alpha
            for alpha in crc_alphas:
                tau_crc = _select_true_crc_threshold(cal_eff, yc_u, alpha=alpha)
                if abs(alpha - 0.02) < 1e-9:
                    tau_crc002_records[sc_name].append(tau_crc)
                c_key = f"{sc_name} + CRC({alpha:.2f})"
                for k, idx in enumerate(te_all):
                    p_vec = te_po[k] if te_po is not None else records[idx].raw_probs
                    outputs[c_key].verif_scores[idx] = st[k]
                    outputs[c_key].abstain_flags[idx] = _passive_abstain(records[idx], p_vec) or bool(
                        st[k] < tau_crc
                    )
                    if te_po is not None:
                        outputs[c_key].calibrated_probs[idx] = te_po[k]

    gm_w_arr = np.vstack(gm_weights_records)
    diagnostics = {
        "protocol": "5-fold_QID_grouped_CV_AP_only_fit_and_cal",
        "fit_size_mean": round(float(np.mean(fit_sizes)), 1),
        "cal_size_mean": round(float(np.mean(cal_sizes)), 1),
        "temp_scaling_tau": {
            "mean": round(float(np.mean(temp_records)), 4),
            "std": round(float(np.std(temp_records)), 4),
        },
        "bc_logit_prior_l2_dev": {
            "mean": round(float(np.mean(bc_l2_records)), 4),
            "std": round(float(np.std(bc_l2_records)), 4),
        },
        "lw_mahalanobis_shrinkage": {
            "mean": round(float(np.mean(lw_shrinkage_records)), 4),
            "std": round(float(np.std(lw_shrinkage_records)), 4),
        },
        "geomargin_weights": {
            nm: {
                "mean": round(float(m), 4),
                "std": round(float(s), 4),
            }
            for nm, m, s in zip(GEOMARGIN_CUES, gm_w_arr.mean(axis=0), gm_w_arr.std(axis=0))
        },
        "thresholds": {
            sc: {
                "tau_kalai_mean": round(float(np.mean(tau_kalai_records[sc])), 4),
                "tau_kalai_std": round(float(np.std(tau_kalai_records[sc])), 4),
                "tau_crc002_mean": round(float(np.mean(tau_crc002_records[sc])), 4),
                "tau_crc002_std": round(float(np.std(tau_crc002_records[sc])), 4),
            }
            for sc in ACTIVE_SCORERS
        },
    }

    return outputs, diagnostics
