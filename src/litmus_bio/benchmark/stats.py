"""Statistical evaluation primitives with mandatory 95% confidence intervals.

Never report rates or AUCs without uncertainty bounds:
- Proportions (TPR, FPR, precision, MMP accuracy): Clopper-Pearson exact binomial 95% CI.
- Ranking metrics (ROC-AUC, PR-AUC, EF10%, Spearman rho): Stratified bootstrap 95% CI.
- Model comparisons (Boltz-2 vs ECFP4, Holo vs Apo): Paired bootstrap Delta-AUC 95% CI + two-sided p-value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from scipy import stats as sp_stats
from sklearn.metrics import average_precision_score, roc_auc_score

ScoreDirection = Literal["higher_is_better", "lower_is_better"]


def orient_scores_higher_is_better(
    scores: Sequence[float | None],
    direction: ScoreDirection,
) -> list[float | None]:
    """Orient scores so larger values rank as stronger predicted binders for AUC/EF metrics.

    Only call this helper when computing ranking statistics (ROC-AUC, PR-AUC, EF10%, paired
    Delta-AUC). Raw model outputs (such as AutoDock Vina ``-9.4 kcal/mol``) must always be
    persisted and displayed un-negated alongside ``score_direction``.
    """
    if direction not in ("higher_is_better", "lower_is_better"):
        raise ValueError(
            f"Unsupported score direction {direction!r}; expected 'higher_is_better' or 'lower_is_better'."
        )
    negate = direction == "lower_is_better"
    oriented: list[float | None] = []
    for val in scores:
        if val is None or isinstance(val, bool):
            oriented.append(None)
            continue
        fval = float(val)
        if not math.isfinite(fval):
            oriented.append(fval)
        elif negate:
            oriented.append((-fval) + 0.0)
        else:
            oriented.append(fval)
    return oriented


class ProportionCI(BaseModel):
    k: int
    n: int
    rate: float
    ci_low: float
    ci_high: float
    method: str = "clopper_pearson_95"


class MetricCI(BaseModel):
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    n_pos: int | None = None
    n_neg: int | None = None
    method: str = "stratified_bootstrap_95"


class PairedDeltaCI(BaseModel):
    metric: str
    score_a_name: str
    score_b_name: str
    estimate_a: float | None
    estimate_b: float | None
    delta_a_minus_b: float | None
    ci_low: float | None
    ci_high: float | None
    p_value_two_sided: float | None
    n: int


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> ProportionCI:
    """Exact binomial Clopper-Pearson (1 - alpha) confidence interval."""
    if n <= 0:
        return ProportionCI(k=0, n=0, rate=0.0, ci_low=0.0, ci_high=1.0)
    k = max(0, min(k, n))
    rate = k / n
    lo = 0.0 if k == 0 else float(sp_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return ProportionCI(
        k=k,
        n=n,
        rate=round(rate, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
    )


def _enrichment_factor(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    n = len(y_true)
    n_pos = int(np.sum(y_true == 1))
    if n == 0 or n_pos == 0:
        return 0.0
    k = max(1, math.ceil(n * frac))
    # Deterministic tie-breaking: sort descending by score
    order = np.argsort(-y_score, kind="mergesort")
    top_pos = int(np.sum(y_true[order[:k]] == 1))
    base_rate = n_pos / n
    return float((top_pos / k) / base_rate)


def _stratified_bootstrap_indices(
    y: np.ndarray, n_boot: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    pos_draws = rng.choice(pos_idx, size=(n_boot, len(pos_idx)), replace=True)
    neg_draws = rng.choice(neg_idx, size=(n_boot, len(neg_idx)), replace=True)
    return pos_draws, neg_draws


def bootstrap_roc_auc_ci(
    y_true: Sequence[int],
    y_score: Sequence[float | None],
    *,
    direction: ScoreDirection = "higher_is_better",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    oriented = orient_scores_higher_is_better(y_score, direction)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray([np.nan if v is None else v for v in oriented], dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return MetricCI(estimate=None, ci_low=None, ci_high=None, n=len(y), n_pos=n_pos, n_neg=n_neg)

    est = float(roc_auc_score(y, s))
    pos_draws, neg_draws = _stratified_bootstrap_indices(y, n_boot, seed)
    boots = np.empty(n_boot, dtype=float)
    y_b = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    for i in range(n_boot):
        s_b = np.concatenate([s[pos_draws[i]], s[neg_draws[i]]])
        boots[i] = roc_auc_score(y_b, s_b)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return MetricCI(
        estimate=round(est, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=len(y),
        n_pos=n_pos,
        n_neg=n_neg,
    )


def bootstrap_pr_auc_ci(
    y_true: Sequence[int],
    y_score: Sequence[float | None],
    *,
    direction: ScoreDirection = "higher_is_better",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    oriented = orient_scores_higher_is_better(y_score, direction)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray([np.nan if v is None else v for v in oriented], dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return MetricCI(estimate=None, ci_low=None, ci_high=None, n=len(y), n_pos=n_pos, n_neg=n_neg)

    est = float(average_precision_score(y, s))
    pos_draws, neg_draws = _stratified_bootstrap_indices(y, n_boot, seed)
    boots = np.empty(n_boot, dtype=float)
    y_b = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    for i in range(n_boot):
        s_b = np.concatenate([s[pos_draws[i]], s[neg_draws[i]]])
        boots[i] = average_precision_score(y_b, s_b)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return MetricCI(
        estimate=round(est, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=len(y),
        n_pos=n_pos,
        n_neg=n_neg,
    )


def bootstrap_ef_ci(
    y_true: Sequence[int],
    y_score: Sequence[float | None],
    *,
    direction: ScoreDirection = "higher_is_better",
    frac: float = 0.10,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    oriented = orient_scores_higher_is_better(y_score, direction)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray([np.nan if v is None else v for v in oriented], dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return MetricCI(estimate=None, ci_low=None, ci_high=None, n=len(y), n_pos=n_pos, n_neg=n_neg)

    est = _enrichment_factor(y, s, frac=frac)
    pos_draws, neg_draws = _stratified_bootstrap_indices(y, n_boot, seed)
    boots = np.empty(n_boot, dtype=float)
    y_b = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    for i in range(n_boot):
        s_b = np.concatenate([s[pos_draws[i]], s[neg_draws[i]]])
        boots[i] = _enrichment_factor(y_b, s_b, frac=frac)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return MetricCI(
        estimate=round(est, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=len(y),
        n_pos=n_pos,
        n_neg=n_neg,
    )


def bootstrap_spearman_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = len(xa)
    if n < 4 or np.std(xa) == 0 or np.std(ya) == 0:
        return MetricCI(estimate=None, ci_low=None, ci_high=None, n=n, method="bootstrap_spearman_95")

    est = float(sp_stats.spearmanr(xa, ya).statistic)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = xa[idx], ya[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            continue
        r = float(sp_stats.spearmanr(xb, yb).statistic)
        if math.isfinite(r):
            boots.append(r)
    if not boots:
        return MetricCI(estimate=round(est, 4), ci_low=None, ci_high=None, n=n, method="bootstrap_spearman_95")
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return MetricCI(
        estimate=round(est, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=n,
        method="bootstrap_spearman_95",
    )


def paired_bootstrap_delta_auc(
    y_true: Sequence[int],
    score_a: Sequence[float],
    score_b: Sequence[float],
    *,
    score_a_name: str = "A",
    score_b_name: str = "B",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedDeltaCI:
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)
    mask = np.isfinite(sa) & np.isfinite(sb)
    y, sa, sb = y[mask], sa[mask], sb[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return PairedDeltaCI(
            metric="ROC-AUC",
            score_a_name=score_a_name,
            score_b_name=score_b_name,
            estimate_a=None,
            estimate_b=None,
            delta_a_minus_b=None,
            ci_low=None,
            ci_high=None,
            p_value_two_sided=None,
            n=len(y),
        )

    auc_a = float(roc_auc_score(y, sa))
    auc_b = float(roc_auc_score(y, sb))
    delta = auc_a - auc_b

    pos_draws, neg_draws = _stratified_bootstrap_indices(y, n_boot, seed)
    y_b = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = np.concatenate([pos_draws[i], neg_draws[i]])
        deltas[i] = roc_auc_score(y_b, sa[idx]) - roc_auc_score(y_b, sb[idx])

    lo, hi = np.quantile(deltas, [alpha / 2.0, 1.0 - alpha / 2.0])
    # Finite-sample (k + 1) / (B + 1) floor: NEVER report p = 0.0000 from finite bootstrap draws!
    p_le = (int(np.sum(deltas <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(deltas >= 0.0)) + 1) / (n_boot + 1)
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return PairedDeltaCI(
        metric="ROC-AUC",
        score_a_name=score_a_name,
        score_b_name=score_b_name,
        estimate_a=round(auc_a, 4),
        estimate_b=round(auc_b, 4),
        delta_a_minus_b=round(delta, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        p_value_two_sided=round(p_two, 4),
        n=len(y),
    )


def evaluate_mmp_pairs(
    active_scores: Sequence[float],
    inactive_scores: Sequence[float],
) -> dict[str, object]:
    """Evaluate Regime B matched molecular pairs (active vs close inactive neighbor)."""
    a = np.asarray(active_scores, dtype=float)
    b = np.asarray(inactive_scores, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n == 0:
        return {
            "n_pairs": 0,
            "accuracy": clopper_pearson_ci(0, 0).model_dump(),
            "mean_delta": None,
            "median_delta": None,
            "wilcoxon_p_two_sided": None,
        }
    diffs = a - b
    wins = int(np.sum(diffs > 0))
    ci = clopper_pearson_ci(wins, n)
    p_val: float | None = None
    if np.any(diffs != 0):
        try:
            p_val = round(float(sp_stats.wilcoxon(diffs, alternative="two-sided").pvalue), 5)
        except ValueError:
            p_val = None
    return {
        "n_pairs": n,
        "accuracy": ci.model_dump(),
        "mean_delta": round(float(np.mean(diffs)), 4),
        "median_delta": round(float(np.median(diffs)), 4),
        "wilcoxon_p_two_sided": p_val,
    }


def evaluate_did_pairs(
    intended_active: Sequence[float],
    intended_inactive: Sequence[float],
    control_active: Sequence[float],
    control_inactive: Sequence[float],
    *,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Paired Difference-in-Differences evaluation for Regime-B pocket-swapped similarity pairs.

    For each pair i:
      delta_intended[i] = intended_active[i] - intended_inactive[i]
      delta_control[i]  = control_active[i]  - control_inactive[i]
      did[i]            = delta_intended[i]  - delta_control[i]

    Any ligand-only (protein-blind) score has identical deltas in both pockets -> did[i] == 0 identically!
    """
    ia = np.asarray(intended_active, dtype=float)
    ii = np.asarray(intended_inactive, dtype=float)
    ca = np.asarray(control_active, dtype=float)
    ci_arr = np.asarray(control_inactive, dtype=float)
    mask = np.isfinite(ia) & np.isfinite(ii) & np.isfinite(ca) & np.isfinite(ci_arr)
    ia, ii, ca, ci_arr = ia[mask], ii[mask], ca[mask], ci_arr[mask]
    n = len(ia)
    if n == 0:
        return {
            "n_pairs": 0,
            "intended_pair_accuracy": clopper_pearson_ci(0, 0).model_dump(),
            "control_pair_accuracy": clopper_pearson_ci(0, 0).model_dump(),
            "did_positive_rate": clopper_pearson_ci(0, 0).model_dump(),
            "mean_delta_intended": None,
            "mean_delta_control": None,
            "mean_did": None,
            "mean_did_ci_95": [None, None],
            "median_did": None,
            "exact_sign_test_p_two_sided": None,
            "permutation_p_two_sided": None,
            "wilcoxon_p_two_sided": None,
        }

    d_int = ia - ii
    d_ctl = ca - ci_arr
    did = d_int - d_ctl

    int_wins = int(np.sum(d_int > 0))
    ctl_wins = int(np.sum(d_ctl > 0))
    did_wins = int(np.sum(did > 0))
    did_nonzero = int(np.sum(did != 0))

    sign_p = (
        round(float(sp_stats.binomtest(did_wins, did_nonzero, 0.5, alternative="two-sided").pvalue), 5)
        if did_nonzero > 0
        else 1.0
    )

    wilc_p: float | None = None
    if did_nonzero > 0:
        try:
            wilc_p = round(float(sp_stats.wilcoxon(did, alternative="two-sided").pvalue), 5)
        except ValueError:
            wilc_p = None

    # Exact paired sign-flip permutation test (exhaustive when n <= 16, else Monte Carlo with (k+1)/(B+1) floor)
    obs_mean = float(np.mean(did))
    if n <= 16:
        n_tot = 1 << n
        signs = ((np.arange(n_tot)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_means = (signs @ did) / n
        perm_p = float(np.mean(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        perm_means = (signs @ did) / n
        perm_p = (int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12)) + 1) / (n_perm + 1)

    rng_b = np.random.default_rng(seed + 1)
    boot_idx = rng_b.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(did[boot_idx], axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])

    return {
        "n_pairs": n,
        "intended_pair_accuracy": clopper_pearson_ci(int_wins, n).model_dump(),
        "control_pair_accuracy": clopper_pearson_ci(ctl_wins, n).model_dump(),
        "did_positive_rate": clopper_pearson_ci(did_wins, n).model_dump(),
        "mean_delta_intended": round(float(np.mean(d_int)), 4),
        "mean_delta_control": round(float(np.mean(d_ctl)), 4),
        "mean_did": round(obs_mean, 4),
        "mean_did_ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "median_did": round(float(np.median(did)), 4),
        "exact_sign_test_p_two_sided": sign_p,
        "permutation_p_two_sided": round(perm_p, 5),
        "wilcoxon_p_two_sided": wilc_p,
    }


def assess_sar_probability_saturation(
    active_scores: Sequence[float],
    *,
    close_pair_active_scores: Sequence[float] | None = None,
    all_raw_scores: Sequence[float] | None = None,
    higher_is_better: bool = True,
    median_active_cutoff: float = 0.75,
    pair_ceiling_cutoff: float = 0.80,
    pair_ceiling_fraction: float = 0.50,
) -> dict[str, Any]:
    """Detect sigmoid ceiling saturation on ``[0, 1]`` probability scores for fine SAR / DiD ranking."""
    act = np.asarray(active_scores, dtype=float)
    act = act[np.isfinite(act)]
    probe = np.asarray(all_raw_scores if all_raw_scores is not None else act, dtype=float)
    probe = probe[np.isfinite(probe)]

    is_prob_bounded = (
        higher_is_better
        and len(probe) > 0
        and float(np.min(probe)) >= -1e-9
        and float(np.max(probe)) <= 1.0 + 1e-9
    )
    if not is_prob_bounded or len(act) == 0:
        advisory_code = (
            "NOT_APPLICABLE_NO_ACTIVES"
            if is_prob_bounded and len(act) == 0
            else "NOT_APPLICABLE_NON_PROBABILITY_SCORE"
        )
        return {
            "applicable": False,
            "saturated": False,
            "advisory": advisory_code,
            "median_active_prob": None,
            "frac_close_pair_actives_ge_080": None,
            "frac_close_pair_actives_ge_085": None,
            "recommended_metric": "primary_score",
            "note": "Primary score is not a [0, 1] higher-is-better probability.",
        }

    med_active = round(float(np.median(act)), 4)
    pair_arr = (
        np.asarray(close_pair_active_scores, dtype=float)
        if close_pair_active_scores is not None and len(close_pair_active_scores) > 0
        else np.array([], dtype=float)
    )
    pair_arr = pair_arr[np.isfinite(pair_arr)]

    frac_080 = round(float(np.mean(pair_arr >= pair_ceiling_cutoff)), 4) if len(pair_arr) > 0 else None
    frac_085 = round(float(np.mean(pair_arr >= 0.85)), 4) if len(pair_arr) > 0 else None

    saturated = bool(
        med_active >= median_active_cutoff
        or (frac_080 is not None and frac_080 >= pair_ceiling_fraction)
    )
    if saturated:
        return {
            "applicable": True,
            "saturated": True,
            "advisory": "CEILING_SATURATED_SWITCH_TO_CONTINUOUS_AFFINITY",
            "median_active_prob": med_active,
            "frac_close_pair_actives_ge_080": frac_080,
            "frac_close_pair_actives_ge_085": frac_085,
            "recommended_metric": "-affinity_pred_value",
            "note": (
                "Active probability scores cluster near the [0, 1] sigmoid ceiling "
                f"(median_active_prob={med_active:.4f}); switch to continuous -affinity_pred_value "
                "for within-series SAR and close-analog DiD ranking."
            ),
        }
    return {
        "applicable": True,
        "saturated": False,
        "advisory": "UNSATURATED_STAY_ON_PROBABILITY",
        "median_active_prob": med_active,
        "frac_close_pair_actives_ge_080": frac_080,
        "frac_close_pair_actives_ge_085": frac_085,
        "recommended_metric": "affinity_probability",
        "note": (
            f"Active probability scores remain below the sigmoid ceiling (median_active_prob={med_active:.4f}); "
            "stay on binary probability for primary discrimination and DiD ranking."
        ),
    }
