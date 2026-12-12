"""Causal estimator for two-drug (drug-drug interaction) effects.

A pair of drug classes (A, B) defines a four-arm treatment

    T = (a, b) in {(0,0), (1,0), (0,1), (1,1)}

and the counterfactual risks under each arm are

    mu_ab = E[ Y(a, b) ]

Everything the study reports is a contrast of those four numbers:

    ate_a       = mu10 - mu00                      effect of A alone
    ate_b       = mu01 - mu00                      effect of B alone
    ate_both    = mu11 - mu00                      effect of taking both vs neither
    ddi_ate     = mu11 - mu10 - mu01 + mu00        <-- the DDI ATE score

``ddi_ate`` is the interaction contrast on the additive (risk-difference) scale: the excess
risk from the combination over and above what the two drugs contribute separately. It is
zero when the drugs merely add up, positive under synergistic harm, negative under
antagonism. Two rescalings of the same quantity are reported alongside it because the
pharmaco-epidemiology literature uses them:

    reri        = ddi_ate / mu00                   relative excess risk due to interaction
    mult_int    = log( (mu11 * mu00) / (mu10 * mu01) )   interaction on the multiplicative scale

Two estimators are computed for every pair:

  * **g-computation** — fit one outcome model m(a, b, X) that carries an A x B interaction,
    predict all four arms for every patient, average. Consistent only if the outcome model
    is right.
  * **multi-arm AIPW** — additionally fit a four-class propensity model e_ab(X) and use

        psi_i(ab) = 1{T_i = ab} / e_ab(X_i) * (Y_i - m_ab(X_i)) + m_ab(X_i)
        mu_ab     = mean_i psi_i(ab)

    which is doubly robust: consistent if *either* the outcome model or the propensity
    model is right. Because every estimand above is linear in the mu's, the influence
    function of any contrast is the matching combination of psi_i, so standard errors and
    confidence intervals come straight from its sample variance — no bootstrap needed.

Both nuisance models are **cross-fitted**: fitted on K-1 folds and predicted on the held-out
fold, so a flexible learner cannot overfit its way into the effect estimate.

When the outcome is measured for only some patients, pass ``r`` (the measured indicator): a
third cross-fitted model pi_ab(X) = P(R=1 | T=ab, X) joins the two above, the outcome model
is fitted on the measured, and the correction term becomes 1{T=ab} R / (e_ab pi_ab) (Y - m_ab),
so the estimate describes everyone passed in rather than only those who were measured. See
``single_estimator`` for the reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARMS = [(0, 0), (1, 0), (0, 1), (1, 1)]
ARM_NAMES = {(0, 0): "00", (1, 0): "10", (0, 1): "01", (1, 1): "11"}


@dataclass
class PairResult:
    pair: str
    group_a: str
    group_b: str
    outcome: str
    n_total: int
    n_00: int
    n_10: int
    n_01: int
    n_11: int
    y_rate_00: float
    y_rate_10: float
    y_rate_01: float
    y_rate_11: float

    # g-computation plug-in
    gcomp_mu00: float = np.nan
    gcomp_mu10: float = np.nan
    gcomp_mu01: float = np.nan
    gcomp_mu11: float = np.nan
    gcomp_ddi_ate: float = np.nan

    # doubly robust
    mu00: float = np.nan
    mu10: float = np.nan
    mu01: float = np.nan
    mu11: float = np.nan
    ate_a: float = np.nan
    ate_b: float = np.nan
    ate_both: float = np.nan
    ddi_ate: float = np.nan
    ddi_ate_se: float = np.nan
    ddi_ate_lo: float = np.nan
    ddi_ate_hi: float = np.nan
    ddi_ate_p: float = np.nan
    reri: float = np.nan
    mult_int: float = np.nan

    # bootstrap (only populated when n_bootstrap > 0)
    boot_lo: float = np.nan
    boot_hi: float = np.nan
    boot_se: float = np.nan
    n_boot: int = 0

    # overlap / positivity diagnostics
    min_ps_11: float = np.nan
    frac_ps_11_below_clip: float = np.nan
    max_weight: float = np.nan
    n_trimmed: int = 0
    frac_trimmed: float = np.nan
    n_analyzed: int = 0
    n_measured: int = 0            # outcome observed; equals n_total unless r is given
    frac_pi_clipped: float = np.nan
    note: str = ""


def _fit_logistic(x_tr, y_tr, n_classes=2, seed=0):
    """Fit regularized logistic regression on standardized features.

    Returns a callable ``predict(x) -> (n, n_classes)`` whose columns are aligned to
    0..n_classes-1 even when a class is absent from the training fold. Fitting is separated
    from prediction so the outcome model can be fitted once per fold and then evaluated at
    each of the four treatment arms.
    """
    x_tr = np.asarray(x_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr).astype(int)

    if y_tr.size == 0:
        return lambda x: np.full((np.asarray(x).shape[0], n_classes), 1.0 / n_classes)

    present = np.unique(y_tr)
    if present.size < 2:
        def const(x):
            out = np.zeros((np.asarray(x).shape[0], n_classes))
            out[:, present[0]] = 1.0
            return out
        return const

    model = make_pipeline(
        StandardScaler(with_mean=True),
        LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0, random_state=seed),
    )
    model.fit(x_tr, y_tr)
    classes = [int(c) for c in model.classes_]

    def predict(x):
        proba = model.predict_proba(np.asarray(x, dtype=np.float64))
        out = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
        for j, cls in enumerate(classes):
            out[:, cls] = proba[:, j]
        return out

    return predict


def _fit_predict_proba(x_tr, y_tr, x_pred, n_classes=2, seed=0):
    return _fit_logistic(x_tr, y_tr, n_classes=n_classes, seed=seed)(x_pred)


def _crossfit(x, y, arm, n_splits=5, seed=42, propensity_only=False, r=None):
    """Cross-fitted nuisances.

    Returns e (n x 4 propensity for each arm), m (n x 4 outcome prediction under each arm) and
    p (n x 4 probability that the outcome is measured under each arm; None unless ``r``).
    The outcome model is fitted on all patients with arm indicators plus their interactions
    with X, then evaluated with the arm set to each of the four values in turn — this is the
    single-model form of g-computation and shares strength across arms, which matters when
    the doubly-exposed cell is small.
    """
    n = x.shape[0]
    e = np.full((n, 4), np.nan)
    m = np.full((n, 4), np.nan)
    p = None if r is None else np.full((n, 4), np.nan)

    counts = np.bincount(arm, minlength=4)
    k = int(max(2, min(n_splits, counts[counts > 0].min())))
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    # Stratify on arm x outcome so rare cells stay represented in every fold; unmeasured
    # patients form their own outcome level.
    strat = arm * 2 + y.astype(int) if r is None else arm * 3 + np.where(r, y.astype(int), 2)
    strat_counts = np.bincount(strat)
    if (strat_counts[strat_counts > 0]).min() < k:
        strat = arm

    for tr, te in splitter.split(x, strat):
        e[te] = _fit_predict_proba(x[tr], arm[tr], x[te], n_classes=4, seed=seed)
        if propensity_only:
            continue

        # Outcome model: X, the two treatment indicators, their product, and the
        # treatment-by-covariate interactions that let each arm have its own slope.
        a_tr = (arm[tr] == 1) | (arm[tr] == 3)
        b_tr = (arm[tr] == 2) | (arm[tr] == 3)
        design_tr = _outcome_design(x[tr], a_tr.astype(float), b_tr.astype(float))
        fit = slice(None) if r is None else r[tr]
        outcome_model = _fit_logistic(design_tr[fit], y[tr][fit], n_classes=2, seed=seed)
        measure_model = (None if r is None else
                         _fit_logistic(design_tr, r[tr].astype(int), n_classes=2, seed=seed))
        for j, (a_val, b_val) in enumerate(ARMS):
            design_te = _outcome_design(
                x[te],
                np.full(len(te), float(a_val)),
                np.full(len(te), float(b_val)),
            )
            m[te, j] = outcome_model(design_te)[:, 1]
            if measure_model is not None:
                p[te, j] = measure_model(design_te)[:, 1]

    return e, m, p


def _outcome_design(x, a, b):
    """[X, a, b, a*b, a*X, b*X] — an outcome model that is fully saturated in the treatments
    and lets the covariate effect differ by exposure arm."""
    a = a.reshape(-1, 1)
    b = b.reshape(-1, 1)
    return np.hstack([x, a, b, a * b, a * x, b * x])


def _aipw_arms(y, arm, x, clip, n_splits, seed, r=None, clip_r=0.05):
    """Cross-fit the nuisances and return the per-arm influence functions psi, propensities e,
    outcome predictions m, the AIPW weights w, and the share of measurement probabilities
    floored at ``clip_r`` (NaN without ``r``)."""
    n = y.shape[0]
    e, m, p = _crossfit(x, y, arm, n_splits=n_splits, seed=seed, r=r)
    e = np.clip(e, clip, 1.0)
    e = e / e.sum(axis=1, keepdims=True)
    m = np.clip(m, 1e-6, 1 - 1e-6)
    frac_pi_clipped = np.nan
    if p is not None:
        frac_pi_clipped = float((p[np.arange(n), arm] < clip_r).mean())
        p = np.clip(p, clip_r, 1.0)

    psi = np.zeros((n, 4))
    w = np.zeros((n, 4))
    for j in range(4):
        w[:, j] = (arm == j) / e[:, j] if p is None else (arm == j) * r / (e[:, j] * p[:, j])
        psi[:, j] = w[:, j] * (y - m[:, j]) + m[:, j]
    return psi, e, m, w, frac_pi_clipped


def _contrast(mu: np.ndarray) -> float:
    """mu11 - mu10 - mu01 + mu00, with arms ordered (00, 10, 01, 11)."""
    return float(mu[3] - mu[1] - mu[2] + mu[0])


def estimate_pair(
    y,
    a,
    b,
    x,
    *,
    group_a: str,
    group_b: str,
    outcome: str,
    clip: float = 0.01,
    n_splits: int = 5,
    seed: int = 42,
    min_cell: int = 25,
    n_bootstrap: int = 0,
    trim: float = 0.01,
    # 0.40 is the point past which the "overlap population" stops describing most of the
    # cohort and the estimate becomes a curiosity. Below it, trimming is routine practice as
    # long as frac_trimmed is reported alongside the effect.
    max_frac_trimmed: float = 0.40,
    r=None,
    clip_r: float = 0.05,
    population=None,
    keep_nuisance: bool = False,
) -> PairResult:
    """Estimate the four counterfactual risks and every contrast for one drug pair.

    ``n_bootstrap`` > 0 additionally refits the whole cross-fitted procedure on patient-level
    resamples and reports a percentile interval. The influence-function interval is fast
    enough for a wide pair sweep but runs mildly anti-conservative in finite samples, so use
    the bootstrap for any pair that will be reported as a finding.

    **Positivity.** Patients whose probability of *any* of the four arms falls below ``trim``
    contribute nothing but extrapolation: the model is asked what would have happened to
    someone who essentially never receives the combination, and it answers from functional
    form rather than data. Such patients are dropped and the estimand becomes the interaction
    contrast **in the overlap population**. If more than ``max_frac_trimmed`` of the sample
    has to go, the pair is not estimable from these data and no estimate is returned — this
    matters, because clipping instead of trimming produces confident-looking effects that are
    pure extrapolation (in this cohort, DIURETIC+SGLT2 had 78% of patients below the clip and
    reported a counterfactual risk 3x anything actually observed in that arm).

    ``r`` (bool per patient) marks whose outcome was measured; ``y`` is ignored where it is
    False, and ``clip_r`` floors the measurement probability.

    ``population`` (bool per patient) replaces the trimming with a population chosen elsewhere
    (compare_same_population.py); the nuisance models are still fitted here. ``keep_nuisance``
    attaches the cross-fitted propensities and outcome predictions as ``res.nuisance``.
    """
    y = np.asarray(y, dtype=np.float64)
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    x = np.asarray(x, dtype=np.float64)
    n = y.shape[0]
    if r is not None:
        r = np.asarray(r).astype(bool)
        y = np.where(r, np.nan_to_num(y), 0.0)
    obs = np.ones(n, dtype=bool) if r is None else r

    # Constant covariates carry no information but do slow the fits and can stall lbfgs.
    # Dropping them here keeps every caller safe: which columns are degenerate depends on the
    # at-risk subset and the pair being excluded, so it cannot be decided once up front.
    keep_cols = x.var(axis=0) > 0
    if keep_cols.any():
        x = x[:, keep_cols]

    # arm index: 0 = neither, 1 = A only, 2 = B only, 3 = both
    arm = a + 2 * b
    counts = np.bincount(arm, minlength=4)
    measured = np.bincount(arm[obs], minlength=4)
    rate = [float(y[obs & (arm == j)].mean()) if measured[j] else np.nan for j in range(4)]

    res = PairResult(
        pair=f"{group_a} + {group_b}",
        group_a=group_a,
        group_b=group_b,
        outcome=outcome,
        n_total=n,
        n_00=int(counts[0]), n_10=int(counts[1]), n_01=int(counts[2]), n_11=int(counts[3]),
        y_rate_00=rate[0], y_rate_10=rate[1], y_rate_01=rate[2], y_rate_11=rate[3],
        n_measured=int(obs.sum()),
    )

    if measured.min() < min_cell:
        thin = ", ".join(f"n_{ARM_NAMES[ARMS[j]]}={measured[j]}" for j in range(4) if measured[j] < min_cell)
        res.note = (f"insufficient support (min_cell={min_cell}"
                    + (" among measured" if r is not None else "") + f": {thin})")
        return res
    if y.sum() < 5:
        res.note = f"too few outcome events (n_events={int(y.sum())})"
        return res

    # Pass 1: propensities on everyone, purely to locate the common-support region. The
    # outcome model is skipped here — it is the expensive half and pass 2 refits it anyway.
    if population is None:
        e_all = _crossfit(x, y, arm, n_splits=n_splits, seed=seed, propensity_only=True)[0]
        keep = e_all.min(axis=1) >= trim
    else:
        keep = np.asarray(population, dtype=bool)
    res.n_trimmed = int((~keep).sum())
    res.frac_trimmed = float(res.n_trimmed / n)

    if res.frac_trimmed > max_frac_trimmed:
        res.note = (f"no common support: {100 * res.frac_trimmed:.0f}% of patients have "
                    f"P(some arm) < {trim} (limit {100 * max_frac_trimmed:.0f}%)")
        if population is None:
            res.min_ps_11 = float(e_all[:, 3].min())
            res.frac_ps_11_below_clip = float((e_all[:, 3] < trim).mean())
        return res

    if res.n_trimmed:
        y, arm, x = y[keep], arm[keep], x[keep]
        obs = obs[keep]
        if r is not None:
            r = r[keep]
        n = y.shape[0]
        counts = np.bincount(arm[obs], minlength=4)
        if counts.min() < min_cell:
            res.note = (f"insufficient support after trimming for positivity "
                        f"(n_trimmed={res.n_trimmed}, smallest arm={counts.min()})")
            return res
    res.n_analyzed = n

    # Pass 2: re-fit on the overlap population; that is the population the estimate is for.
    psi, e, m, w, res.frac_pi_clipped = _aipw_arms(y, arm, x, clip, n_splits, seed, r=r, clip_r=clip_r)
    if keep_nuisance:
        res.nuisance = {"y": y.copy(), "arm": arm.copy(), "r": None if r is None else r.copy(), "e": e, "q": m}
    mu = psi.mean(axis=0)
    res.mu00, res.mu10, res.mu01, res.mu11 = (float(v) for v in mu)
    res.gcomp_mu00, res.gcomp_mu10, res.gcomp_mu01, res.gcomp_mu11 = (float(v) for v in m.mean(axis=0))
    res.gcomp_ddi_ate = res.gcomp_mu11 - res.gcomp_mu10 - res.gcomp_mu01 + res.gcomp_mu00

    res.ate_a = res.mu10 - res.mu00
    res.ate_b = res.mu01 - res.mu00
    res.ate_both = res.mu11 - res.mu00
    res.ddi_ate = res.mu11 - res.mu10 - res.mu01 + res.mu00

    # Influence function of the interaction contrast: mu11 - mu10 - mu01 + mu00.
    contrast = psi[:, 3] - psi[:, 1] - psi[:, 2] + psi[:, 0]
    res.ddi_ate_se = float(contrast.std(ddof=1) / np.sqrt(n))
    res.ddi_ate_lo = res.ddi_ate - 1.96 * res.ddi_ate_se
    res.ddi_ate_hi = res.ddi_ate + 1.96 * res.ddi_ate_se
    if res.ddi_ate_se > 0:
        from scipy.stats import norm
        res.ddi_ate_p = float(2 * norm.sf(abs(res.ddi_ate / res.ddi_ate_se)))

    if res.mu00 > 0:
        res.reri = res.ddi_ate / res.mu00
    if min(res.mu00, res.mu10, res.mu01, res.mu11) > 0:
        res.mult_int = float(np.log(res.mu11 * res.mu00 / (res.mu10 * res.mu01)))

    res.min_ps_11 = float(e[:, 3].min())
    res.frac_ps_11_below_clip = float((e[:, 3] <= clip * 1.001).mean())
    res.max_weight = float(w.max())

    # Sanity bound. Every mu is a probability and the contrast is a difference of differences
    # of probabilities, so mu outside [0,1] or |ddi_ate| > 1 is arithmetically impossible and
    # means the estimate has broken down — in practice because the inverse-propensity weights
    # exploded. That happens when the covariate count approaches the sample size: the
    # propensity model separates, propensities pin to the clip, and the AIPW correction term
    # swamps the plug-in. Small dose-scale subsets (n~300 against ~90 covariates) hit this and
    # produced mu00 = -0.22 with a "DDI ATE" of +2.12. Refuse to report such a row: a wide
    # confidence interval still invites interpretation, an impossible point estimate should not.
    impossible = (
        not np.all(np.isfinite(mu))
        or float(mu.min()) < -1e-9
        or float(mu.max()) > 1 + 1e-9
        or abs(res.ddi_ate) > 1.0
    )
    if impossible:
        res.note = (f"unstable: AIPW out of bounds (mu in [{mu.min():.3f}, {mu.max():.3f}], "
                    f"ddi_ate={res.ddi_ate:+.3f}, max_weight={res.max_weight:.0f}) — "
                    f"n={n:,} is too small for {x.shape[1]} covariates")
        for f in ("ddi_ate", "ddi_ate_se", "ddi_ate_lo", "ddi_ate_hi", "ddi_ate_p",
                  "ate_a", "ate_b", "ate_both", "reri", "mult_int"):
            setattr(res, f, np.nan)
        return res
    if res.n_trimmed:
        res.note = f"estimated in the overlap population ({res.n_trimmed:,} trimmed for positivity)"

    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        draws = []
        for bi in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            arm_b = arm[idx]
            if np.bincount(arm_b[obs[idx]], minlength=4).min() < max(5, min_cell // 5):
                continue
            try:
                psi_b = _aipw_arms(y[idx], arm_b, x[idx], clip, n_splits, seed + bi,
                                   r=None if r is None else r[idx], clip_r=clip_r)[0]
            except ValueError:
                continue
            draws.append(_contrast(psi_b.mean(axis=0)))
        if len(draws) >= 20:
            draws = np.asarray(draws)
            res.boot_lo, res.boot_hi = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
            res.boot_se = float(draws.std(ddof=1))
            res.n_boot = len(draws)
    return res


def overlap_pair(y, a, b, x, n_splits: int = 5, seed: int = 42, trim: float = 0.01, r=None):
    """The patients estimate_pair keeps for positivity, without estimating anything: its pass
    1 on the same inputs, so the mask is exactly the one the estimate would use."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if r is not None:
        y = np.where(np.asarray(r).astype(bool), np.nan_to_num(y), 0.0)
    keep_cols = x.var(axis=0) > 0
    if keep_cols.any():
        x = x[:, keep_cols]
    arm = np.asarray(a, dtype=int) + 2 * np.asarray(b, dtype=int)
    e_all = _crossfit(x, y, arm, n_splits=n_splits, seed=seed, propensity_only=True)[0]
    return e_all.min(axis=1) >= trim


def result_to_row(res: PairResult) -> dict:
    return asdict(res)
