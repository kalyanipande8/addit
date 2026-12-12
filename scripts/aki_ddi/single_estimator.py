"""Causal effect of a single drug class: exposed versus not exposed.

    ate = mu1 - mu0,   mu_a = E[ Y(a) ]

The pairwise estimator already reports ``ate_a`` = mu10 - mu00, but that is "A alone versus
neither A nor B" — a contrast conditional on the partner drug being absent. The question a
single-drug analysis answers is different: what does A do, across whatever else the patient is
taking? That is this module. Other drug classes enter as covariates rather than as arms.

The machinery matches the two- and three-drug estimators so results are comparable:
cross-fitted nuisances, doubly-robust AIPW, influence-function standard errors, positivity
trimming to the overlap population, and refusal of any estimate whose counterfactual risks
leave [0, 1].

**Outcomes observed for only some patients** (renal recovery needs a follow-up creatinine) are
handled by passing ``r``, the measured indicator. The effect is then estimated over everyone
in ``y``, measured or not, under the assumption that being measured depends only on exposure
and covariates (missing at random):

    psi_a = m_a(X) + 1{A=a} R / (e_a(X) pi_a(X)) * (Y - m_a(X))

where pi_a(X) = P(R=1 | A=a, X) is a third cross-fitted model and m_a is fitted on measured
patients only. Restricting to the measured instead (the complete case) estimates the effect
among patients who happened to be re-tested, which is a different and selected population.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ddi_estimator import _fit_logistic


@dataclass
class SingleResult:
    group: str = ""
    outcome: str = ""
    n_total: int = 0
    n_treated: int = 0
    n_control: int = 0
    y_rate_treated: float = np.nan
    y_rate_control: float = np.nan
    mu1: float = np.nan
    mu0: float = np.nan
    ate: float = np.nan
    ate_se: float = np.nan
    ate_lo: float = np.nan
    ate_hi: float = np.nan
    ate_p: float = np.nan
    rr: float = np.nan
    gcomp_ate: float = np.nan
    n_trimmed: int = 0
    frac_trimmed: float = np.nan
    n_analyzed: int = 0
    max_weight: float = np.nan
    n_measured: int = 0            # outcome observed; equals n_total unless r is given
    # Share of each arm whose outcome was measured. A large gap is differential ascertainment.
    frac_measured_treated: float = np.nan
    frac_measured_control: float = np.nan
    frac_pi_clipped: float = np.nan
    note: str = ""


def _design(x, a):
    """[X, a, a*X]: lets the covariate effects differ between exposed and unexposed."""
    a = a.reshape(-1, 1)
    return np.hstack([x, a, a * x])


def _crossfit(x, y, a, n_splits, seed, propensity_only=False, r=None):
    """Cross-fitted propensity e, outcome predictions m1/m0, and — when ``r`` is given — the
    probability of the outcome being measured under each exposure, p1/p0 (else None)."""
    n = x.shape[0]
    e = np.full(n, np.nan)
    m1 = np.full(n, np.nan)
    m0 = np.full(n, np.nan)
    p1 = p0 = None
    if r is not None:
        p1, p0 = np.full(n, np.nan), np.full(n, np.nan)

    # Unmeasured patients get their own stratum so every fold has a fair share of them.
    strat = a * 2 + y.astype(int) if r is None else a * 3 + np.where(r, y.astype(int), 2)
    counts = np.bincount(strat)
    k = int(max(2, min(n_splits, counts[counts > 0].min())))
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    for tr, te in splitter.split(x, strat):
        e[te] = _fit_logistic(x[tr], a[tr], n_classes=2, seed=seed)(x[te])[:, 1]
        if propensity_only:
            continue
        fit = tr if r is None else tr[r[tr]]
        model = _fit_logistic(_design(x[fit], a[fit].astype(float)), y[fit], n_classes=2, seed=seed)
        ones, zeros = np.ones(len(te)), np.zeros(len(te))
        m1[te] = model(_design(x[te], ones))[:, 1]
        m0[te] = model(_design(x[te], zeros))[:, 1]
        if r is not None:
            meas = _fit_logistic(_design(x[tr], a[tr].astype(float)), r[tr].astype(int),
                                 n_classes=2, seed=seed)
            p1[te] = meas(_design(x[te], ones))[:, 1]
            p0[te] = meas(_design(x[te], zeros))[:, 1]
    return e, m1, m0, p1, p0


def estimate_single(
    y, a, x,
    group: str = "",
    outcome: str = "",
    clip: float = 0.01,
    n_splits: int = 5,
    seed: int = 42,
    min_cell: int = 25,
    trim: float = 0.01,
    max_frac_trimmed: float = 0.40,
    r=None,
    clip_r: float = 0.05,
    population=None,
    keep_nuisance: bool = False,
) -> SingleResult:
    """``r`` (bool per patient) marks whose outcome was measured; ``y`` is ignored where it is
    False. ``clip_r`` floors the measurement probability, capping that weight at 1/clip_r.

    ``population`` (bool per patient) replaces the estimator's own overlap trimming with a
    population chosen elsewhere, e.g. the patients both this and the transformer estimator
    keep (compare_same_population.py). The nuisance models are still fitted here.

    ``keep_nuisance`` attaches the cross-fitted propensities and outcome predictions of the
    analysed patients as ``res.nuisance`` (not a dataclass field, so never in result rows),
    for scoring how well each nuisance model predicts (nuisance_metrics.py)."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(a).astype(int)
    x = np.asarray(x, dtype=float)
    n = y.shape[0]
    if r is not None:
        r = np.asarray(r).astype(bool)
        y = np.where(r, np.nan_to_num(y), 0.0)
    obs = np.ones(n, dtype=bool) if r is None else r

    res = SingleResult(group=group, outcome=outcome, n_total=n,
                       n_treated=int(a.sum()), n_control=int((1 - a).sum()),
                       n_measured=int(obs.sum()))
    if r is not None and 0 < res.n_treated < n:
        res.frac_measured_treated = float(obs[a == 1].mean())
        res.frac_measured_control = float(obs[a == 0].mean())
    if (obs & (a == 1)).any():
        res.y_rate_treated = float(y[obs & (a == 1)].mean())
    if (obs & (a == 0)).any():
        res.y_rate_control = float(y[obs & (a == 0)].mean())

    # Both arms need enough measured people AND enough events to fit an outcome model on.
    nm_t, nm_c = int((obs & (a == 1)).sum()), int((obs & (a == 0)).sum())
    ev_t, ev_c = int(y[a == 1].sum()), int(y[a == 0].sum())
    if min(nm_t, nm_c) < min_cell or min(ev_t, ev_c) < 5:
        res.note = (f"insufficient support (treated {res.n_treated}, control {res.n_control}, "
                    + (f"measured {nm_t}/{nm_c}, " if r is not None else "")
                    + f"events {ev_t}/{ev_c})")
        return res

    x = x[:, x.var(axis=0) > 0]
    if x.shape[1] == 0:
        res.note = "no usable covariates"
        return res

    # Pass 1: propensities on everyone, only to find the overlap population.
    if population is None:
        e_all = _crossfit(x, y, a, n_splits, seed, propensity_only=True)[0]
        keep = (e_all >= trim) & (e_all <= 1 - trim)
    else:
        keep = np.asarray(population, dtype=bool)
    res.n_trimmed = int((~keep).sum())
    res.frac_trimmed = float(res.n_trimmed / n)
    if res.frac_trimmed > max_frac_trimmed:
        res.note = (f"no common support: {100 * res.frac_trimmed:.0f}% of patients have "
                    f"propensity outside [{trim}, {1 - trim}] (limit {100 * max_frac_trimmed:.0f}%)")
        return res
    if res.n_trimmed:
        y, a, x = y[keep], a[keep], x[keep]
        if r is not None:
            r = r[keep]
        n = y.shape[0]
        # Re-check support after trimming, as estimate_pair and the transformer do (added 2026-11-27).
        obs_k = np.ones(n, bool) if r is None else r.astype(bool)
        meas = [int((obs_k & (a == v)).sum()) for v in (1, 0)]
        evs = [float(y[obs_k & (a == v)].sum()) for v in (1, 0)]
        if min(meas) < min_cell or min(evs) < 5:
            res.note = (f"insufficient support after trimming for positivity "
                        f"(n_trimmed={res.n_trimmed}, measured per arm {meas}, events {evs})")
            return res
    res.n_analyzed = n

    # Pass 2: estimate inside the overlap population.
    e, m1, m0, p1, p0 = _crossfit(x, y, a, n_splits, seed, r=r)
    if keep_nuisance:
        res.nuisance = {"y": y.copy(), "arm": a.copy(), "r": None if r is None else r.copy(),
                        "e": np.column_stack([1 - e, e]), "q": np.column_stack([m0, m1])}
    e = np.clip(e, clip, 1 - clip)
    m1 = np.clip(m1, 1e-6, 1 - 1e-6)
    m0 = np.clip(m0, 1e-6, 1 - 1e-6)

    if r is None:
        w1, w0 = a / e, (1 - a) / (1 - e)
    else:
        res.frac_pi_clipped = float((np.where(a == 1, p1, p0) < clip_r).mean())
        p1, p0 = np.clip(p1, clip_r, 1.0), np.clip(p0, clip_r, 1.0)
        w1, w0 = a * r / (e * p1), (1 - a) * r / ((1 - e) * p0)
    psi1 = w1 * (y - m1) + m1
    psi0 = w0 * (y - m0) + m0
    mu1, mu0 = float(psi1.mean()), float(psi0.mean())
    res.max_weight = float(max(w1.max(), w0.max()))

    # A counterfactual risk outside [0, 1] means the weights have broken the estimate.
    if not (np.isfinite(mu1) and np.isfinite(mu0)) or min(mu1, mu0) < -1e-9 or max(mu1, mu0) > 1 + 1e-9:
        res.note = (f"unstable: AIPW out of bounds (mu1={mu1:.3f}, mu0={mu0:.3f}, "
                    f"max_weight={res.max_weight:.0f})")
        return res

    res.mu1, res.mu0 = mu1, mu0
    res.ate = mu1 - mu0
    res.gcomp_ate = float((m1 - m0).mean())
    infl = psi1 - psi0
    res.ate_se = float(infl.std(ddof=1) / np.sqrt(n))
    res.ate_lo = res.ate - 1.96 * res.ate_se
    res.ate_hi = res.ate + 1.96 * res.ate_se
    if res.ate_se > 0:
        from scipy.stats import norm
        res.ate_p = float(2 * norm.sf(abs(res.ate / res.ate_se)))
    if mu0 > 0:
        res.rr = mu1 / mu0
    if res.n_trimmed:
        res.note = f"overlap population ({res.n_trimmed:,} trimmed)"
    return res


def overlap_single(y, a, x, n_splits: int = 5, seed: int = 42, trim: float = 0.01, r=None):
    """The patients estimate_single keeps for positivity, without estimating anything: its
    pass 1 on the same inputs, so the mask is exactly the one the estimate would use."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(a).astype(int)
    x = np.asarray(x, dtype=float)
    if r is not None:
        y = np.where(np.asarray(r).astype(bool), np.nan_to_num(y), 0.0)
    x = x[:, x.var(axis=0) > 0]
    e_all = _crossfit(x, y, a, n_splits, seed, propensity_only=True)[0]
    return (e_all >= trim) & (e_all <= 1 - trim)


def result_to_row(res: SingleResult) -> dict:
    return asdict(res)
