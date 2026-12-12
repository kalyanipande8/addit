"""Causal estimator for the three-drug ("triple whammy") interaction.

The named interaction in AKI pharmacology is **diuretic + RAAS inhibitor + NSAID**. The
mechanism is specific: the diuretic depletes volume, the NSAID blocks afferent arteriolar
vasodilation and the RAAS inhibitor blocks efferent vasoconstriction, so both arms of
glomerular autoregulation fail together and perfusion collapses. Existing work asks whether
that combination *causes* AKI (~31% excess risk in the classic studies). This module asks the
question that literature leaves open: among patients who **already have** AKI, does the triple
combination change progression to kidney failure or to cardiovascular events?

Three binary exposures (A, B, C) give eight arms, indexed ``a + 2b + 4c``:

    0 = ---    1 = A--    2 = -B-    3 = AB-
    4 = --C    5 = A-C    6 = -BC    7 = ABC

with counterfactual risks ``mu_abc = E[Y(a, b, c)]``. Every reported quantity is a linear
contrast of those eight numbers, so each one's influence function is the matching combination
of the per-arm influence functions and its standard error follows directly:

    three_way        mu111 - mu110 - mu101 - mu011 + mu100 + mu010 + mu001 - mu000
    two_way_ab_c0    mu110 - mu100 - mu010 + mu000        A x B among C non-users
    two_way_ab_c1    mu111 - mu101 - mu011 + mu001        A x B among C users
    excess_additive  mu111 - mu100 - mu010 - mu001 + 2*mu000
    triple_vs_none   mu111 - mu000

``three_way`` is the interaction proper: how much the A-B interaction differs depending on
whether C is on board. It equals ``two_way_ab_c1 - two_way_ab_c0`` exactly, and both are
reported because that identity is a useful arithmetic check on the fit.

``excess_additive`` is the one to quote clinically. It answers "how much worse is triple
therapy than what the three drugs do individually", which is the question a prescriber is
actually asking, and unlike ``three_way`` it does not require the two-way terms to be zero.

Nuisances are cross-fitted, the estimator is multi-arm AIPW (doubly robust), and the same
positivity trimming and out-of-bounds guards as the two-drug estimator apply — with the
caveat that eight arms make common support materially harder to satisfy than four.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ddi_estimator import _fit_logistic, _fit_predict_proba

# Arm order is index = a + 2b + 4c.
ARMS3 = [(a, b, c) for c in (0, 1) for b in (0, 1) for a in (0, 1)]
ARMS3 = sorted(ARMS3, key=lambda t: t[0] + 2 * t[1] + 4 * t[2])
ARM_LABELS = ["---", "A--", "-B-", "AB-", "--C", "A-C", "-BC", "ABC"]

# Contrast vectors over (mu000, mu100, mu010, mu110, mu001, mu101, mu011, mu111).
CONTRASTS = {
    "three_way":       np.array([-1, +1, +1, -1, +1, -1, -1, +1], dtype=float),
    "two_way_ab_c0":   np.array([+1, -1, -1, +1, 0, 0, 0, 0], dtype=float),
    "two_way_ab_c1":   np.array([0, 0, 0, 0, +1, -1, -1, +1], dtype=float),
    "excess_additive": np.array([+2, -1, -1, 0, -1, 0, 0, +1], dtype=float),
    "triple_vs_none":  np.array([-1, 0, 0, 0, 0, 0, 0, +1], dtype=float),
    "ate_a":           np.array([-1, +1, 0, 0, 0, 0, 0, 0], dtype=float),
    "ate_b":           np.array([-1, 0, +1, 0, 0, 0, 0, 0], dtype=float),
    "ate_c":           np.array([-1, 0, 0, 0, +1, 0, 0, 0], dtype=float),
}


@dataclass
class TripleResult:
    groups: tuple[str, str, str] = ("", "", "")
    outcome: str = ""
    n_total: int = 0
    n_arms: list[int] = field(default_factory=lambda: [0] * 8)
    y_rate_arms: list[float] = field(default_factory=lambda: [np.nan] * 8)
    mu: list[float] = field(default_factory=lambda: [np.nan] * 8)
    estimates: dict = field(default_factory=dict)
    n_trimmed: int = 0
    frac_trimmed: float = np.nan
    n_analyzed: int = 0
    min_ps_abc: float = np.nan
    max_weight: float = np.nan
    saturated: bool = False
    note: str = ""


def _design(x, a, b, c, saturate):
    """[X, a, b, c, ab, ac, bc, abc] — fully saturated in the three treatments.

    ``saturate`` additionally adds a*X, b*X, c*X so each exposure can shift the covariate
    slopes. That triples the width, which eight thin arms usually cannot support, so the
    caller enables it only when there are enough events.
    """
    a = a.reshape(-1, 1)
    b = b.reshape(-1, 1)
    c = c.reshape(-1, 1)
    blocks = [x, a, b, c, a * b, a * c, b * c, a * b * c]
    if saturate:
        blocks += [a * x, b * x, c * x]
    return np.hstack(blocks)


def _crossfit3(x, y, arm, n_splits, seed, saturate, propensity_only=False):
    n = x.shape[0]
    e = np.full((n, 8), np.nan)
    m = np.full((n, 8), np.nan)

    counts = np.bincount(arm, minlength=8)
    k = int(max(2, min(n_splits, counts[counts > 0].min())))
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    strat = arm * 2 + y.astype(int)
    sc = np.bincount(strat)
    if (sc[sc > 0]).min() < k:
        strat = arm

    for tr, te in splitter.split(x, strat):
        e[te] = _fit_predict_proba(x[tr], arm[tr], x[te], n_classes=8, seed=seed)
        if propensity_only:
            continue
        a_tr = np.array([ARMS3[j][0] for j in arm[tr]], dtype=float)
        b_tr = np.array([ARMS3[j][1] for j in arm[tr]], dtype=float)
        c_tr = np.array([ARMS3[j][2] for j in arm[tr]], dtype=float)
        model = _fit_logistic(_design(x[tr], a_tr, b_tr, c_tr, saturate), y[tr],
                              n_classes=2, seed=seed)
        for j, (av, bv, cv) in enumerate(ARMS3):
            ones = np.ones(len(te))
            m[te, j] = model(_design(x[te], ones * av, ones * bv, ones * cv, saturate))[:, 1]
    return e, m


def _aipw3(y, arm, x, clip, n_splits, seed, saturate):
    n = y.shape[0]
    e, m = _crossfit3(x, y, arm, n_splits, seed, saturate)
    e = np.clip(e, clip, 1.0)
    e = e / e.sum(axis=1, keepdims=True)
    m = np.clip(m, 1e-6, 1 - 1e-6)
    psi = np.zeros((n, 8))
    for j in range(8):
        ind = (arm == j).astype(float)
        psi[:, j] = ind / e[:, j] * (y - m[:, j]) + m[:, j]
    return psi, e, m


def estimate_triple(
    y, a, b, c, x,
    groups=("A", "B", "C"),
    outcome: str = "",
    clip: float = 0.01,
    n_splits: int = 5,
    seed: int = 42,
    min_cell: int = 25,
    trim: float = 0.005,
    max_frac_trimmed: float = 0.40,
    saturate: bool | None = None,
) -> TripleResult:
    """Eight-arm AIPW interaction estimate for exposures (a, b, c).

    ``trim`` defaults lower than the two-drug estimator: with eight arms the per-arm
    probability of the rarest combination is intrinsically smaller, so the same 0.01 threshold
    that is reasonable for four arms would discard most of the cohort here for reasons of
    arithmetic rather than of genuine non-overlap.
    """
    y = np.asarray(y, dtype=float)
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    c = np.asarray(c).astype(int)
    x = np.asarray(x, dtype=float)
    arm = a + 2 * b + 4 * c
    n = y.shape[0]

    res = TripleResult(groups=tuple(groups), outcome=outcome, n_total=n)
    counts = np.bincount(arm, minlength=8)
    res.n_arms = [int(v) for v in counts]
    res.y_rate_arms = [float(y[arm == j].mean()) if counts[j] else np.nan for j in range(8)]

    if counts.min() < min_cell:
        thin = [ARM_LABELS[j] for j in range(8) if counts[j] < min_cell]
        res.note = (f"insufficient support: arm(s) {', '.join(thin)} below {min_cell} "
                    f"(smallest {counts.min()})")
        return res

    x = x[:, x.var(axis=0) > 0]
    if x.shape[1] == 0:
        res.note = "no usable covariates"
        return res

    # Pass 1: locate common support across all eight arms.
    e_all, _ = _crossfit3(x, y, arm, n_splits, seed, saturate=False, propensity_only=True)
    keep = e_all.min(axis=1) >= trim
    res.n_trimmed = int((~keep).sum())
    res.frac_trimmed = float(res.n_trimmed / n)
    res.min_ps_abc = float(e_all.min())

    if res.frac_trimmed > max_frac_trimmed:
        res.note = (f"no common support across 8 arms: {100 * res.frac_trimmed:.0f}% below "
                    f"{trim} (limit {100 * max_frac_trimmed:.0f}%)")
        return res

    if res.n_trimmed:
        y, arm, x = y[keep], arm[keep], x[keep]
        n = y.shape[0]
        counts = np.bincount(arm, minlength=8)
        if counts.min() < min_cell:
            res.note = (f"insufficient support after trimming (smallest arm {counts.min()})")
            return res
    res.n_analyzed = n

    n_events = int(y.sum())
    if saturate is None:
        # Treatment-by-covariate interactions cost 3 * p extra columns; only afford them when
        # events comfortably exceed the resulting width.
        saturate = n_events >= 10 * (4 * x.shape[1] + 7)
    res.saturated = bool(saturate)

    psi, e, m = _aipw3(y, arm, x, clip, n_splits, seed, saturate)
    mu = psi.mean(axis=0)
    res.mu = [float(v) for v in mu]
    res.max_weight = float(np.max([(arm == j) / e[:, j] for j in range(8)]))

    if not np.all(np.isfinite(mu)) or mu.min() < -1e-9 or mu.max() > 1 + 1e-9:
        res.note = (f"unstable: AIPW out of bounds (mu in [{mu.min():.3f}, {mu.max():.3f}], "
                    f"max_weight={res.max_weight:.0f}) — n={n:,} too small for "
                    f"{x.shape[1]} covariates across 8 arms")
        return res

    from scipy.stats import norm
    for name, w in CONTRASTS.items():
        est = float(w @ mu)
        infl = psi @ w
        se = float(infl.std(ddof=1) / np.sqrt(n))
        p = float(2 * norm.sf(abs(est / se))) if se > 0 else np.nan
        res.estimates[name] = {
            "est": est, "se": se,
            "lo": est - 1.96 * se, "hi": est + 1.96 * se, "p": p,
        }
    if res.n_trimmed:
        res.note = f"overlap population ({res.n_trimmed:,} trimmed)"
    return res


def result_to_row(res: TripleResult) -> dict:
    row = {
        "triple": " + ".join(res.groups),
        "group_a": res.groups[0], "group_b": res.groups[1], "group_c": res.groups[2],
        "outcome": res.outcome,
        "n_total": res.n_total, "n_analyzed": res.n_analyzed,
        "n_trimmed": res.n_trimmed, "frac_trimmed": res.frac_trimmed,
        "min_ps_abc": res.min_ps_abc, "max_weight": res.max_weight,
        "saturated": res.saturated, "note": res.note,
    }
    for j, lab in enumerate(ARM_LABELS):
        row[f"n_{lab}"] = res.n_arms[j]
        row[f"yrate_{lab}"] = res.y_rate_arms[j]
        row[f"mu_{lab}"] = res.mu[j]
    for name, d in res.estimates.items():
        for k, v in d.items():
            row[f"{name}_{k}"] = v
    return row
