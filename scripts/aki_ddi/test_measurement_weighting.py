"""Validate the measured-outcome (inverse-probability-of-measurement) estimators.

    python scripts/aki_ddi/test_measurement_weighting.py

Renal recovery is observed only in re-tested patients. Three simulated situations, each judged
over many datasets against that dataset's own true effect, as in test_single_estimator.py:

1. Re-testing depends on exposure and covariates only (missing at random), and the drug
   effect is larger in sicker patients. Sicker patients are re-tested more, so the measured
   subset is sicker than the cohort: the complete-case estimate describes the measured, and
   only the weighted estimate recovers the effect in everyone eligible.
2. The same for a drug pair's interaction contrast.
3. Re-testing is driven by the outcome itself among unexposed patients (missing not at
   random): the unexposed who failed to recover come back for labs. No measurement model on
   baseline information can see this, so the weighted estimate stays biased — the limitation
   the routinely-tested population exists for. In patients whose follow-up is scheduled
   rather than prompted, measurement no longer depends on the outcome and the estimate is
   unbiased.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddi_estimator import estimate_pair  # noqa: E402
from single_estimator import estimate_single  # noqa: E402


def expit(z):
    return 1 / (1 + np.exp(-z))


def sim_single(n, seed, outcome_driven=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    sick = x[:, 0] + 0.5 * x[:, 1]
    a = rng.binomial(1, expit(-0.5 + 0.6 * sick))
    base = 0.25 + 0.07 * sick
    # Heterogeneous effect for the MAR case, so who is measured changes the answer; constant
    # in the outcome-driven case, so any departure from it is bias rather than population.
    tau = 0.05 if outcome_driven else 0.04 + 0.04 * sick
    p1, p0 = np.clip(base + tau, 0.01, 0.95), np.clip(base, 0.01, 0.95)
    y = rng.binomial(1, np.where(a == 1, p1, p0))
    if not outcome_driven:
        r = rng.binomial(1, expit(-0.8 + 1.0 * a + 0.8 * sick)).astype(bool)
        return y, a, x, r, None, p1 - p0
    routine = rng.binomial(1, expit(-0.5 + 0.5 * sick)).astype(bool)
    prompted = rng.binomial(1, expit(-1.2 + 1.5 * a + 1.5 * y * (1 - a) + 0.3 * sick))
    r = np.where(routine, rng.binomial(1, 0.85, n), prompted).astype(bool)
    return y, a, x, r, routine, p1 - p0


def sim_pair(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    sick = x[:, 0] + 0.5 * x[:, 1]
    a = rng.binomial(1, expit(-0.4 + 0.5 * sick))
    b = rng.binomial(1, expit(-0.6 + 0.4 * sick + 0.3 * x[:, 2]))
    base = 0.20 + 0.06 * sick
    inter = 0.03 + 0.04 * sick

    def mu(av, bv):
        return np.clip(base + 0.03 * av + 0.02 * bv + inter * av * bv, 0.01, 0.95)

    y = rng.binomial(1, mu(a, b))
    r = rng.binomial(1, expit(-0.8 + 0.6 * a + 0.6 * b + 0.8 * sick)).astype(bool)
    return y, a, b, x, r, mu(1, 1) - mu(1, 0) - mu(0, 1) + mu(0, 0)


def summarize(name, est, lo, hi, truth):
    est, lo, hi, truth = map(np.asarray, (est, lo, hi, truth))
    bias = float((est - truth).mean())
    cover = float(((lo <= truth) & (truth <= hi)).mean())
    print(f"  {name:44s} mean bias {bias:+.4f}   coverage {100 * cover:3.0f}%")
    return bias, cover


def main() -> None:
    failures = []

    print("1. single drug, re-testing depends on exposure + covariates (MAR), effect varies")
    ipw, cc = [], []
    for seed in range(20):
        y, a, x, r, _, te = sim_single(30_000, seed)
        w = estimate_single(y, a, x, r=r)
        c = estimate_single(y[r], a[r], x[r])
        ipw.append((w.ate, w.ate_lo, w.ate_hi, te.mean()))
        cc.append((c.ate, te[r].mean(), te.mean()))
    bias, cover = summarize("weighted vs effect in everyone", *zip(*ipw))
    cc_est, cc_truth, all_truth = (np.asarray(v) for v in zip(*cc))
    print(f"  {'complete case vs effect in everyone':44s} mean bias {(cc_est - all_truth).mean():+.4f}"
          f"   (vs effect in the measured: {(cc_est - cc_truth).mean():+.4f})")
    if abs(bias) > 0.003 or cover < 0.85:
        failures.append("weighted single-drug estimate is biased or under-covers under MAR")
    if abs((cc_est - all_truth).mean()) < 0.004:
        failures.append("simulation too weak: complete case should miss the population effect")

    print("2. drug pair interaction, MAR re-testing, interaction varies")
    rows = []
    for seed in range(12):
        y, a, b, x, r, te = sim_pair(40_000, 100 + seed)
        res = estimate_pair(y, a, b, x, group_a="A", group_b="B", outcome="sim", r=r)
        rows.append((res.ddi_ate, res.ddi_ate_lo, res.ddi_ate_hi, te.mean()))
    bias, cover = summarize("weighted DDI vs interaction in everyone", *zip(*rows))
    if abs(bias) > 0.006 or cover < 0.75:
        failures.append("weighted pair estimate is biased or under-covers under MAR")

    print("3. single drug, unexposed re-tested BECAUSE they did not recover (MNAR), effect +0.05")
    ipw, routine_rows = [], []
    for seed in range(20):
        y, a, x, r, routine, te = sim_single(30_000, 200 + seed, outcome_driven=True)
        w = estimate_single(y, a, x, r=r)
        k = routine
        rt = estimate_single(y[k], a[k], x[k], r=r[k])
        ipw.append((w.ate, w.ate_lo, w.ate_hi, te.mean()))
        routine_rows.append((rt.ate, rt.ate_lo, rt.ate_hi, te[k].mean()))
    bias_w, _ = summarize("weighted, everyone (cannot see the cause)", *zip(*ipw))
    bias_r, cover_r = summarize("weighted, routinely tested only", *zip(*routine_rows))
    if abs(bias_w) < 0.01:
        failures.append("simulation too weak: outcome-driven re-testing should bias the weighted estimate")
    if abs(bias_r) > 0.006 or cover_r < 0.80:
        failures.append("routinely-tested estimate is biased")

    print()
    if failures:
        print("FAIL —", "; ".join(failures))
        sys.exit(1)
    print("PASS — weighting recovers the population effect when re-testing depends on baseline "
          "information;\n       outcome-driven re-testing defeats it, and the routinely-tested "
          "population does not suffer from it.")


if __name__ == "__main__":
    main()
