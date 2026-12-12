"""Planted-effect certification for the DDI estimator.

Simulates confounded two-drug data with a *known* interaction contrast and checks that the
estimator recovers it. This mirrors the planted-effect benchmark the dialysis paper runs
before trusting any real effect estimate: an estimator that cannot recover a known answer
on synthetic data should not be believed on the cohort.

A single simulated run says nothing — the sampling sd of the interaction contrast is around
0.013 at n=20k, so a lone run can land 2 sd from the truth by chance. Each scenario is
therefore repeated over many seeds and judged on **bias** (mean error, with its Monte-Carlo
standard error) and **coverage** (how often the 95% interval contains the truth).

    python scripts/aki_ddi/test_planted_interaction.py --n_seeds 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddi_estimator import estimate_pair  # noqa: E402


def simulate(n=20000, true_interaction=0.03, seed=0, confounding=1.2, effect_mod=0.05):
    """Both drugs are prescribed in response to severity, and severity also drives the outcome.

    ``effect_mod`` is what makes the scenario a real test. A confounder that shifts risk
    *additively* cancels out of the four-way interaction contrast, so the unadjusted contrast
    would be unbiased no matter how strong the confounding — nothing for an estimator to fix.
    The additive interaction contrast is only confounded when the confounder **modifies the
    drug effects themselves**, which is what ``effect_mod`` introduces: sicker patients get
    both a larger drug effect and a higher chance of exposure.

    The structural model is linear on the risk-difference scale, so the target interaction
    contrast is exactly ``true_interaction``.
    """
    rng = np.random.default_rng(seed)
    p = 8
    x = rng.normal(size=(n, p))
    severity = x[:, 0] + 0.5 * x[:, 1]
    sev_n = (severity - severity.mean()) / severity.std()

    logit_a = -1.0 + confounding * severity + 0.3 * x[:, 2]
    logit_b = -1.2 + confounding * severity + 0.3 * x[:, 3]
    a = rng.binomial(1, 1 / (1 + np.exp(-logit_a)))
    b = rng.binomial(1, 1 / (1 + np.exp(-logit_b)))

    base = np.clip(0.05 + 0.03 * sev_n, 0.005, 0.6)
    effect_a, effect_b = 0.02, 0.015

    def risk_at(av, bv):
        eff_a = effect_a + effect_mod * sev_n
        eff_b = effect_b + effect_mod * sev_n
        return np.clip(base + eff_a * av + eff_b * bv + true_interaction * av * bv,
                       1e-4, 1 - 1e-4)

    y = rng.binomial(1, risk_at(a, b))
    truth = float(risk_at(1, 1).mean() - risk_at(1, 0).mean()
                  - risk_at(0, 1).mean() + risk_at(0, 0).mean())
    return y, a, b, x, truth


def naive_contrast(y, a, b):
    """Unadjusted four-cell contrast — what you get with no causal adjustment at all."""
    def cell(av, bv):
        m = (a == av) & (b == bv)
        return y[m].mean() if m.sum() else np.nan
    return cell(1, 1) - cell(1, 0) - cell(0, 1) + cell(0, 0)


# (label, planted interaction, confounding strength, effect modification)
SCENARIOS = [
    ("null, unconfounded",      0.00, 0.0, 0.00),
    ("null, additive conf.",    0.00, 1.2, 0.00),
    ("null, effect-mod conf.",  0.00, 1.2, 0.05),
    ("synergy, unconfounded",   0.02, 0.0, 0.00),
    ("synergy, effect-mod conf.", 0.02, 1.2, 0.05),
    ("antagonism, effect-mod conf.", -0.03, 1.2, 0.05),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_seeds", type=int, default=40)
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()

    print(f"{args.n_seeds} seeds per scenario, n={args.n:,} patients each\n")
    print(f"{'scenario':26s} {'truth':>7} {'naive bias':>12} {'DDI bias':>18} {'coverage':>10}")
    print("-" * 80)

    failures = []
    for label, planted, conf, emod in SCENARIOS:
        naive_errs, errs, covered = [], [], 0
        truth = np.nan
        for s in range(args.n_seeds):
            y, a, b, x, truth = simulate(n=args.n, true_interaction=planted,
                                         seed=10_000 + s, confounding=conf, effect_mod=emod)
            naive_errs.append(naive_contrast(y, a, b) - truth)
            r = estimate_pair(y, a, b, x, group_a="A", group_b="B", outcome="sim", seed=s)
            errs.append(r.ddi_ate - truth)
            covered += bool(r.ddi_ate_lo <= truth <= r.ddi_ate_hi)

        errs = np.asarray(errs)
        naive_errs = np.asarray(naive_errs)
        mcse = errs.std(ddof=1) / np.sqrt(args.n_seeds)
        cov_pct = 100 * covered / args.n_seeds
        print(f"{label:26s} {truth:+7.4f} {naive_errs.mean():+12.4f} "
              f"{errs.mean():+9.4f} +/-{mcse:.4f} {cov_pct:9.0f}%")

        # Where there is confounding to remove (effect modification), adjustment must beat the
        # unadjusted contrast. Everywhere, the estimate must be close to the truth and the
        # interval must cover at a reasonable rate.
        if emod > 0 and abs(errs.mean()) > abs(naive_errs.mean()) + 2 * mcse:
            failures.append(f"{label}: adjusted bias is worse than unadjusted")
        if abs(errs.mean()) > 0.01:
            failures.append(f"{label}: bias {errs.mean():+.4f} exceeds 0.01")
        if cov_pct < 85:
            failures.append(f"{label}: coverage {cov_pct:.0f}% is below 85%")

    print("-" * 80)
    if failures:
        for f in failures:
            print(f"FAIL  {f}")
        raise SystemExit(1)
    print("PASS — bias is reduced versus the unadjusted contrast and intervals cover at >=85%.")
    print("\nNote: under strong confounding the interaction contrast retains a small positive")
    print("bias (logistic outcome model versus a risk-difference truth), and the")
    print("influence-function interval is mildly anti-conservative. Report bootstrap")
    print("intervals (--bootstrap) for any pair presented as a finding.")


if __name__ == "__main__":
    main()
