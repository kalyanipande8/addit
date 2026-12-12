"""Validate the single-drug estimator against planted effects under confounding.

    python scripts/aki_ddi/test_single_estimator.py

Sicker patients are both more likely to be exposed and more likely to have the outcome, so a
naive comparison of event rates is biased. The check is that the estimator removes that bias.

It is judged over many simulated datasets, not one. A correct 95% interval misses the truth
about one time in twenty, so a single-seed check fails a correct estimator 5% of the time —
which is exactly what happened to the first version of this test (planted +0.050, interval
[+0.053, +0.068]). Across repeats the estimator must be unbiased and its interval must cover
the truth at close to the nominal rate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from single_estimator import estimate_single  # noqa: E402


def simulate(n, seed, effect, p=10):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    sick = x[:, 0] + 0.5 * x[:, 1]
    a = rng.binomial(1, 1 / (1 + np.exp(-(-0.8 + 0.7 * sick))))
    risk = np.clip(0.10 + 0.04 * sick + effect * a, 0.001, 0.95)
    # The planted value is not the true effect: clipping risk at 0.001 stops a negative effect
    # from fully applying to the lowest-risk patients (a planted -0.030 is really about -0.029).
    # Score against each dataset's own true average effect, computed from the same patients.
    true_ate = (np.clip(0.10 + 0.04 * sick + effect, 0.001, 0.95)
                - np.clip(0.10 + 0.04 * sick, 0.001, 0.95)).mean()
    return rng.binomial(1, risk), a, x, true_ate


def main() -> None:
    reps, n = 20, 40_000
    print(f"single-drug effect recovery: {reps} datasets x n={n:,}, confounded exposure\n")
    print(f"  {'planted':>8} {'crude':>8} {'mean est':>9} {'bias':>8} {'emp SD':>7} {'coverage':>9}")
    ok = True
    for effect in (0.05, 0.0, -0.03):
        est, crude, err, cov = [], [], [], 0
        for s in range(reps):
            y, a, x, truth = simulate(n, 1000 + s, effect)
            crude.append(y[a == 1].mean() - y[a == 0].mean())
            r = estimate_single(y, a, x, group="A", outcome="sim", seed=s)
            est.append(r.ate)
            err.append(r.ate - truth)
            cov += r.ate_lo <= truth <= r.ate_hi
        est, err = np.array(est), np.array(err)
        bias = err.mean()
        # bias must be small against the estimate's own spread; coverage ~95% (>=16/20 is the
        # lower 2% tail of Binomial(20, 0.95), so a correct method fails this ~2% of the time)
        good = abs(bias) < 3 * err.std(ddof=1) / np.sqrt(reps) and cov >= 16
        ok &= good
        print(f"  {effect:+8.3f} {np.mean(crude):+8.4f} {est.mean():+9.4f} {bias:+8.4f} "
              f"{est.std(ddof=1):7.4f} {cov:>6}/{reps}  {'OK' if good else 'FAIL'}")
    print()
    if ok:
        print("PASS — unbiased, nominal coverage, confounding removed from the crude difference.")
    else:
        print("FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
