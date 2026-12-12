"""Validate the eight-arm estimator against a planted three-way interaction.

The three-way contrast is a difference of eight numbers, so it is far more fragile than the
pairwise one: sign errors in the contrast vector, a mis-ordered arm index, or an outcome model
that is not saturated in the treatments all produce plausible-looking output. This plants a
known ``three_way`` effect on simulated data with confounding and checks it comes back — and,
just as importantly, that a dataset with strong *two-way* interactions but no three-way term
returns three_way ≈ 0. Without that second case a estimator that simply picked up any
interaction would pass.

    python scripts/aki_ddi/test_triple_estimator.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triple_estimator import estimate_triple  # noqa: E402


def simulate(n, seed, three_way, two_way_ab=0.0, p=12):
    """Confounded three-exposure data with a known three-way interaction on the risk scale."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    sick = x[:, 0] + 0.5 * x[:, 1]          # drives both prescribing and outcome

    a = rng.binomial(1, 1 / (1 + np.exp(-(-0.6 + 0.5 * sick))))
    b = rng.binomial(1, 1 / (1 + np.exp(-(-0.4 + 0.6 * sick))))
    c = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 0.4 * sick + 0.3 * b))))

    risk = (0.10
            + 0.02 * a + 0.02 * b + 0.02 * c
            + two_way_ab * a * b
            + three_way * a * b * c
            + 0.03 * sick)
    risk = np.clip(risk, 0.001, 0.95)
    y = rng.binomial(1, risk)
    return y, a, b, c, x


def check(label, planted, **kw):
    y, a, b, c, x = simulate(**kw)
    res = estimate_triple(y, a, b, c, x, groups=("A", "B", "C"), outcome="sim",
                          min_cell=25, trim=0.005, seed=0)
    if not res.estimates:
        print(f"  {label:34s} NOT ESTIMATED — {res.note}")
        return False
    d = res.estimates["three_way"]
    covered = d["lo"] <= planted <= d["hi"]
    ident = abs((res.estimates["two_way_ab_c1"]["est"]
                 - res.estimates["two_way_ab_c0"]["est"]) - d["est"])
    print(f"  {label:34s} planted {planted:+.3f}  est {d['est']:+.4f} "
          f"[{d['lo']:+.4f}, {d['hi']:+.4f}]  p={d['p']:.3g}  "
          f"{'OK' if covered else 'MISS'}  (identity residual {ident:.2e})")
    return covered and ident < 1e-9


def main() -> None:
    print("three-way interaction recovery (n=30,000):\n")
    ok = []
    ok.append(check("planted three-way +0.06", 0.06, n=30000, seed=1, three_way=0.06))
    ok.append(check("planted three-way  0.00", 0.00, n=30000, seed=2, three_way=0.0))
    # The discriminating case: a real A x B interaction but no three-way term.
    ok.append(check("two-way only (+0.05 AB), 3w=0", 0.00,
                    n=30000, seed=3, three_way=0.0, two_way_ab=0.05))
    ok.append(check("planted three-way -0.05", -0.05, n=30000, seed=4, three_way=-0.05))

    print()
    if all(ok):
        print("PASS — three-way effects recovered, and a two-way-only design stayed null.")
    else:
        print("FAIL — see rows marked MISS above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
