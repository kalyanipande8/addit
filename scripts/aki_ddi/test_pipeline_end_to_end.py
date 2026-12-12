"""End-to-end pipeline test on a synthetic cache with a planted interaction.

Runs the real cohort builder and the real analysis driver over generated data in which
NSAID x RAAS carries a known +0.05 interaction on kidney failure and nothing else carries
any. Checks that the planted effect comes back and that the null pairs stay null.

This is a regression test for a bug that the estimator's own unit test could not catch:
drug classes overlap (RAAS = ACEI + ARB, DIURETIC = LOOP + THIAZIDE + K_SPARING), and
leaving a component in the covariate set while its composite is the treatment conditions on
a proxy for the treatment itself. That halved the planted effect and produced a p=1e-13
interaction for a pair with no interaction at all.

    python scripts/aki_ddi/test_pipeline_end_to_end.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
WORK = Path("/tmp/aki_ddi_e2e")

PLANTED_PAIR = ("NSAID", "RAAS")
PLANTED_VALUE = 0.05
NULL_PAIRS = [("NSAID", "DIURETIC"), ("NSAID", "PPI"), ("RAAS", "STATIN")]


def run(cmd: list[str]) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-4000:])
        print(res.stderr[-4000:])
        raise SystemExit(f"command failed: {cmd[1]}")


def main() -> None:
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)

    run([PY, HERE / "make_synthetic_cache.py", "--cache", WORK, "--n", "40000"])
    run([PY, HERE / "build_aki_cohort.py", "--cache", WORK, "--out", WORK / "cohort.parquet"])
    pairs = [f"{a}:{b}" for a, b in [PLANTED_PAIR] + NULL_PAIRS]
    run([PY, HERE / "run_ddi_analysis.py", "--cohort", WORK / "cohort.parquet",
         "--out", WORK / "ate.csv", "--pairs", *pairs,
         "--outcomes", "kidney_failure"])   # the only outcome the planted effect lives on

    df = pd.read_csv(WORK / "ate.csv")
    kf = df[df["outcome"] == "kidney_failure"].set_index(["group_a", "group_b"])

    print(f"\n{'pair':26s} {'expected':>10s} {'estimated':>11s} {'95% CI':>22s} {'p':>10s}")
    print("-" * 84)
    failures = []

    row = kf.loc[PLANTED_PAIR]
    print(f"{'+'.join(PLANTED_PAIR):26s} {PLANTED_VALUE:+10.4f} {row['ddi_ate']:+11.4f} "
          f"[{row['ddi_ate_lo']:+.4f}, {row['ddi_ate_hi']:+.4f}] {row['ddi_ate_p']:10.2g}")
    if not (row["ddi_ate_lo"] <= PLANTED_VALUE <= row["ddi_ate_hi"]):
        failures.append(f"planted {PLANTED_VALUE:+.4f} outside the CI for {PLANTED_PAIR}")
    if row["ddi_ate_p"] > 0.01:
        failures.append(f"planted interaction not detected for {PLANTED_PAIR} (p={row['ddi_ate_p']:.3g})")

    for pair in NULL_PAIRS:
        if pair not in kf.index:
            continue
        row = kf.loc[pair]
        print(f"{'+'.join(pair):26s} {0.0:+10.4f} {row['ddi_ate']:+11.4f} "
              f"[{row['ddi_ate_lo']:+.4f}, {row['ddi_ate_hi']:+.4f}] {row['ddi_ate_p']:10.2g}")
        if row["ddi_ate_p"] < 0.01:
            failures.append(f"false positive for {pair} (p={row['ddi_ate_p']:.3g}) — "
                            f"check the covariate overlap exclusion")

    print("-" * 84)
    if failures:
        for f in failures:
            print(f"FAIL  {f}")
        raise SystemExit(1)
    print("PASS — planted interaction recovered, null pairs stayed null.")


if __name__ == "__main__":
    main()
