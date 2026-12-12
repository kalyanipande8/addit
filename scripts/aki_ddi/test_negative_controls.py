"""Check the negative-control path: extraction, labelling, joining, and a null estimate.

    python scripts/aki_ddi/test_pipeline_end_to_end.py      # builds the synthetic cohort
    python scripts/aki_ddi/test_negative_controls.py

Writes a miniature raw diagnosis.csv for the synthetic cohort in which negative-control codes
are assigned at random — independent of every drug — some before the AKI (must count as
prevalent), some in the outcome window (incident), some after it (ignored). It then runs the
real extraction job, build_negative_controls.py, and run_single_drug.py --extra_outcomes, and
checks the labels exactly and that NSAID and RAAS show no effect on an outcome nothing causes.

The null check allows |z| < 3.5 rather than requiring the 95% interval to cover zero: on one
random draw a correct interval misses one time in twenty per drug, which made the first version
of this check fail on a fluke (z = 2.9; over 60 draws the estimator's coverage was exactly 0.95).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E2E = Path("/tmp/aki_ddi_e2e")
PY = sys.executable


def run(cmd: list) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {cmd[1]}")


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def main() -> None:
    if not (E2E / "cohort.parquet").exists():
        raise SystemExit("run test_pipeline_end_to_end.py first")
    cohort = pd.read_parquet(E2E / "cohort.parquet")
    rng = np.random.default_rng(7)
    n = len(cohort)
    pid, idx = cohort["patient_id"].to_numpy(), cohort["index_day"].to_numpy()
    # Per patient: 0 none, 1 prevalent (before index), 2 incident (day 200), 3 too late (day 900)
    kind = rng.choice(4, size=n, p=[0.80, 0.05, 0.10, 0.05])
    offset = np.select([kind == 1, kind == 2, kind == 3], [-30, 200, 900], 0)
    has = kind > 0
    day = pd.to_datetime(idx[has] + offset[has], unit="D").strftime("%Y%m%d")
    raw = pd.DataFrame({"patient_id": pid[has], "code_system": "ICD-10-CM", "code": "L82.1", "date": day})
    # noise the extraction must drop
    raw = pd.concat([raw, pd.DataFrame({"patient_id": pid[:500], "code_system": "ICD-10-CM",
                                        "code": "E11.9", "date": "20200101"})])

    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "raw").mkdir()
        raw.to_csv(tmp / "raw" / "diagnosis.csv", index=False)
        run([PY, HERE / "extract_raw_subsets.py", "--raw_dir", tmp / "raw", "--cache", tmp / "cache",
             "--only", "negative_controls"])
        cached = pd.concat(pd.read_parquet(p) for p in (tmp / "cache/events_nc").glob("part_*.parquet"))
        check(len(cached) == int(has.sum()) and cached["code"].eq("L821").all(),
              "extraction keeps only the negative-control rows", failures)

        nc = tmp / "nc.parquet"
        run([PY, HERE / "build_negative_controls.py", "--cache", tmp / "cache",
             "--cohort", E2E / "cohort.parquet", "--out", nc])
        lab = pd.read_parquet(nc).set_index("patient_id").loc[pid]
        at, y = lab["atrisk_nc_seborrheic_keratosis"].to_numpy(), lab["y_nc_seborrheic_keratosis"].to_numpy()
        check(bool((~at == (kind == 1)).all()), "prevalent codes exclude the patient from the at-risk set", failures)
        check(bool(((y == 1) == (kind == 2)).all()), "only codes inside days 90-820 count as events", failures)

        out = tmp / "single_nc.csv"
        run([PY, HERE / "run_single_drug.py", "--cohort", E2E / "cohort.parquet", "--extra_outcomes", nc,
             "--drugs", "NSAID", "RAAS", "--outcomes", "nc_seborrheic_keratosis", "--out", out])
        res = pd.read_csv(out).set_index("group")
        for g in ("NSAID", "RAAS"):
            r = res.loc[g]
            z = r["ate"] / r["ate_se"]
            check(abs(z) < 3.5, f"{g} shows no effect on a random outcome: {r['ate']:+.4f} "
                                f"[{r['ate_lo']:+.4f}, {r['ate_hi']:+.4f}], z = {z:+.1f}", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
