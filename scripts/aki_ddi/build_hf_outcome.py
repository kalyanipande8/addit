"""Heart failure as an outcome, written beside the cohort rather than into it.

    python scripts/aki_ddi/build_hf_outcome.py

The cohort already labels heart failure (build_aki_cohort.py, ``cvd_heart_failure``): a first
I50 / 428 diagnosis in the outcome window, days 90-820 after the AKI, the same long-term window
as kidney failure, with anyone coded on or before the end of blanking excluded as prevalent.
I50 is re-coded at almost every encounter once a patient has it, so only patients free of it
through day 90 are at risk, which makes the outcome *new* heart failure.

This script renames that label to ``hf`` and adds the two competing-risk views kidney failure
has (build_aki_cohort.add_competing_views), so the three can be read together:

    hf             cumulative-incidence view (patients who die HF-free stay in, without the event)
    hf_cs          cause-specific view (patients who die HF-free leave the at-risk set)
    hf_or_death    composite

The result goes to its own file, aki_ddi_hf_outcomes.parquet (patient_id plus y_/atrisk_/day_
columns), so the cohort that running jobs read is never rewritten. The analysis scripts join it
with --extra_outcomes (tx_targets.sh extra_files adds it once it exists), and the transformer's
``heart_failure`` outcome group estimates all three. ``hf`` rather than ``heart_failure`` keeps the
outcome apart from the heart-failure *population* that MRA targets are restricted to; those
targets have no one at risk of new heart failure and come out as insufficient support.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_aki_cohort import OUT_DIR, _log, add_competing_views  # noqa: E402

SOURCE = "cvd_heart_failure"
NAME = "hf"


def build(cohort: pd.DataFrame) -> pd.DataFrame:
    need = [f"y_{SOURCE}", f"atrisk_{SOURCE}", f"day_{SOURCE}", "y_death"]
    missing = [c for c in need if c not in cohort.columns]
    if missing:
        raise SystemExit(f"cohort lacks {missing} — rebuild it with build_aki_cohort.py")
    out = pd.DataFrame({
        "patient_id": cohort["patient_id"],
        f"y_{NAME}": cohort[f"y_{SOURCE}"].astype(int),
        f"atrisk_{NAME}": cohort[f"atrisk_{SOURCE}"].astype(bool),
        f"day_{NAME}": cohort[f"day_{SOURCE}"],
        "y_death": cohort["y_death"].astype(int),
    })
    n_at = int(out[f"atrisk_{NAME}"].sum())
    n_y = int(out.loc[out[f"atrisk_{NAME}"], f"y_{NAME}"].sum())
    _log(f"  {NAME}: {n_at:,} at risk, {n_y:,} events ({100 * n_y / max(n_at, 1):.2f}%), "
         f"{len(out) - n_at:,} excluded as prevalent (heart failure by day 90)")
    out = add_competing_views(out, NAME)
    return out.drop(columns="y_death")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "aki_ddi_hf_outcomes.parquet")
    args = ap.parse_args()
    cols = ["patient_id", f"y_{SOURCE}", f"atrisk_{SOURCE}", f"day_{SOURCE}", "y_death"]
    try:
        cohort = pd.read_parquet(args.cohort, columns=cols)
    except (KeyError, ValueError) as e:   # pyarrow names the missing column
        raise SystemExit(f"cohort lacks a heart-failure or death column ({e}) — rebuild it "
                         f"with build_aki_cohort.py")
    _log(f"{len(cohort):,} cohort patients")
    out = build(cohort)
    out.to_parquet(args.out, index=False)
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
