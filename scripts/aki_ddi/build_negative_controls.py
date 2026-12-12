"""Negative-control outcomes for the AKI cohort, written beside it rather than into it.

    python scripts/aki_ddi/extract_raw_subsets.py --only negative_controls   # scan diagnosis.csv
    python scripts/aki_ddi/build_negative_controls.py

    # the common negative controls (codes.NEGATIVE_CONTROL_COMMON_PREFIXES), their own file:
    python scripts/aki_ddi/extract_raw_subsets.py --only negative_controls_common
    python scripts/aki_ddi/build_negative_controls.py --set common

Labels each outcome in codes.NEGATIVE_CONTROL_PREFIXES exactly as the cohort labels kidney
failure (build_aki_cohort.label_outcome): incident in the outcome window, days 90-820 after the
AKI, with anyone coded before the end of blanking excluded as prevalent. The result goes to its
own file, aki_ddi_negative_controls.parquet (patient_id plus y_/atrisk_/day_ columns), so the
cohort that running jobs read is never rewritten; the analysis scripts join it with
--extra_outcomes.

``--set common`` labels the commoner negative controls the same way, plus ``nc_any``, a first
code from any negative-control list, original three included. They go to
aki_ddi_negative_controls_common.parquet, so the original file is never rewritten either.

Every studied drug should show no effect on these outcomes. An estimate that does not is a
direct measurement of the confounding left after adjustment.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codes as C  # noqa: E402
from build_aki_cohort import (BLANKING_DAYS, DEFAULT_CACHE, OUT_DIR, TOTAL_DAYS,  # noqa: E402
                              _log, _read_cache, label_outcome)

# set -> (diagnosis cache from extract_raw_subsets.py, outcome -> normalized prefixes, output file)
SETS = {
    "original": ("events_nc", C.NEGATIVE_CONTROL_NORM, "aki_ddi_negative_controls.parquet"),
    "common": ("events_nc_common", C.NEGATIVE_CONTROL_COMMON_NORM, "aki_ddi_negative_controls_common.parquet"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=list(SETS), default="original")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--out", type=Path, default=None, help="Default: $AKI_DDI_OUT/<the set's file>")
    ap.add_argument("--blanking_event_policy", choices=["exclude", "ignore"], default="exclude",
                    help="As in build_aki_cohort.py: a code during blanking makes the patient prevalent")
    args = ap.parse_args()
    cache_name, outcomes, fname = SETS[args.set]
    out = args.out or OUT_DIR / fname

    cohort = pd.read_parquet(args.cohort, columns=["patient_id", "index_day"])
    cohort["blanking_end_day"] = cohort["index_day"] + BLANKING_DAYS
    cohort["pred_end_day"] = cohort["index_day"] + TOTAL_DAYS
    events = _read_cache(args.cache, cache_name)
    _log(f"{len(cohort):,} cohort patients; {len(events):,} negative-control diagnosis rows")
    for name, prefixes in outcomes.items():
        cohort = label_outcome(events, cohort, prefixes, (), name, args.blanking_event_policy)
    keep = ["patient_id"] + [c for c in cohort.columns
                             if c.startswith(("y_nc_", "atrisk_nc_", "day_nc_"))]
    cohort[keep].to_parquet(out, index=False)
    _log(f"wrote {out}")


if __name__ == "__main__":
    main()
