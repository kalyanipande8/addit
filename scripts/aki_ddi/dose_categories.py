"""Clinical dose categories beside the cohort: statin intensity at index.

    python scripts/aki_ddi/dose_categories.py

Writes aki_ddi_dose_categories.parquet next to the cohort: patient_id and ``intensity_STATIN``
(0 low, 1 moderate, 2 high; ACC/AHA, dose_features.STATIN_INTENSITY), the category of the most
recent oral statin fill with a tablet strength in the exposure window. The window is the one
build_aki_cohort.py's dose features use for the primary exposure definition: the 365 days before
the index day, the index day excluded. The file is joined on patient_id at analysis time
(--extra_outcomes), like the negative-control outcomes, so the cohort, whose row order every
saved model output is keyed on, is not rebuilt.

The target ``STATIN@intensity`` (run_transformer_causal.py) compares high- with
moderate-intensity users; low-intensity users are counted and left out. Output is aggregate
counts on screen; the file itself is patient-level and stays on the cluster.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dose_features import STATIN_INTENSITY, statin_intensity  # noqa: E402
from extract_raw_subsets import DEFAULT_CACHE, _log  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
PRE_INDEX_LOOKBACK_DAYS = 365


def statin_rows(cache: Path) -> pd.DataFrame:
    d = cache / "medications"
    if not (d / "_DONE").exists():
        raise SystemExit(f"{d} is incomplete — run extract_raw_subsets.py --only medications")
    want = sorted(STATIN_INTENSITY)
    frames = []
    for p in sorted(d.glob("part_*.parquet")):
        df = pd.read_parquet(p, filters=[("code", "in", want)])
        if len(df):
            frames.append(df)
    if not frames:
        raise SystemExit(f"no statin rows in {d}")
    meds = pd.concat(frames, ignore_index=True)
    if "strength" not in meds.columns:
        raise SystemExit(f"{d} was extracted without strength — rerun extract_raw_subsets.py --only medications --force")
    return meds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "aki_ddi_dose_categories.parquet")
    args = ap.parse_args()

    cohort = pd.read_parquet(args.cohort, columns=["patient_id", "index_day", "exp_STATIN"])
    cohort["patient_id"] = cohort["patient_id"].astype(str)
    meds = statin_rows(args.cache)
    meds["patient_id"] = meds["patient_id"].astype(str)
    _log(f"{len(meds):,} statin rows for {meds['patient_id'].nunique():,} patients")
    windows = pd.DataFrame({"patient_id": cohort["patient_id"],
                            "win_start": cohort["index_day"] - PRE_INDEX_LOOKBACK_DAYS,
                            "win_end": cohort["index_day"]})
    cat = statin_intensity(meds, windows)
    out = cohort[["patient_id"]].merge(cat, on="patient_id", how="left")
    out.to_parquet(args.out, index=False)

    users = cohort["exp_STATIN"].to_numpy() == 1
    has = out["intensity_STATIN"].notna().to_numpy()
    if (has & ~users).any():
        _log(f"WARNING: {int((has & ~users).sum()):,} patients have a statin intensity but exp_STATIN = 0 — "
             "the cohort was built with another exposure window")
    levels = out.loc[users, "intensity_STATIN"].map({0: "low", 1: "moderate", 2: "high"}).fillna("no tablet strength")
    print(f"statin users {int(users.sum()):,}; with an intensity {int((has & users).sum()):,} "
          f"({100 * (has & users).sum() / max(users.sum(), 1):.1f}%)")
    print(levels.value_counts().reindex(["high", "moderate", "low", "no tablet strength"]).fillna(0).astype(np.int64)
          .rename("statin users").to_string())
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
