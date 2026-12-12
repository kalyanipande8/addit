"""Combine the per-outcome result tables produced by the Slurm analysis array.

    python scripts/aki_ddi/merge_results.py

``03_analysis_array.slurm`` runs one task per outcome, each writing its own CSV into
``paper_outputs/tables/by_outcome/``. This stitches those back into the two tables the rest of
the workflow expects — ``aki_ddi_ate.csv`` and ``aki_triple_ate.csv`` — so downstream tools
(``summarize_results.py``, the paper tables) see exactly what a single sequential run would
have produced.

No statistics are recomputed here, deliberately. The Benjamini-Hochberg q-values were already
calculated across pairs within each outcome, which is the correct grouping, so concatenating
preserves them. Re-adjusting across the combined file would be wrong: it would treat six
views of the same patients as six independent families of tests and over-correct.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))


def _stale(out_path: Path) -> str:
    """Warning for a merged table left from an earlier run, which summarize would still print."""
    if not out_path.exists():
        return ""
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(out_path.stat().st_mtime))
    return f" — WARNING: {out_path.name} from {when} is left over and is NOT current"


def merge(parts_dir: Path, pattern: str, out_path: Path) -> None:
    parts = sorted(parts_dir.glob(pattern))
    if not parts:
        print(f"  no files matching {pattern} in {parts_dir}{_stale(out_path)}")
        return
    frames = []
    for p in parts:
        try:
            frames.append(pd.read_csv(p))
        except pd.errors.EmptyDataError:   # a task that estimated nothing writes an empty file
            print(f"  {p.name}: empty, skipped")
    if not frames:
        print(f"  only empty files matching {pattern} in {parts_dir}")
        return
    df = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    outcomes = sorted(df["outcome"].unique()) if "outcome" in df.columns else []
    print(f"  {len(parts)} parts -> {out_path}  ({len(df)} rows, {len(outcomes)} outcomes)")
    for o in outcomes:
        sub = df[df["outcome"] == o]
        col = next((c for c in ("ddi_ate", "three_way_est", "ate") if c in sub.columns), None)
        est = sub[col].notna().sum() if col else 0
        print(f"      {o:26s} {len(sub):3d} rows, {est:3d} estimated")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    args = ap.parse_args()

    parts_dir = args.tables / "by_outcome"
    print(f"merging from {parts_dir}")
    merge(parts_dir, "aki_ddi_ate__*.csv", args.tables / "aki_ddi_ate.csv")
    merge(parts_dir, "aki_triple_ate__*.csv", args.tables / "aki_triple_ate.csv")
    merge(parts_dir, "aki_single_ate__*.csv", args.tables / "aki_single_ate.csv")
    # Transformer-adjusted (Phi) results, kept separate so the two adjustment sets can be
    # compared. The patterns cannot collide: "aki_ddi_ate__" never matches "aki_ddi_ate_phi__".
    merge(parts_dir, "aki_ddi_ate_phi__*.csv", args.tables / "aki_ddi_ate_phi.csv")
    merge(parts_dir, "aki_single_ate_phi__*.csv", args.tables / "aki_single_ate_phi.csv")
    # Single-indication drugs analysed in their own populations (--indicated).
    # ... and the transformer causal estimator (run_transformer_causal.py --collect).
    for name in ("aki_ddi_ate_indicated", "aki_ddi_ate_phi_indicated",
                 "aki_single_ate_indicated", "aki_single_ate_phi_indicated",
                 "aki_single_ate_tx", "aki_ddi_ate_tx",
                 # ... and its seed ensemble (ensemble_seeds.py --collect), with the dose-response and
                 # dose x drug targets
                 "aki_single_ate_txens", "aki_ddi_ate_txens", "aki_dose_ate_tx", "aki_dose_ate_txens",
                 "aki_ddi_dose_ate_tx", "aki_ddi_dose_ate_txens"):
        merge(parts_dir, f"{name}__*.csv", args.tables / f"{name}.csv")
    print("\nnext: python scripts/aki_ddi/summarize_results.py")


if __name__ == "__main__":
    main()
