"""Run the three-drug (triple whammy) interaction analysis on the AKI cohort.

    python scripts/aki_ddi/run_triple_analysis.py
    python scripts/aki_ddi/run_triple_analysis.py --triples NSAID:RAAS:DIURETIC NSAID:RAAS:PPI

Default target is the triple whammy itself — NSAID + RAAS inhibitor + diuretic — evaluated on
the kidney and cardiovascular outcomes and their competing-risk counterparts. See
``triple_estimator.py`` for what each contrast means; ``excess_additive`` is the one to quote
clinically and ``three_way`` is the interaction proper.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triple_estimator import estimate_triple, result_to_row, ARM_LABELS  # noqa: E402
from run_ddi_analysis import build_covariates, overlap_closure, _log  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

DEFAULT_TRIPLES = [("NSAID", "RAAS", "DIURETIC")]
DEFAULT_OUTCOMES = [
    "kidney_failure", "kidney_failure_cs", "kidney_failure_or_death",
    "mace", "mace_cs", "mace_or_death",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--groups", type=Path, default=ROOT / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "paper_outputs/tables/aki_triple_ate.csv")
    ap.add_argument("--triples", nargs="*", default=None, help="A:B:C specifications")
    ap.add_argument("--outcomes", nargs="*", default=DEFAULT_OUTCOMES)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--trim", type=float, default=0.005)
    ap.add_argument("--max_frac_trimmed", type=float, default=0.40)
    ap.add_argument("--min_cell", type=int, default=25)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    # Parsimonious is the default here, unlike the pairwise analysis. Eight arms make common
    # support much harder to satisfy, and adjustment richness trades directly against it: on
    # this cohort the full ~90-column matrix left only 49% of patients inside the overlap
    # region (51% trimmed), while the 15-column clinical set left 95%. Estimating in half the
    # cohort to hold covariates we mostly cannot measure anyway — labs are ~81% missing — is
    # the worse side of that trade. --full_covariates runs it the other way as a sensitivity.
    ap.add_argument("--full_covariates", dest="parsimonious", action="store_false",
                    default=True,
                    help="Use the full covariate matrix instead of the short clinical set "
                         "(costs roughly half the cohort to positivity trimming)")
    args = ap.parse_args()

    df = pd.read_parquet(args.cohort)
    groups_spec = json.loads(args.groups.read_text())
    all_groups = sorted(g for g in groups_spec if f"exp_{g}" in df.columns)
    _log(f"cohort: {len(df):,} patients, {len(all_groups)} drug classes")

    if args.triples:
        triples = []
        for t in args.triples:
            parts = t.split(":")
            if len(parts) != 3:
                raise SystemExit(f"--triples expects A:B:C, got {t!r}")
            unknown = [p for p in parts if p not in groups_spec]
            if unknown:
                raise SystemExit(f"unknown drug class(es) {unknown}")
            triples.append(tuple(parts))
    else:
        triples = DEFAULT_TRIPLES

    rows = []
    for outcome in args.outcomes:
        ycol, riskcol = f"y_{outcome}", f"atrisk_{outcome}"
        if ycol not in df.columns:
            _log(f"  skipping unknown outcome {outcome}")
            continue
        sub = df[df[riskcol].astype(bool)].reset_index(drop=True)
        _log(f"outcome {outcome}: {len(sub):,} at risk, {int(sub[ycol].sum()):,} events "
             f"({100 * sub[ycol].mean():.2f}%)")

        for ga, gb, gc in triples:
            cols = [f"exp_{g}" for g in (ga, gb, gc)]
            if any(c not in sub.columns for c in cols):
                _log(f"  {ga}+{gb}+{gc}: missing exposure columns")
                continue
            exclude = overlap_closure(groups_spec, (ga, gb, gc))
            x, cnames = build_covariates(sub, all_groups, exclude=exclude,
                                        parsimonious=args.parsimonious, outcome=outcome)
            res = estimate_triple(
                sub[ycol].to_numpy(),
                sub[cols[0]].to_numpy(), sub[cols[1]].to_numpy(), sub[cols[2]].to_numpy(),
                x, groups=(ga, gb, gc), outcome=outcome,
                clip=args.clip, n_splits=args.n_splits, seed=args.seed,
                min_cell=args.min_cell, trim=args.trim,
                max_frac_trimmed=args.max_frac_trimmed,
            )
            rows.append(result_to_row(res))

            arms = " ".join(f"{lab}={n:,}" for lab, n in zip(ARM_LABELS, res.n_arms))
            _log(f"  {ga}+{gb}+{gc}  arms: {arms}")
            if not res.estimates:
                _log(f"    -> not estimated: {res.note}")
                continue
            for name in ("three_way", "excess_additive", "triple_vs_none"):
                d = res.estimates[name]
                _log(f"    {name:16s} {d['est']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}] "
                     f"p={d['p']:.3g}")
            if res.note:
                _log(f"    [{res.note}]")

    if not rows:
        _log("nothing estimated")
        return
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    _log(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
