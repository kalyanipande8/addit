"""Single-drug causal effects: each drug class, exposed versus not, on each outcome.

    python scripts/aki_ddi/run_single_drug.py
    python scripts/aki_ddi/run_single_drug.py --drugs NSAID RAAS DIURETIC --outcomes nonrecovery
    python scripts/aki_ddi/run_single_drug.py --outcomes nonrecovery_ipw nonrecovery_routine
    python scripts/aki_ddi/run_single_drug.py --indicated   # SGLT2 etc. in their own population

Defaults follow the study plan: renal non-recovery over days 90-365 as the short-term outcome,
and kidney failure as the long-term one — the latter in all three competing-risk views, since
deaths outnumber kidney-failure events and a drug can lower the cumulative incidence of kidney
failure simply by raising mortality.

Each drug's estimate adjusts for every other drug class as a covariate, except classes that
overlap it (RAAS is ACEI + ARB, so neither is conditioned on when RAAS is the exposure).
Benjamini-Hochberg q-values are computed across drugs within each outcome.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from single_estimator import estimate_single, result_to_row  # noqa: E402
from run_ddi_analysis import (build_covariates, overlap_closure, _log,  # noqa: E402
                              outcome_rows, outcome_arrays, describe_outcome,
                              INDICATED, POPULATIONS, in_population, attach_outcomes)
from phi_covariates import Phi  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

DEFAULT_OUTCOMES = ["nonrecovery", "kidney_failure", "kidney_failure_cs", "kidney_failure_or_death"]


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values; NaN p-values stay NaN."""
    q = pd.Series(np.nan, index=p.index)
    ok = p.dropna().sort_values()
    if ok.empty:
        return q
    m = len(ok)
    adj = (ok * m / np.arange(1, m + 1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)
    q.loc[adj.index] = adj
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "paper_outputs/tables/aki_single_ate.csv")
    ap.add_argument("--outcomes", nargs="*", default=DEFAULT_OUTCOMES)
    ap.add_argument("--drugs", nargs="*", default=None, help="Drug classes (default: all)")
    ap.add_argument("--extra_outcomes", type=Path, default=None,
                    help="Parquet of further outcomes to join on patient_id (build_negative_controls.py)")
    ap.add_argument("--indicated", action="store_true",
                    help="Analyse each single-indication drug (INDICATED in run_ddi_analysis.py) "
                         "only in its own population; defaults --drugs to those drugs")
    ap.add_argument("--min_exposure_prev", type=float, default=0.005)
    ap.add_argument("--trim", type=float, default=0.01)
    ap.add_argument("--max_frac_trimmed", type=float, default=0.40)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phi", type=Path, default=None,
                    help="phi.npz from encode_phi.py: adjust for the transformer representation "
                         "instead of the engineered covariates")
    ap.add_argument("--phi_heldout", action="store_true",
                    help="with --phi, estimate only on patients the representation was not trained on")
    ap.add_argument("--with_severity", action="store_true",
                    help="Also adjust for the index AKI's KDIGO stage and creatinine ratio (days 0-7); "
                         "off by default since 2026-11-26, as they come after the exposure")
    args = ap.parse_args()
    if args.with_severity:
        import run_ddi_analysis
        run_ddi_analysis.ADJUST_FOR_SEVERITY = True
    phi = Phi(args.phi) if args.phi else None

    df = pd.read_parquet(args.cohort)
    if args.extra_outcomes:
        df = attach_outcomes(df, args.extra_outcomes)
    groups_spec = json.loads(args.groups.read_text())
    all_groups = sorted(g for g in groups_spec if f"exp_{g}" in df.columns)
    _log(f"cohort: {len(df):,} patients, {len(all_groups)} drug classes")

    if args.drugs:
        unknown = [d for d in args.drugs if d not in all_groups]
        if unknown:
            raise SystemExit(f"unknown drug class(es) {unknown}; available: {', '.join(all_groups)}")
        drugs = args.drugs
    elif args.indicated:
        drugs = [g for g in INDICATED if g in all_groups]
    else:
        drugs = [g for g in all_groups if df[f"exp_{g}"].mean() >= args.min_exposure_prev]
    if args.indicated and (missing := [g for g in drugs if g not in INDICATED]):
        raise SystemExit(f"--indicated: no indicated population for {missing}")
    _log(f"{len(drugs)} drug classes x {len(args.outcomes)} outcomes")

    rows = []
    for outcome in args.outcomes:
        sub = outcome_rows(df, outcome)
        if sub is None or sub.empty:
            _log(f"  skipping outcome {outcome}: " + ("not in this cohort" if sub is None else "no eligible patients"))
            continue
        if phi is not None and args.phi_heldout:
            sub = sub[phi.heldout_mask(sub)].reset_index(drop=True)
        y, r = outcome_arrays(sub, outcome)
        _log(describe_outcome(outcome, y, r))

        for g in drugs:
            population, base, yb, rb = "all", sub, y, r
            if args.indicated:
                population = INDICATED[g]
                base = in_population(sub, population)
                yb, rb = outcome_arrays(base, outcome)
                _log(f"  {g}: {POPULATIONS[population][0]} population, {len(base):,} patients")
            excl = overlap_closure(groups_spec, (g,))
            if phi is not None:
                x, _ = phi.design(base, all_groups, excl)
            else:
                x, _ = build_covariates(base, all_groups, exclude=excl, outcome=outcome)
            res = estimate_single(yb, base[f"exp_{g}"].to_numpy(), x, group=g, outcome=outcome,
                                  n_splits=args.n_splits, seed=args.seed, trim=args.trim,
                                  max_frac_trimmed=args.max_frac_trimmed, r=rb)
            rows.append({**result_to_row(res), "population": population})
            if np.isnan(res.ate):
                _log(f"  {g:18s} skipped — {res.note}")
            else:
                _log(f"  {g:18s} ATE {res.ate:+.5f} [{res.ate_lo:+.5f}, {res.ate_hi:+.5f}] "
                     f"p={res.ate_p:.3g}  RR {res.rr:.3f}  (n exposed {res.n_treated:,})"
                     + (f"  [{res.note}]" if res.note else ""))

    if not rows:
        _log("nothing estimated")
        return
    out = pd.DataFrame(rows)
    out["adjustment"] = ("phi_heldout" if args.phi_heldout else "phi") if phi is not None else "engineered"
    out["ate_q"] = np.nan
    for _, grp in out.groupby("outcome"):
        out.loc[grp.index, "ate_q"] = bh(grp["ate_p"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    _log(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
