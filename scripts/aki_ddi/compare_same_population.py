"""AIPW and the transformer estimator on the same patients.

    python scripts/aki_ddi/compare_same_population.py --target NSAID
    python scripts/aki_ddi/compare_same_population.py --target NSAID:RAAS
    python scripts/aki_ddi/compare_same_population.py --target STATIN@dose   # dose-response too
    python scripts/aki_ddi/compare_same_population.py --target NSAID@dose:RAAS   # dose x drug
    python scripts/aki_ddi/compare_same_population.py --collect      # once every target is done

Each estimator drops the patients its own propensity model gives under 1% for some arm, and the
transformer, which sees the whole history, drops more. A gap between the two methods' estimates
therefore mixes the method with the population it describes. This evaluates both on the
patients that both keep: the transformer from the cross-fitted heads saved by
run_transformer_causal.py --save_heads, and AIPW refitted on that population with the
engineered covariates built exactly as run_single_drug.py and run_ddi_analysis.py build them
(same rows, covariates, folds and seed, so its own overlap mask is reproduced exactly).

Per target and outcome it reports the transformer on its own population (which must match the
main transformer table, a check that the heads are the ones those results came from), AIPW on
its own overlap population, both estimators on the common population, how far the two overlap
populations differ, and on the common population how well each method's outcome and propensity
models predict (nuisance_metrics.py: AUROC, PR-AUC, F1, Brier). The output is aggregates only:
by_target_common<tag>/common__<target>.csv, and with --collect method_comparison_common<tag>.csv,
which compare_methods.py and te_performance.py read. --tag ens with --heads_dir tx_heads_ensemble
runs it on the seed ensemble (ensemble_seeds.py) without overwriting the single-seed results.

A dose-response target (STATIN@dose, STATIN@fills) gets the same treatment on the transformer's
arms: high versus low use among the users. The AIPW tables have no dose targets, so here AIPW's
own-population estimate is the AIPW baseline. --collect writes the dose rows to
method_comparison_dose<tag>.csv rather than the drug and pair file, and AIPW's own estimates
with q-values (Benjamini-Hochberg within each outcome across the dose targets) to
aki_dose_ate.csv, the table compare_methods.py --kind dose puts beside aki_dose_ate_txens.csv.
A dose x drug target (NSAID@dose:RAAS: B's effect at high versus low dose of A, among A's users
with a value) is a pair on the transformer's arms, and goes the same way to
method_comparison_pair_dose<tag>.csv and aki_ddi_dose_ate.csv (compare_methods.py --kind
pair_dose).

The drug pairs are reported on their overlap population without the trimmed-share limit
(--max_frac_trimmed 1, here and in the ensemble). AIPW's own estimate on them, refitted exactly
as run_ddi_analysis.py fits it but under that rule, goes to aki_ddi_ate_samepop<tag>.csv, which
compare_methods.py --kind pairs uses in place of the AIPW sweep's 40%-limited tables; the single
drugs' go to aki_single_ate_samepop<tag>.csv, used where the sweep's tables are absent (the
dose-aware analysis, --dose_covariates, writes to its own tables directory).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddi_estimator import estimate_pair, overlap_pair  # noqa: E402
from nuisance_metrics import nuisance_metrics  # noqa: E402
from run_ddi_analysis import (_log, attach_outcomes, build_covariates,  # noqa: E402
                              outcome_arrays, overlap_closure)
from run_single_drug import bh  # noqa: E402
from run_transformer_causal import (analysis_arms, cohort_fingerprint, drugs,  # noqa: E402
                                    parse_target, target_name)
from single_estimator import estimate_single, overlap_single  # noqa: E402
from tx_causal import estimate as tx_estimate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
FIELDS = {1: ("ate", "ate_lo", "ate_hi", "ate_p"), 2: ("ddi_ate", "ddi_ate_lo", "ddi_ate_hi", "ddi_ate_p")}


def summarize(res, prefix: str, k: int) -> dict:
    est, lo, hi, p = FIELDS[k]
    return {f"{prefix}_est": getattr(res, est), f"{prefix}_lo": getattr(res, lo),
            f"{prefix}_hi": getattr(res, hi), f"{prefix}_p": getattr(res, p),
            f"{prefix}_n": res.n_analyzed, f"{prefix}_trim": res.frac_trimmed, f"{prefix}_note": res.note}


def compare_target(args, cohort: pd.DataFrame, groups_spec: dict) -> list[dict]:
    target = parse_target(args.target)
    name = target_name(target)
    files = sorted(args.heads_dir.glob(f"{name}__*.npz"))
    if not files:
        raise SystemExit(f"no saved heads for {args.target} in {args.heads_dir} — rerun "
                         "run_transformer_causal.py with --save_heads")
    fingerprint = cohort_fingerprint(cohort)
    all_groups = sorted(g for g in groups_spec if f"exp_{g}" in cohort.columns)
    excl = overlap_closure(groups_spec, drugs(target))
    # The transformer's arms: drug 0/1, pair 0-3 (bit i = drug i), dose target 1 = high use.
    population, _, arm_full, _, _ = analysis_arms(cohort, target)
    k = len(drugs(target))
    est_args = SimpleNamespace(trim=args.trim, clip=args.clip, clip_r=args.clip_r,
                               max_frac_trimmed=args.max_frac_trimmed, min_cell=args.min_cell)
    out = []
    for f in files:
        h = np.load(f)
        if str(h["fingerprint"]) != fingerprint:
            raise SystemExit(f"{f.name} was saved against a different cohort — rerun --save_heads")
        if "arm" in h.files and not np.array_equal(h["arm"], arm_full[h["rows"]]):
            raise SystemExit(f"{f.name}: the saved arms differ from this cohort's — was it rebuilt after the runs?")
        e_full = np.full((len(cohort), h["e"].shape[1]), np.nan)
        e_full[h["rows"]] = h["e_cal"] if bool(h["calibrated"]) else h["e"]
        for o in map(str, h["outcomes"]):
            idx = h[f"rows__{o}"]
            base = cohort.iloc[idx].reset_index(drop=True)
            y, r = outcome_arrays(base, o)
            arm = arm_full[idx].astype(int)
            a, b = (arm, None) if k == 1 else (arm & 1, arm >> 1)
            e, q = e_full[idx], h[f"q__{o}"].astype(float)
            p = h[f"p__{o}"].astype(float) if f"p__{o}" in h.files else None
            x, _ = build_covariates(base, all_groups, exclude=excl, outcome=o, dose=args.dose_covariates)

            keep_tx = e.min(axis=1) >= args.trim
            if b is None:
                keep_aipw = overlap_single(y, a, x, args.n_splits, args.seed, args.trim, r)
            else:
                keep_aipw = overlap_pair(y, a, b, x, args.n_splits, args.seed, args.trim, r)
            common = keep_tx & keep_aipw
            _log(f"  {o}: {len(y):,} patients; kept by transformer {keep_tx.mean():.1%}, "
                 f"by AIPW {keep_aipw.mean():.1%}, by both {common.mean():.1%}")

            row = {"target": " + ".join(target), "outcome": o, "group": str(h["group"]),
                   "population": population, "n_total": len(y),
                   "frac_kept_tx": float(keep_tx.mean()), "frac_kept_aipw": float(keep_aipw.mean()),
                   "frac_kept_both": float(common.mean()),
                   "frac_tx_only": float((keep_tx & ~keep_aipw).mean()),
                   "frac_aipw_only": float((keep_aipw & ~keep_tx).mean())}
            row.update(summarize(tx_estimate(target, o, y, arm, e, q, r, p, keep_tx, est_args), "tx_own", k))
            row.update(summarize(tx_estimate(target, o, y, arm, e, q, r, p, common, est_args), "tx_common", k))

            def aipw_on(population):  # None: AIPW's own overlap trimming, as in the AIPW runs
                if b is None:
                    return estimate_single(y, a, x, group=target[0], outcome=o, n_splits=args.n_splits,
                                           seed=args.seed, trim=args.trim, max_frac_trimmed=args.max_frac_trimmed,
                                           r=r, population=population, keep_nuisance=population is not None)
                return estimate_pair(y, a, b, x, group_a=target[0], group_b=target[1], outcome=o,
                                     clip=args.clip, n_splits=args.n_splits, seed=args.seed,
                                     min_cell=args.min_cell, trim=args.trim,
                                     max_frac_trimmed=args.max_frac_trimmed, r=r, population=population,
                                     keep_nuisance=population is not None)
            row.update(summarize(aipw_on(None), "aipw_own", k))
            aipw = aipw_on(common)
            row.update(summarize(aipw, "aipw_common", k))
            # Nuisance quality, both methods on the same (common) patients.
            nu = getattr(aipw, "nuisance", None)
            if nu is not None and common.any():
                row.update(nuisance_metrics(y[common], arm[common], e[common], q[common],
                                            None if r is None else r[common], prefix="tx_"))
                row.update(nuisance_metrics(nu["y"], nu["arm"], nu["e"], nu["q"], nu["r"], prefix="aipw_"))
            out.append(row)
            fmt = lambda v: "n/a" if not np.isfinite(v) else f"{v:+.5f}"  # noqa: E731
            _log(f"    transformer own {fmt(row['tx_own_est'])} | common: transformer "
                 f"{fmt(row['tx_common_est'])}, AIPW {fmt(row['aipw_common_est'])}")
    return out


def suffix(tag: str) -> str:
    return f"_{tag}" if tag else ""


def aipw_table(rows: pd.DataFrame, key: str, est: str) -> pd.DataFrame:
    """AIPW's own-population estimates for targets the AIPW tables lack, in their columns."""
    t = pd.DataFrame({key: rows["target"], "outcome": rows["outcome"], "population": rows["population"],
                      "n_total": rows["n_total"], "n_analyzed": rows["aipw_own_n"],
                      est: rows["aipw_own_est"], f"{est}_lo": rows["aipw_own_lo"], f"{est}_hi": rows["aipw_own_hi"],
                      f"{est}_p": rows["aipw_own_p"], "frac_trimmed": rows["aipw_own_trim"],
                      "note": rows["aipw_own_note"], "adjustment": "engineered"})
    t[f"{est}_q"] = np.nan
    for _, grp in t.groupby("outcome"):
        t.loc[grp.index, f"{est}_q"] = bh(grp[f"{est}_p"])
    return t


def collect(tables: Path, tag: str = "") -> None:
    src = tables / f"by_target_common{suffix(tag)}"
    parts = sorted(src.glob("common__*.csv"))
    if not parts:
        raise SystemExit(f"no common__*.csv in {src}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    # Dose-response and dose x drug rows go to their own files, so the drug and pair summaries
    # never pool them.
    t = df["target"]
    dosed, pair = t.str.contains("@", regex=False), t.str.contains(" + ", regex=False)
    kind = pd.Series(np.select([dosed & pair, dosed], ["pair_dose", "dose"], "common"), index=df.index)
    for name in ("common", "dose", "pair_dose"):
        rows = df[kind == name]
        if len(rows):
            out = tables / f"method_comparison_{name}{suffix(tag)}.csv"
            rows.to_csv(out, index=False)
            print(f"  {rows['target'].nunique()} targets -> {out} ({len(rows)} rows)")
    for name, out, key, est in (("dose", "aki_dose_ate.csv", "group", "ate"),
                                ("pair_dose", "aki_ddi_dose_ate.csv", "pair", "ddi_ate")):
        if (kind == name).any():
            aipw_table(df[kind == name], key, est).to_csv(tables / out, index=False)
            print(f"  AIPW {name} estimates -> {tables / out}")
    # AIPW's own estimates on the plain pairs and single drugs, under this run's trimming rule
    # and covariates. Rows written before this script fitted AIPW on its own population have
    # neither an estimate nor a note.
    for rows, name, key, est in ((df[pair & ~dosed], "aki_ddi_ate", "pair", "ddi_ate"),
                                 (df[~pair & ~dosed], "aki_single_ate", "group", "ate")):
        if not len(rows) or "aipw_own_est" not in rows.columns:
            continue
        fitted = rows["aipw_own_est"].notna() | rows["aipw_own_note"].notna()
        out = tables / f"{name}_samepop{suffix(tag)}.csv"
        if fitted.all():
            aipw_table(rows, key, est).to_csv(out, index=False)
            print(f"  AIPW {key} estimates under the same trimming rule -> {out}")
        else:
            print(f"  no {out.name}: AIPW was not fitted on its own population for "
                  f"{sorted(rows.loc[~fitted, 'target'].unique())}; rerun job 13 on them")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", help="Drug class (NSAID), pair (NSAID:RAAS), dose target (STATIN@dose) "
                                     "or dose x drug target (NSAID@dose:RAAS)")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--extra_outcomes", type=Path, nargs="+", default=None)
    ap.add_argument("--dose_covariates", action="store_true",
                    help="AIPW also adjusts for the other classes' doses (build_covariates dose=True)")
    ap.add_argument("--heads_dir", type=Path,
                    default=Path(os.environ.get("AKI_DDI_CACHE", OUT_DIR)) / "tx_heads")
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--tag", default="", help="Output name suffix, e.g. 'ens' for the seed ensemble")
    # The defaults of run_single_drug.py, run_ddi_analysis.py and run_transformer_causal.py.
    ap.add_argument("--trim", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--clip_r", type=float, default=0.05)
    ap.add_argument("--max_frac_trimmed", type=float, default=0.40)
    ap.add_argument("--min_cell", type=int, default=25)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with_severity", action="store_true",
                    help="Also adjust for the index AKI's KDIGO stage and creatinine ratio (days 0-7); "
                         "off by default since 2026-11-26, as they come after the exposure")
    args = ap.parse_args()
    if args.with_severity:
        import run_ddi_analysis
        run_ddi_analysis.ADJUST_FOR_SEVERITY = True

    if args.collect:
        collect(args.tables, args.tag)
        return
    if not args.target:
        raise SystemExit("--target is required (or use --collect)")
    cohort = pd.read_parquet(args.cohort)
    for extra in args.extra_outcomes or []:
        cohort = attach_outcomes(cohort, extra)
    groups_spec = json.loads(args.groups.read_text())
    _log(f"target {args.target}: same-population comparison")
    rows = compare_target(args, cohort, groups_spec)
    out = args.tables / f"by_target_common{suffix(args.tag)}" / f"common__{target_name(parse_target(args.target))}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    _log(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
