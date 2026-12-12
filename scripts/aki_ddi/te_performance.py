"""Treatment-effect estimation performance: transformer vs AIPW, three kinds of evidence.

    python scripts/aki_ddi/te_performance.py

Real data has no true effects, so a treatment-effect method is judged three ways:

1. Its two models (nuisance_metrics.py), on the patients both methods keep
   (compare_same_population.py): how well the outcome model predicts the outcome (AUROC,
   PR-AUC, F1 at the best threshold, Brier) and how well the propensity model predicts who
   was treated (AUROC; Brier). A doubly robust estimate can be no better than these.
2. Negative controls: the estimated "effect" on outcomes no drug changes (seborrheic
   keratosis, ingrown nail, lipoma). Mean absolute size = leftover confounding; smaller is
   better.
3. Synthetic truth (validate_transformer_seeds.py --summarize): bias, RMSE and 95% interval
   coverage against planted effects, over 20 cohorts per scenario.

Reads method_comparison_common[_ens].csv (and method_comparison_dose[_ens].csv and
method_comparison_pair_dose[_ens].csv for the dose-response and dose x drug targets, each reported
as its own kind), method_comparison.csv and the synthetic summary; writes te_performance.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_methods import NEGATIVE_CONTROLS, TX, pick_tx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
PROJ = Path(os.environ.get("AKI_PROJ", OUT_DIR.parent.parent))
METRICS = [("outcome_auroc", "outcome AUROC"), ("outcome_pr_auc", "outcome PR-AUC"), ("outcome_f1", "outcome F1"),
           ("outcome_brier", "outcome Brier"), ("propensity_auroc", "propensity AUROC"),
           ("propensity_brier", "propensity Brier")]
MAIN = ["kidney_failure", "kidney_failure_cs", "kidney_failure_or_death", "nonrecovery_routine",
        "hf", "hf_cs", "hf_or_death"]


def nuisance_table(common: pd.DataFrame) -> pd.DataFrame:
    t = common["target"]
    dosed, pair = t.str.contains("@", regex=False), t.str.contains(" + ", regex=False)
    common = common.assign(kind=np.select([dosed & pair, dosed, pair], ["pair_dose", "dose", "pairs"], "single"))
    rows = []
    for (kind, o), g in common[common["outcome"].isin(MAIN)].groupby(["kind", "outcome"], sort=False):
        for m, col in (("transformer", "tx_"), ("AIPW", "aipw_")):
            row = {"kind": kind, "outcome": o, "method": m,
                   "targets": int(g[f"{col}outcome_auroc"].notna().sum()) if f"{col}outcome_auroc" in g else 0}
            for k, _ in METRICS:
                c = f"{col}{k}"
                row[k] = float(g[c].mean()) if c in g and g[c].notna().any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def nc_table(comp: pd.DataFrame) -> pd.DataFrame | None:
    nc = comp[comp["outcome"].isin(NEGATIVE_CONTROLS) & comp["tx_est"].notna() & comp["aipw_est"].notna()]
    if nc.empty:
        return None
    rows = []
    for kind, g in (nc.groupby("kind", sort=False) if "kind" in nc else [("single", nc)]):
        for m, est, q in (("transformer", "tx_est", "tx_q"), ("AIPW", "aipw_est", "aipw_q")):
            sig = g[q] < 0.05 if q in g else pd.Series(False, index=g.index)
            rows.append({"kind": kind, "method": m, "estimates": len(g), "mean |effect| pp": 100 * g[est].abs().mean(),
                         "mean effect pp": 100 * g[est].mean(), "max |effect| pp": 100 * g[est].abs().max(),
                         "significant (q<0.05)": int(sig.sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--synthetic", type=Path, default=PROJ / "out/validation/transformer_seeds/summary.csv")
    ap.add_argument("--tx", choices=["auto", "tx", "txens"], default="auto")
    args = ap.parse_args()
    tx_name = pick_tx(args.tables, args.tx)
    print(f"transformer results: {TX[tx_name][2]}\n")
    out = []

    paths = [args.tables / f"method_comparison_{n}{TX[tx_name][1]}.csv" for n in ("common", "dose", "pair_dose")]
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    common = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    print("1. NUISANCE MODELS on the patients both methods keep (mean over targets; higher AUROC/PR-AUC/F1"
          " and lower Brier are better)")
    if any(c.endswith("outcome_auroc") for c in common.columns):
        t = nuisance_table(common)
        with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
            print(t.rename(columns=dict(METRICS)).to_string(index=False))
        out.append(t.assign(section="nuisance"))
    else:
        print(f"   (no nuisance metrics in {paths[0].name} — run compare_same_population.py from this version)")

    comp_path = args.tables / "method_comparison.csv"
    print("\n2. NEGATIVE CONTROLS (by kind; true effect 0, so smaller is better)")
    nc = nc_table(pd.read_csv(comp_path)) if comp_path.exists() else None
    if nc is None:
        print("   (no negative-control estimates from both methods — run compare_methods.py after both)")
    else:
        with pd.option_context("display.float_format", "{:.3f}".format):
            print(nc.to_string(index=False))
        out.append(nc.assign(section="negative_controls"))

    print("\n3. SYNTHETIC TRUTH (planted effects; bias and RMSE in risk-difference units, coverage target 0.95)")
    if args.synthetic.exists():
        syn = pd.read_csv(args.synthetic)
        cols = [c for c in ("scenario", "effect", "method", "seeds", "truth", "bias", "rmse", "coverage", "mean_width")
                if c in syn.columns]
        with pd.option_context("display.width", 160, "display.float_format", "{:+.4f}".format):
            print(syn[cols].to_string(index=False))
        out.append(syn.assign(section="synthetic"))
    else:
        print(f"   (no {args.synthetic} — run validate_transformer_seeds.py --summarize)")

    if out:
        dest = args.tables / "te_performance.csv"
        pd.concat(out, ignore_index=True).to_csv(dest, index=False)
        print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
