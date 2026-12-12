"""Every estimate of an analysis as compact CSV (aggregates only), for pasting out of the cluster.

    python scripts/aki_ddi/print_results.py --tables $TP                    # singles and pairs
    python scripts/aki_ddi/print_results.py --tables $TP --kinds dose pair_dose
    python scripts/aki_ddi/print_results.py --tables $TS --kinds pairs --outcomes kidney_failure kidney_failure_cs
    python scripts/aki_ddi/print_results.py --tables $TP --nuisance         # each target's model quality

Reads method_comparison.csv (compare_methods.py): one row per target and outcome, the
transformer beside AIPW. Effects are in percentage points; q is Benjamini-Hochberg within the
outcome; trim_% is the share of patients the transformer trimmed; kept_% the share both methods
keep, where the same-patient estimates (tx_same, aipw_same) come from.

--nuisance prints each target's outcome and propensity models (method_comparison_common[_ens].csv,
compare_same_population.py): AUROC, PR-AUC and Brier of the outcome model, AUROC of the
propensity model, transformer beside AIPW, on the patients both keep.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", Path(__file__).resolve().parents[2]))
SHORT = {"kidney_failure": "KF", "kidney_failure_cs": "KF_cs", "kidney_failure_or_death": "KF_or_death",
         "nonrecovery_routine": "nonrecovery", "hf": "HF", "hf_cs": "HF_cs", "hf_or_death": "HF_or_death",
         "nc_seborrheic_keratosis": "NC_seb_keratosis",
         "nc_ingrown_nail": "NC_ingrown_nail", "nc_lipoma": "NC_lipoma",
         "nc_cataract": "NC_cataract", "nc_cerumen": "NC_cerumen", "nc_refraction": "NC_refraction",
         "nc_foot_tinea": "NC_foot_tinea", "nc_corns_callus": "NC_corns_callus", "nc_any": "NC_any"}


def col(df: pd.DataFrame, c: str) -> pd.Series:
    return df[c] if c in df.columns else pd.Series(np.nan, index=df.index)


def pp(s: pd.Series) -> pd.Series:
    return s.map(lambda v: "" if pd.isna(v) else f"{100 * v:+.2f}")


def num(s: pd.Series, fmt: str) -> pd.Series:
    return s.map(lambda v: "" if pd.isna(v) else format(v, fmt))


def estimates(tables: Path, kinds: list[str], outcomes: list[str]) -> pd.DataFrame:
    m = pd.read_csv(tables / "method_comparison.csv")
    m = m[m["kind"].isin(kinds) & m["outcome"].isin(outcomes)]
    m = m.assign(_k=m["kind"].map({k: i for i, k in enumerate(kinds)}),
                 _o=m["outcome"].map({o: i for i, o in enumerate(outcomes)})).sort_values(["_k", "_o", "target"], kind="stable")
    return pd.DataFrame({
        "kind": m["kind"], "outcome": m["outcome"].map(SHORT).fillna(m["outcome"]), "target": m["target"],
        "population": col(m, "population"), "n_exposed": num(col(m, "tx_n_exposed"), ".0f"),
        "tx": pp(col(m, "tx_est")), "tx_lo": pp(col(m, "tx_lo")), "tx_hi": pp(col(m, "tx_hi")),
        "tx_q": num(col(m, "tx_q"), ".3g"), "trim_%": num(100 * col(m, "tx_trim"), ".0f"),
        "aipw": pp(col(m, "aipw_est")), "aipw_lo": pp(col(m, "aipw_lo")), "aipw_hi": pp(col(m, "aipw_hi")),
        "aipw_q": num(col(m, "aipw_q"), ".3g"), "kept_%": num(100 * col(m, "frac_kept_both"), ".0f"),
        "tx_same": pp(col(m, "tx_common_est")), "aipw_same": pp(col(m, "aipw_common_est")),
        "note": col(m, "tx_note").map(lambda v: "" if pd.isna(v) else str(v)[:40])})


def nuisance(tables: Path, outcomes: list[str]) -> pd.DataFrame:
    paths = [tables / f"method_comparison_{n}{s}.csv" for n in ("common", "dose", "pair_dose") for s in ("_ens", "")]
    frames = []
    for n in ("common", "dose", "pair_dose"):     # the ensemble's file when there is one, else the single run's
        p = next((tables / f"method_comparison_{n}{s}.csv" for s in ("_ens", "")
                  if (tables / f"method_comparison_{n}{s}.csv").exists()), None)
        if p is not None:
            frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit(f"none of {[p.name for p in paths]} in {tables} — run compare_same_population.py --collect")
    c = pd.concat(frames, ignore_index=True)
    c = c[c["outcome"].isin(outcomes)].sort_values(["outcome", "target"], kind="stable")
    out = pd.DataFrame({"outcome": c["outcome"].map(SHORT).fillna(c["outcome"]), "target": c["target"],
                        "kept_%": num(100 * col(c, "frac_kept_both"), ".0f")})
    for tag, name in (("tx_", "tx"), ("aipw_", "aipw")):
        out[f"{name}_out_auroc"] = num(col(c, f"{tag}outcome_auroc"), ".3f")
        out[f"{name}_out_prauc"] = num(col(c, f"{tag}outcome_pr_auc"), ".3f")
        out[f"{name}_out_brier"] = num(col(c, f"{tag}outcome_brier"), ".4f")
        out[f"{name}_ps_auroc"] = num(col(c, f"{tag}propensity_auroc"), ".3f")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables_pretrained")
    ap.add_argument("--kinds", nargs="+", default=["single", "pairs"], choices=["single", "pairs", "dose", "pair_dose"])
    ap.add_argument("--outcomes", nargs="+", default=list(SHORT), choices=list(SHORT))
    ap.add_argument("--nuisance", action="store_true", help="Each target's model quality instead of its estimates")
    args = ap.parse_args()
    if args.nuisance:
        t = nuisance(args.tables, [o for o in args.outcomes if not o.startswith("nc_")] if args.outcomes == list(SHORT)
                     else args.outcomes)
    else:
        t = estimates(args.tables, args.kinds, args.outcomes)
    print(t.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
