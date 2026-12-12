"""Main versus dose-aware analysis, judged on the negative-control outcomes only.

    python scripts/aki_ddi/compare_variants.py
    python scripts/aki_ddi/compare_variants.py --main <tables> --dose <tables_dose>

The dose-aware analysis (19_dose_aware.sh) gives both methods the doses of the drugs other than
the target: the transformer as dose-weighted medication tokens, AIPW as dose covariates. Whether
that removes confounding cannot be read off the kidney outcomes, whose true effects are unknown,
so the rule, fixed before the run, uses the negative controls (seborrheic keratosis, ingrown
nail, lipoma; true effect 0). For each method and kind (single drugs, drug pairs), on the
negative-control estimates both analyses made: the mean absolute effect, the mean signed effect,
and how many intervals exclude 0. The dose-aware transformer becomes the primary analysis if its
mean absolute negative-control effect, over both kinds, is the smaller; otherwise it stays a
sensitivity analysis. The kidney-outcome estimates are not consulted.

Any other variant of the analysis is judged by the same rule: --variant <its tables> --label
<name>, e.g. the encoder pretrained on the whole cohort (22_pretrained.sh):

    python scripts/aki_ddi/compare_variants.py --variant <tables_pretrained> --label pretrained

Reads method_comparison.csv from both tables directories (compare_methods.py writes it) and
writes variant_comparison.csv beside the variant's tables (aggregates only).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
NEGATIVE_CONTROLS = ["nc_seborrheic_keratosis", "nc_ingrown_nail", "nc_lipoma"]
METHODS = {"transformer": "tx", "AIPW": "aipw"}
KINDS = ["single", "pairs"]


def nc_rows(tables: Path) -> pd.DataFrame:
    f = tables / "method_comparison.csv"
    if not f.exists():
        raise SystemExit(f"no {f}: run compare_methods.py --tables {tables} first")
    d = pd.read_csv(f)
    return d[d["kind"].isin(KINDS) & d["outcome"].isin(NEGATIVE_CONTROLS)]


def summarize(main: pd.DataFrame, dose: pd.DataFrame, label: str = "dose") -> pd.DataFrame:
    key = ["kind", "target", "outcome", "population"]
    rows = []
    for method, p in METHODS.items():
        cols = [f"{p}_est", f"{p}_lo", f"{p}_hi"]
        m = main[key + cols].dropna(subset=[f"{p}_est"])
        d = dose[key + cols].dropna(subset=[f"{p}_est"])
        both = m.merge(d, on=key, suffixes=("_main", "_dose"))
        for kind in [*KINDS, "both kinds"]:
            b = both if kind == "both kinds" else both[both["kind"] == kind]
            for variant in ("main", "dose"):
                e, lo, hi = (b[f"{c}_{variant}"] for c in cols)
                rows.append({"method": method, "kind": kind, "analysis": variant if variant == "main" else label,
                             "estimates": len(b),
                             "mean |effect| pp": round(100 * e.abs().mean(), 4) if len(b) else np.nan,
                             "mean effect pp": round(100 * e.mean(), 4) if len(b) else np.nan,
                             "intervals excluding 0": int(((lo > 0) | (hi < 0)).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--dose", "--variant", dest="variant", type=Path, default=OUT_DIR / "paper_outputs/tables_dose",
                    help="The variant's tables directory (default: the dose-aware analysis)")
    ap.add_argument("--label", default="dose-aware", help="The variant's name in the report")
    args = ap.parse_args()
    t = summarize(nc_rows(args.main), nc_rows(args.variant), args.label)
    t.to_csv(args.variant / "variant_comparison.csv", index=False)
    print(f"NEGATIVE CONTROLS: main versus {args.label} analysis (true effects 0; smaller is better)")
    print(t.to_string(index=False))
    tx = t[(t["method"] == "transformer") & (t["kind"] == "both kinds")].set_index("analysis")["mean |effect| pp"]
    if tx.isna().any():
        print("\nno shared transformer negative-control estimates; nothing to decide")
        return
    better = tx[args.label] < tx["main"]
    print(f"\ntransformer mean |negative-control effect|: main {tx['main']:.4f} pp, {args.label} "
          f"{tx[args.label]:.4f} pp")
    print(f"decision (rule fixed before the run): the {args.label} analysis is "
          + ("PRIMARY; the main analysis becomes the sensitivity analysis" if better
             else "a SENSITIVITY analysis; the main analysis stays primary"))
    print(f"\nwrote {args.variant / 'variant_comparison.csv'}")


if __name__ == "__main__":
    main()
