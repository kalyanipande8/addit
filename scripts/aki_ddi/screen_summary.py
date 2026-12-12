"""The all-pairs screen in a short report (aggregates only).

    python scripts/aki_ddi/screen_summary.py                  # $AKI_DDI_OUT/paper_outputs/tables_screen
    python scripts/aki_ddi/screen_summary.py --q 0.05

Reads method_comparison.csv from the screen's tables (compare_methods.py --tables <tables_screen>
writes it). Its q-values are Benjamini-Hochberg over every screened pair within each outcome, for
each method. For each outcome, the report lists the pairs whose transformer estimate has q < --q,
with:
- AIPW on the same pair and whether the two methods agree (as compare_methods.py labels it);
- both methods on the patients both keep;
- how many of the pair's three negative controls have a transformer interval excluding 0.
Then the pre-specified pairs whatever their q, and the negative-control summary over the screen.
The full side-by-side table is compare_methods.py's output, too long to paste for ~150 pairs.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen_pairs import PRESPECIFIED  # noqa: E402
from summarize_results import stars  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
from compare_methods import NC_SETS, NEGATIVE_CONTROLS  # noqa: E402  (the eight; nc_any is not counted)
LABEL = {"kidney_failure": "KIDNEY FAILURE", "kidney_failure_cs": "KIDNEY FAILURE (cause-specific)",
         "kidney_failure_or_death": "KIDNEY FAILURE OR DEATH",
         "nonrecovery_routine": "RENAL NON-RECOVERY, days 90-365"}


def pp(v: float) -> str:
    return "" if pd.isna(v) else f"{100 * v:+.2f}"


def agree(r: pd.Series) -> str:
    if pd.isna(r.get("diff")):
        return ""
    return ("OPP!" if r["sig_opposite"] == 1 else "both" if r["both_sig_same"] == 1
            else "sign" if r["same_sign"] == 1 else "diff")


def prespecified(target: str) -> bool:
    return frozenset(re.split(r"\s*[+:]\s*", target.strip())) in PRESPECIFIED


def rows_for(df: pd.DataFrame, nc_fail: pd.Series) -> pd.DataFrame:
    df = df.assign(**{c: np.nan for c in ("tx_common_est", "aipw_common_est", "frac_kept_both") if c not in df})
    label = [t if p == "all" else f"{t} [{p}]" for t, p in zip(df["target"], df["population"])]
    out = pd.DataFrame({
        "pair": label,
        "transformer": [f"{pp(e)} [{pp(lo)}, {pp(hi)}] {stars(q)}" for e, lo, hi, q in
                        zip(df["tx_est"], df["tx_lo"], df["tx_hi"], df["tx_q"])],
        "q": df["tx_q"].map(lambda v: f"{v:.3f}"),
        "AIPW": [f"{pp(e)} {stars(q)}".strip() for e, q in zip(df["aipw_est"], df["aipw_q"])],
        "agree": df.apply(agree, axis=1),
        "same patients (tx | AIPW)": [
            "" if pd.isna(a) or pd.isna(b) else f"{pp(a)} | {pp(b)} ({100 * k:.0f}%)"
            for a, b, k in zip(df["tx_common_est"], df["aipw_common_est"], df["frac_kept_both"])],
        "NCs off 0": df["target"].map(nc_fail).fillna(0).astype(int).map(lambda k: f"{k}/{len(NEGATIVE_CONTROLS)}"),
        "pre": df["target"].map(lambda t: "*" if prespecified(t) else ""),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables_screen_pretrained")
    ap.add_argument("--q", type=float, default=0.10, help="List transformer estimates with q below this")
    args = ap.parse_args()
    f = args.tables / "method_comparison.csv"
    if not f.exists():
        raise SystemExit(f"no {f}: run compare_methods.py --tables {args.tables} first")
    d = pd.read_csv(f)
    d = d[d["kind"] == "pairs"]
    nc = d[d["outcome"].isin(NEGATIVE_CONTROLS) & d["tx_est"].notna()]
    nc_fail = ((nc["tx_lo"] > 0) | (nc["tx_hi"] < 0)).groupby(nc["target"]).sum()

    n_pairs = d.loc[d["tx_est"].notna(), "target"].nunique()
    print(f"ALL-PAIRS SCREEN: {n_pairs} pairs estimated by the transformer. q = Benjamini-Hochberg over the "
          f"screen within each outcome; listed: transformer q < {args.q}. Effects in percentage points.")
    print("agree: both = q<0.05 in the same direction in both methods; sign = same direction; diff = opposite "
          "signs; OPP! = q<0.05 in opposite directions. NCs off 0: the pair's negative controls whose "
          "transformer interval excludes 0.")
    for outcome, label in LABEL.items():
        g = d[(d["outcome"] == outcome) & d["tx_est"].notna()]
        if g.empty:
            continue
        hits = g[g["tx_q"] < args.q].sort_values("tx_q")
        print(f"\n{label}: {len(hits)} of {len(g)} pairs with q < {args.q}"
              f" ({int((hits['tx_est'] > 0).sum())} harmful, {int((hits['tx_est'] < 0).sum())} protective)")
        if len(hits):
            print(rows_for(hits, nc_fail).to_string(index=False))

    pre = d[d["target"].map(prespecified) & d["outcome"].isin(LABEL) & d["tx_est"].notna()]
    if len(pre):
        print("\nPRE-SPECIFIED PAIRS IN THE SCREEN (whatever their q):")
        pre = pre.assign(outcome=pre["outcome"].map(LABEL))
        print(pd.concat([pre[["outcome"]].reset_index(drop=True),
                         rows_for(pre, nc_fail).drop(columns="pre").reset_index(drop=True)], axis=1)
              .to_string(index=False))

    print("\nNEGATIVE CONTROLS over the screen (true effects 0):")
    summary = []
    for (nc_set, outcomes), (method, est, q) in ((s, m) for s in NC_SETS for m in (
            ("transformer", "tx_est", "tx_q"), ("AIPW", "aipw_est", "aipw_q"))):
        both = nc[nc["aipw_est"].notna() & nc["outcome"].isin(outcomes)]
        summary.append({"negative controls": nc_set, "method": method, "estimates": len(both),
                        "mean |effect| pp": round(100 * both[est].abs().mean(), 3),
                        "mean effect pp": round(100 * both[est].mean(), 3),
                        "q < 0.05": int((both[q] < 0.05).sum())})
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
