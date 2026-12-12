"""Effect scores: single-drug ATEs and drug-pair interaction scores, transformer and AIPW.

    python scripts/aki_ddi/merge_results.py           # first: the merged tables
    python scripts/aki_ddi/effect_scores.py           # kidney failure and renal non-recovery
    python scripts/aki_ddi/effect_scores.py --outcome kidney_failure_or_death

Every number is a risk difference in percentage points: negative = protective (fewer outcomes
with the drug), positive = harmful.

Single drug   ATE = mu1 - mu0, risk with the drug minus risk without it.
Drug pair     with mu00, mu10, mu01, mu11 the risk on neither, A only, B only, and both:
                A alone     = mu10 - mu00
                B alone     = mu01 - mu00
                together    = mu11 - mu00
                DDI         = together - A alone - B alone = mu11 - mu10 - mu01 + mu00
              DDI > 0: the combination is worse than its parts added up (synergistic harm);
              DDI < 0: better than additive (one drug offsets the other's harm, or the pair
              protects more than either alone); DDI = 0: the effects simply add.

A verdict is given only when the 95% interval excludes zero. The transformer results are the
seed ensemble when ensemble_seeds.py has been collected (its intervals include training
randomness), else the single run. Writes paper_outputs/tables/effect_scores.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_methods import TX, load, pick_tx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
OUTCOMES = {"kidney_failure": "KIDNEY FAILURE (cumulative incidence)",
            "kidney_failure_cs": "KIDNEY FAILURE (cause-specific)",
            "kidney_failure_or_death": "KIDNEY FAILURE OR DEATH",
            "nonrecovery_routine": "RENAL NON-RECOVERY, days 90-365 (routinely tested)"}
DEFAULT = ["kidney_failure", "nonrecovery_routine"]


def single_verdict(lo, hi) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return "protective" if hi < 0 else "harmful" if lo > 0 else "no clear effect"


def ddi_verdict(lo, hi) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return ("synergistic harm" if lo > 0 else "less than additive" if hi < 0 else "additive (no interaction)")


def pp(v, signed=True) -> str:
    return "      —" if not np.isfinite(v) else (f"{100 * v:+7.2f}" if signed else f"{100 * v:7.2f}")


def ci(est, lo, hi) -> str:
    if not np.isfinite(est):
        return f"{'not estimable':>24s}"
    return f"{100 * est:+6.2f} [{100 * lo:+6.2f}, {100 * hi:+6.2f}]"


def tidy_single(df: pd.DataFrame, method: str) -> pd.DataFrame:
    out = pd.DataFrame({"kind": "single", "method": method, "target": df["group"], "outcome": df["outcome"],
                        "population": df["population"], "n_exposed": df.get("n_treated"),
                        "frac_trimmed": df.get("frac_trimmed"), "ate": df["ate"], "ate_lo": df["ate_lo"],
                        "ate_hi": df["ate_hi"], "q": df.get("ate_q"), "note": df.get("note")})
    out["verdict"] = [single_verdict(lo, hi) for lo, hi in zip(out["ate_lo"], out["ate_hi"])]
    return out


def tidy_pair(df: pd.DataFrame, method: str) -> pd.DataFrame:
    out = pd.DataFrame({"kind": "pair", "method": method, "target": df["pair"], "outcome": df["outcome"],
                        "population": df["population"], "n_both": df.get("n_11"),
                        "frac_trimmed": df.get("frac_trimmed"), "a_alone": df.get("ate_a"),
                        "b_alone": df.get("ate_b"), "together": df.get("ate_both"), "ddi": df["ddi_ate"],
                        "ddi_lo": df["ddi_ate_lo"], "ddi_hi": df["ddi_ate_hi"], "q": df.get("ddi_ate_q"),
                        "note": df.get("note")})
    out["verdict"] = [ddi_verdict(lo, hi) for lo, hi in zip(out["ddi_lo"], out["ddi_hi"])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--outcome", nargs="*", choices=list(OUTCOMES), default=DEFAULT)
    ap.add_argument("--tx", choices=["auto", "tx", "txens"], default="auto")
    args = ap.parse_args()
    tx_name = pick_tx(args.tables, args.tx)
    tx_suffix, _, tx_label = TX[tx_name]

    frames = []
    for kind, file, tidy in (("single", "aki_single_ate", tidy_single), ("pair", "aki_ddi_ate", tidy_pair)):
        tx = load(args.tables, [f"{file}{tx_suffix}"])
        aipw = load(args.tables, [file, f"{file}_indicated"])
        if tx is None or aipw is None:
            print(f"(missing {file}{tx_suffix}.csv or {file}.csv — run merge_results.py)")
            continue
        key = "group" if kind == "single" else "pair"
        aipw = aipw.drop_duplicates([key, "outcome", "population"], keep="last")
        # AIPW rows only where the transformer has the same target and population
        aipw = aipw.merge(tx[[key, "outcome", "population"]].drop_duplicates(), on=[key, "outcome", "population"])
        frames += [tidy(tx, tx_label), tidy(aipw, "AIPW")]
    if not frames:
        raise SystemExit("nothing to score")
    allf = pd.concat(frames, ignore_index=True)
    allf = allf[allf["outcome"].isin(args.outcome)]

    print("Risk differences in percentage points: negative = protective, positive = harmful.\n"
          "Verdicts need the 95% interval to exclude 0.\n")
    for o in args.outcome:
        s = allf[(allf["outcome"] == o) & (allf["kind"] == "single")]
        if not s.empty:
            print("#" * 108)
            print(f"SINGLE DRUGS — {OUTCOMES[o]}:  ATE = risk with the drug − risk without it")
            print("#" * 108)
            print(f"{'drug':28s} {tx_label + ' ATE [95% CI]':>32s} {'':16s} {'AIPW ATE [95% CI]':>26s}")
            wide = s.pivot_table(index=["target", "population"], columns="method",
                                 values=["ate", "ate_lo", "ate_hi"], aggfunc="first")
            verd = s.pivot_table(index=["target", "population"], columns="method", values="verdict", aggfunc="first")
            for (t, pop) in wide.index:
                label = t if pop == "all" else f"{t} [{pop}]"
                cells = []
                for m in (tx_label, "AIPW"):
                    e = wide.get(("ate", m), pd.Series(dtype=float)).get((t, pop), np.nan)
                    lo = wide.get(("ate_lo", m), pd.Series(dtype=float)).get((t, pop), np.nan)
                    hi = wide.get(("ate_hi", m), pd.Series(dtype=float)).get((t, pop), np.nan)
                    v = verd.get(m, pd.Series(dtype=object)).get((t, pop), "")
                    cells.append(f"{ci(e, lo, hi)} {str(v or ''):16s}")
                print(f"{label:28s} {cells[0]}  {cells[1]}")
            print()
        pr = allf[(allf["outcome"] == o) & (allf["kind"] == "pair")]
        if not pr.empty:
            print("#" * 108)
            print(f"DRUG PAIRS — {OUTCOMES[o]}:  DDI = together − A alone − B alone")
            print("#" * 108)
            print(f"{'pair':34s} {'method':22s} {'A alone':>8s} {'B alone':>8s} {'together':>9s}  "
                  f"{'DDI [95% CI]':>26s}  verdict")
            for (t, pop), g in pr.groupby(["target", "population"], sort=True):
                label = t if pop == "all" else f"{t} [{pop}]"
                for _, r in g.sort_values("method", key=lambda c: c != tx_label).iterrows():
                    print(f"{label:34s} {r['method']:22s} {pp(r['a_alone'])} {pp(r['b_alone'])}  {pp(r['together'])}  "
                          f"{ci(r['ddi'], r['ddi_lo'], r['ddi_hi'])}  {r['verdict']}")
                    label = ""
            print()
    out = args.tables / "effect_scores.csv"
    allf.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
