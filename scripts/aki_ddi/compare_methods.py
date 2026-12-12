"""Transformer causal estimator versus the AIPW baseline, drug by drug and pair by pair.

    python scripts/aki_ddi/merge_results.py         # first: the merged tables
    python scripts/aki_ddi/compare_methods.py
    python scripts/aki_ddi/compare_methods.py --outcome kidney_failure --kind pairs

For every target the transformer estimated, this puts its effect beside the AIPW estimate for
the same target, outcome and population (whole cohort, or the drug's indicated population),
with both intervals, BH-FDR stars and the share each method trimmed, then summarises agreement
per outcome: same sign, overlapping intervals, both significant in the same direction, and the
typical size of the gap. Effects are shown in percentage points.

Negative-control outcomes (seborrheic keratosis, ingrown nail, lipoma), when both methods have
estimated them, come last: no drug should change them, so whichever method's estimates sit
closer to zero is leaving less confounding behind. That, not agreement, is the evidence for
preferring one method's estimates where the two disagree.

The two estimates usually describe different overlap populations (the transformer trims more),
so part of any gap is the population, not the method. When compare_same_population.py has been
run, its results are added: both methods on the patients both keep, and how much of the gap
that removes.

--tx picks the transformer results: the seed ensemble (ensemble_seeds.py; tables with the
_txens suffix and method_comparison_common_ens.csv) when it exists, else the single run.

The drug pairs are reported on their overlap population without the trimmed-share limit, so
their AIPW column comes from aki_ddi_ate_samepop<_ens>.csv when it exists: AIPW refitted by
compare_same_population.py exactly as the AIPW sweep fits it, under the same rule. Otherwise it
is the sweep's own tables, which keep the 40% limit. Single drugs use the sweep, or, where
there is none (the dose-aware analysis's own tables directory), aki_single_ate_samepop<_ens>.csv.

--kind dose compares the dose-response targets (high versus low use among users): the
transformer's aki_dose_ate_txens.csv beside AIPW's aki_dose_ate.csv, which
compare_same_population.py --collect writes from its runs on those targets, with the
same-population columns from method_comparison_dose<_ens>.csv. --kind pair_dose does the same
for the dose x drug targets (NSAID@dose:RAAS: B's effect at high versus low dose of A):
aki_ddi_dose_ate_txens.csv beside aki_ddi_dose_ate.csv, with method_comparison_pair_dose<_ens>.csv.

Writes paper_outputs/tables/method_comparison.csv (aggregates only): every kind and outcome, since
te_performance.py reads it; --kind and --outcome only choose what is printed.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_results import stars  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
NC_RARE = ["nc_seborrheic_keratosis", "nc_ingrown_nail", "nc_lipoma"]
NC_COMMON = ["nc_cataract", "nc_cerumen", "nc_refraction", "nc_foot_tinea", "nc_corns_callus"]
# The eight negative controls that are counted. nc_any, the first code from any of them, is their
# union: it is reported, but counting it too would count a pair's biased control twice (fixed
# 2026-11-27).
NEGATIVE_CONTROLS = NC_RARE + NC_COMMON
NC_UNION = "nc_any"
NC_SETS = [("all eight", NEGATIVE_CONTROLS), ("rare three", NC_RARE), ("common five", NC_COMMON)]
OUTCOMES = ["kidney_failure", "kidney_failure_cs", "kidney_failure_or_death", "nonrecovery_routine",
            "hf", "hf_cs", "hf_or_death", *NEGATIVE_CONTROLS, NC_UNION]
LABEL = {"kidney_failure": "KIDNEY FAILURE (cumulative incidence)",
         "kidney_failure_cs": "KIDNEY FAILURE (cause-specific)",
         "kidney_failure_or_death": "KIDNEY FAILURE OR DEATH",
         "nonrecovery_routine": "RENAL NON-RECOVERY, days 90-365 (routinely tested)",
         "hf": "NEW HEART FAILURE, days 90-820 (cumulative incidence)",
         "hf_cs": "NEW HEART FAILURE (cause-specific)",
         "hf_or_death": "NEW HEART FAILURE OR DEATH",
         "nc_seborrheic_keratosis": "NEGATIVE CONTROL: seborrheic keratosis (true effect 0)",
         "nc_ingrown_nail": "NEGATIVE CONTROL: ingrown nail (true effect 0)",
         "nc_lipoma": "NEGATIVE CONTROL: lipoma (true effect 0)",
         "nc_cataract": "NEGATIVE CONTROL: cataract (true effect 0)",
         "nc_cerumen": "NEGATIVE CONTROL: impacted cerumen (true effect 0)",
         "nc_refraction": "NEGATIVE CONTROL: refraction disorder (true effect 0)",
         "nc_foot_tinea": "NEGATIVE CONTROL: tinea of the nail or foot (true effect 0)",
         "nc_corns_callus": "NEGATIVE CONTROL: corns and callosities (true effect 0)",
         "nc_any": "NEGATIVE CONTROL: any of the eight (true effect 0)"}
KIND = {"single": dict(file="aki_single_ate", key="group", est="ate", n="n_treated", title="SINGLE DRUGS"),
        "pairs": dict(file="aki_ddi_ate", key="pair", est="ddi_ate", n="n_11",
                      title="DRUG PAIRS (interaction contrast)"),
        "dose": dict(file="aki_dose_ate", key="group", est="ate", n="n_treated",
                     title="DOSE-RESPONSE (high vs low use among users)"),
        "pair_dose": dict(file="aki_ddi_dose_ate", key="pair", est="ddi_ate", n="n_11",
                          title="DOSE x DRUG INTERACTION (B's effect at high minus low dose of A, among A's users)")}
# The same-population file compare_same_population.py --collect writes for each kind.
COMMON_FILE = {"single": "common", "pairs": "common", "dose": "dose", "pair_dose": "pair_dose"}


def load(tables: Path, names: list[str]) -> pd.DataFrame | None:
    frames = [pd.read_csv(tables / f"{n}.csv") for n in names if (tables / f"{n}.csv").exists()]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    if "population" not in df.columns:
        df["population"] = "all"
    df["population"] = df["population"].fillna("all")
    return df


TX = {"tx": ("_tx", "", "transformer"), "txens": ("_txens", "_ens", "transformer ensemble")}


def pick_tx(tables: Path, choice: str) -> str:
    if choice != "auto":
        return choice
    # Any kind's ensemble table will do: the all-pairs screen's tables directory has pairs only.
    return "txens" if any((tables / f"{k['file']}_txens.csv").exists() for k in KIND.values()) else "tx"


def aipw_source(tables: Path, kind: str, tx_name: str) -> list[str]:
    """The AIPW tables for a kind: for pairs, AIPW refitted under the transformer run's trimming
    rule (compare_same_population.py --collect) when it exists; for single drugs the AIPW sweep,
    or that refit where there is no sweep; otherwise the sweep's tables."""
    k = KIND[kind]
    sweep = [k["file"], f"{k['file']}_indicated"]
    samepop = f"{k['file']}_samepop{TX[tx_name][1]}"
    has = (tables / f"{samepop}.csv").exists()
    if kind == "pairs" and has:
        return [samepop]
    if kind == "single" and has and not (tables / f"{k['file']}.csv").exists():
        return [samepop]
    return sweep


def side_by_side(tables: Path, kind: str, tx_name: str = "tx", quiet: bool = False) -> pd.DataFrame | None:
    k = KIND[kind]
    tx = load(tables, [f"{k['file']}{TX[tx_name][0]}"])
    aipw = load(tables, aipw_source(tables, kind, tx_name))
    if tx is None:
        if not quiet:
            print(f"(no {k['file']}{TX[tx_name][0]}.csv — collect the transformer results, then merge_results.py)")
        return None
    if aipw is None:
        how = (f"run compare_same_population.py on the {kind} targets, then --collect"
               if kind in ("dose", "pair_dose") else "the AIPW tables are missing; run merge_results.py")
        if not quiet:
            print(f"(no {k['file']}.csv — {how})")
        return None
    est = k["est"]
    cols = {k["key"]: "target", "outcome": "outcome", "population": "population", k["n"]: "n_exposed",
            est: "est", f"{est}_lo": "lo", f"{est}_hi": "hi", f"{est}_p": "p", f"{est}_q": "q",
            "frac_trimmed": "trim", "note": "note"}
    pick = lambda df, tag: (df[[c for c in cols if c in df.columns]].rename(columns=cols)  # noqa: E731
                            .drop_duplicates(["target", "outcome", "population"], keep="last")
                            .rename(columns=lambda c: c if c in ("target", "outcome", "population")
                                    else f"{tag}_{c}"))
    df = pick(tx, "tx").merge(pick(aipw, "aipw"), on=["target", "outcome", "population"], how="left",
                              indicator="aipw_run")
    df["aipw_run"] = df["aipw_run"] == "both"  # False: AIPW has no row (not run), not merely not estimable
    df.insert(0, "kind", kind)
    both = df["tx_est"].notna() & df["aipw_est"].notna()
    df["diff"] = np.where(both, df["tx_est"] - df["aipw_est"], np.nan)
    df["same_sign"] = np.where(both, np.sign(df["tx_est"]) == np.sign(df["aipw_est"]), np.nan)
    df["ci_overlap"] = np.where(both, (df["tx_lo"] <= df["aipw_hi"]) & (df["aipw_lo"] <= df["tx_hi"]), np.nan)
    sig = lambda tag: (df[f"{tag}_q"] < 0.05) if f"{tag}_q" in df.columns else (df[f"{tag}_p"] < 0.05)  # noqa: E731
    df["both_sig_same"] = np.where(both, sig("tx") & sig("aipw") & (df["same_sign"] == 1), np.nan)
    df["sig_opposite"] = np.where(both, sig("tx") & sig("aipw") & (df["same_sign"] == 0), np.nan)
    return df


def add_common(df: pd.DataFrame, tables: Path, tx_name: str = "tx", kind: str = "single") -> pd.DataFrame:
    path = tables / f"method_comparison_{COMMON_FILE[kind]}{TX[tx_name][1]}.csv"
    if not path.exists():
        return df
    c = pd.read_csv(path)
    keep = ["target", "outcome", "population", "frac_kept_both", "tx_own_est", "tx_common_est",
            "tx_common_lo", "tx_common_hi", "aipw_common_est", "aipw_common_lo", "aipw_common_hi",
            "tx_common_note", "aipw_common_note"]
    df = df.merge(c[[k for k in keep if k in c.columns]], on=["target", "outcome", "population"], how="left")
    df["diff_common"] = df["tx_common_est"] - df["aipw_common_est"]
    # The heads must be the ones the main transformer table came from.
    df["heads_match"] = np.isclose(df["tx_own_est"], df["tx_est"], rtol=0, atol=1e-9) | \
        (df["tx_own_est"].isna() & df["tx_est"].isna())
    return df


def pct(v) -> str:
    return f"{100 * v:3.0f}%" if np.isfinite(v) else "   —"


def pp(est, lo, hi) -> str:
    if not np.isfinite(est):
        return f"{'not estimable':>22s}"
    return f"{100 * est:+6.2f} [{100 * lo:+6.2f},{100 * hi:+6.2f}]"


def print_kind(df: pd.DataFrame, kind: str, outcomes: list[str], tx_label: str = "transformer") -> None:
    common = "aipw_common_est" in df.columns
    print("#" * 118)
    print(f"{KIND[kind]['title']}: {tx_label} (main) vs AIPW (baseline), effects in percentage points")
    print("#" * 118)
    for o in outcomes:
        sub = df[df["outcome"] == o]
        if sub.empty:
            continue
        print(LABEL.get(o, o))
        labels = [t if p == "all" else f"{t} [{p}]" for t, p in zip(sub["target"], sub["population"])]
        width = max(24, *(len(s) for s in labels))
        head = (f"{'':{width}s} {'transformer':>22s}     {'trim':>4s}  {'AIPW':>22s}     {'trim':>4s}  "
                f"{'agree':6s}")
        if common:
            head += f" {'both on common patients (tx | AIPW)':>38s}"
        print(head)
        print("-" * len(head))
        for label, (_, r) in sorted(zip(labels, sub.iterrows()), key=lambda t: t[0]):
            agree = ("" if not np.isfinite(r["diff"]) else
                     "OPP!" if r["sig_opposite"] == 1 else
                     "both" if r["both_sig_same"] == 1 else
                     "sign" if r["same_sign"] == 1 else "diff")
            aipw = (pp(r.get('aipw_est', np.nan), r.get('aipw_lo', np.nan), r.get('aipw_hi', np.nan))
                    if r["aipw_run"] else f"{'not run':>22s}")
            line = (f"{label:{width}s} {pp(r['tx_est'], r['tx_lo'], r['tx_hi'])} {stars(r.get('tx_q', np.nan)):3s} "
                    f"{pct(r['tx_trim'])}  {aipw} "
                    f"{stars(r.get('aipw_q', np.nan)):3s} {pct(r.get('aipw_trim', np.nan))}  {agree:6s}")
            if common:
                ce, ca = r.get("tx_common_est", np.nan), r.get("aipw_common_est", np.nan)
                line += (f" {'—':>38s}" if not (np.isfinite(ce) and np.isfinite(ca)) else
                         f" {100 * ce:+6.2f} | {100 * ca:+6.2f}  ({100 * r['frac_kept_both']:.0f}% kept)")
            print(line)
        print()
    print("agree: both = significant (q<0.05) in the same direction in both; sign = same direction; "
          "diff = opposite signs, neither pair significant; OPP! = significant in opposite directions")
    print()


def agreement(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (kind, o), g in df.groupby(["kind", "outcome"], sort=False):
        both = g[g["diff"].notna()]
        row = {"kind": kind, "outcome": o, "transformer estimated": int(g["tx_est"].notna().sum()),
               "both estimated": len(both)}
        if len(both):
            row.update({"same sign": f"{both['same_sign'].mean():.0%}",
                        "CIs overlap": f"{both['ci_overlap'].mean():.0%}",
                        "both sig, same dir": int(both["both_sig_same"].sum()),
                        "sig, opposite": int(both["sig_opposite"].sum()),
                        "corr": f"{both['tx_est'].corr(both['aipw_est']):.2f}" if len(both) > 2 else "",
                        "median |gap| pp": f"{100 * both['diff'].abs().median():.2f}"})
            if "diff_common" in both.columns and both["diff_common"].notna().any():
                row["median |gap| same patients pp"] = f"{100 * both['diff_common'].abs().median():.2f}"
        rows.append(row)
    return pd.DataFrame(rows).fillna("")


def negative_control_bias(df: pd.DataFrame) -> pd.DataFrame | None:
    """Per kind and method, over targets and negative-control outcomes both methods estimated:
    the mean absolute and signed estimate, and how many are significant. All true effects are
    zero. Kinds are kept apart: a dose contrast among users is not a drug-versus-no-drug one."""
    rows = []
    for (kind, g), (nc_set, outcomes) in ((kg, s) for kg in df.groupby("kind", sort=False) for s in NC_SETS):
        nc = g[g["outcome"].isin(outcomes) & g["diff"].notna()]
        if nc.empty:
            continue
        for label, est, q, p in [("transformer", "tx_est", "tx_q", "tx_p"), ("AIPW", "aipw_est", "aipw_q", "aipw_p")]:
            sig = (nc[q] if q in nc.columns else nc[p]) < 0.05
            rows.append({"kind": kind, "negative controls": nc_set, "method": label, "estimates": len(nc),
                         "mean |effect| pp": f"{100 * nc[est].abs().mean():.3f}",
                         "mean effect pp": f"{100 * nc[est].mean():+.3f}",
                         "significant (q<0.05)": f"{int(sig.sum())} of {len(nc)}"})
        if "tx_common_est" in nc.columns and nc["tx_common_est"].notna().any():
            both = nc[nc["tx_common_est"].notna() & nc["aipw_common_est"].notna()]
            for label, est in [("transformer, common patients", "tx_common_est"),
                               ("AIPW, common patients", "aipw_common_est")]:
                rows.append({"kind": kind, "negative controls": nc_set, "method": label, "estimates": len(both),
                             "mean |effect| pp": f"{100 * both[est].abs().mean():.3f}",
                             "mean effect pp": f"{100 * both[est].mean():+.3f}", "significant (q<0.05)": ""})
    return pd.DataFrame(rows) if rows else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--kind", choices=[*KIND, "all"], default="all")
    ap.add_argument("--outcome", choices=OUTCOMES, default=None)
    ap.add_argument("--tx", choices=["auto", "tx", "txens"], default="auto",
                    help="Transformer results: single run (tx), seed ensemble (txens), or the ensemble if present")
    args = ap.parse_args()
    outcomes = [args.outcome] if args.outcome else OUTCOMES
    tx_name = pick_tx(args.tables, args.tx)
    print(f"transformer results: {TX[tx_name][2]}")
    for kind in ("single", "pairs"):
        src = aipw_source(args.tables, kind, tx_name)
        label = (f"{src[0]}.csv (refitted under the transformer run's rule)" if "_samepop" in src[0]
                 else "the AIPW sweep" + (" (40% limit)" if kind == "pairs" else ""))
        print(f"AIPW, {'drug pairs' if kind == 'pairs' else 'single drugs'}: {label}")
    print()

    # Every kind and outcome goes into method_comparison.csv, which te_performance.py reads;
    # --kind and --outcome only choose what is printed.
    kinds = list(KIND) if args.kind == "all" else [args.kind]
    frames = []
    for kind in KIND:
        df = side_by_side(args.tables, kind, tx_name, quiet=kind not in kinds)
        if df is None:
            continue
        df = add_common(df, args.tables, tx_name, kind)
        if kind in kinds:
            print_kind(df, kind, outcomes, TX[tx_name][2])
        frames.append(df)
    if not frames:
        raise SystemExit("nothing to compare")
    allf = pd.concat(frames, ignore_index=True)
    out = args.tables / "method_comparison.csv"
    allf.to_csv(out, index=False)
    shown = allf[allf["kind"].isin(kinds) & allf["outcome"].isin(outcomes)]
    if shown.empty:
        raise SystemExit(f"nothing to compare for --kind {args.kind} (wrote {out})")
    if "heads_match" in shown.columns:
        bad = shown[shown["tx_own_est"].notna() & ~shown["heads_match"]]
        if len(bad):
            print(f"WARNING: {len(bad)} rows where the saved heads do not reproduce the main transformer "
                  "table — the same-population columns come from a different run:")
            print(bad[["kind", "target", "outcome", "tx_est", "tx_own_est"]].to_string(index=False))
            print()
    print("AGREEMENT BY OUTCOME")
    print(agreement(shown).to_string(index=False))
    nc = negative_control_bias(shown)
    if nc is not None:
        print("\nNEGATIVE CONTROLS: leftover confounding by method (true effects are all 0; smaller is better)")
        print(nc.to_string(index=False))
    elif not shown["outcome"].isin(NEGATIVE_CONTROLS).any():
        print("\n(no transformer negative-control estimates yet: run job 10 with --outcome_groups ... "
              "negative_controls --extra_outcomes aki_ddi_negative_controls.parquet)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
