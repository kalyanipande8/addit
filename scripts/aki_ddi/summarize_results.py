"""Readable summary of the single-drug and drug-pair results tables.

Prints every drug (or pair) against the views of the same outcome side by side. For kidney
failure that is cumulative incidence, cause-specific, and the or-death composite, because an
effect that appears in only one of them is usually an artifact of differential mortality
rather than a drug effect. Renal non-recovery (days 90-365), the short-term outcome, is shown
among the re-tested, weighted to everyone eligible, and in routinely tested patients, because
who gets a follow-up creatinine can itself depend on the drugs.

Each table is printed once per adjustment set found: the engineered covariates, and the
transformer representation Phi (files with a _phi suffix), so the two can be compared.

    python scripts/aki_ddi/merge_results.py        # first: stitch the per-outcome files
    python scripts/aki_ddi/summarize_results.py
    python scripts/aki_ddi/summarize_results.py --outcome kidney_failure --adjust phi
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

# (key, title, views) — key is what --outcome matches.
FAMILIES = [
    ("nonrecovery", "RENAL NON-RECOVERY, days 90-365 (short term)",
     ["nonrecovery", "nonrecovery_ipw", "nonrecovery_routine"]),
    ("kidney_failure", "KIDNEY FAILURE (long term)",
     ["kidney_failure", "kidney_failure_cs", "kidney_failure_or_death"]),
    ("hf", "NEW HEART FAILURE, days 90-820 (long term)", ["hf", "hf_cs", "hf_or_death"]),
    ("mace", "MACE (acute CV events)", ["mace", "mace_cs", "mace_or_death"]),
    ("negative_controls", "NEGATIVE CONTROLS (no drug should affect these; non-zero = leftover confounding)",
     ["nc_seborrheic_keratosis", "nc_ingrown_nail", "nc_lipoma"]),
    ("negative_controls_common", "COMMON NEGATIVE CONTROLS (as above, with higher baseline risk)",
     ["nc_cataract", "nc_cerumen", "nc_refraction", "nc_foot_tinea", "nc_corns_callus", "nc_any"]),
    ("cvd", "CVD (incl. HF)", ["cvd", "cvd_cs", "cvd_or_death"]),
]
VIEW_LABEL = {"": "CIF", "_cs": "cause-specific", "_or_death": "or-death"}
# Non-recovery views: who the estimate is for (see MEASURED_OUTCOMES in run_ddi_analysis.py).
RECOVERY_LABEL = {"nonrecovery": "re-tested only", "nonrecovery_ipw": "weighted, all",
                  "nonrecovery_routine": "routinely tested"}

# How each results table names its columns.
KINDS = {
    "single": dict(title="SINGLE DRUG (exposed vs not exposed)", key="group", n="n_treated",
                   n_label="n exp", est="ate", p="ate_p", q="ate_q"),
    "pairs": dict(title="DRUG PAIRS (interaction contrast)", key="pair", n="n_11",
                  n_label="n11", est="ddi_ate", p="ddi_ate_p", q="ddi_ate_q"),
}
FILES = {"single": "aki_single_ate", "pairs": "aki_ddi_ate"}
ADJUST = {"engineered": "", "phi": "_phi",
          # single-indication drugs, each in its own population (run_*.py --indicated)
          "engineered_indicated": "_indicated", "phi_indicated": "_phi_indicated",
          # the main estimator: Dragonnet-style transformer (run_transformer_causal.py)
          "transformer": "_tx"}
HEADER = {"engineered": "engineered adjustment", "phi": "phi adjustment",
          "engineered_indicated": "engineered adjustment, indicated populations",
          "phi_indicated": "phi adjustment, indicated populations",
          "transformer": "transformer causal estimator (doubly robust)"}


def stars(q: float) -> str:
    if not np.isfinite(q):
        return ""
    return "***" if q < 0.01 else "**" if q < 0.05 else "*" if q < 0.10 else ""


def view_label(family: str, view: str) -> str:
    if family == "nonrecovery":
        return RECOVERY_LABEL.get(view, view)
    if family == "negative_controls":
        return view.removeprefix("nc_").replace("_", " ")
    return VIEW_LABEL.get(view[len(family):], view)


def print_table(df: pd.DataFrame, kind: str, header: str, only: str | None, sort: str) -> None:
    k = KINDS[kind]
    if only:   # one outcome family: its rows only, and nothing at all if the table has none
        df = df[df["outcome"].isin(next(v for f, _, v in FAMILIES if f == only))]
        if df.empty:
            return
    est = df[df[k["est"]].notna()]
    skipped = df[df[k["est"]].isna()]
    print("#" * 104)
    print(f"{k['title']} — {header}   ({len(est)} estimated, {len(skipped)} not estimable)")
    print("#" * 104)

    for family, title, views in FAMILIES:
        if only and only != family:
            continue
        views = [v for v in views if v in set(est["outcome"])]
        if not views:
            continue
        sub = est[est["outcome"].isin(views)]
        print(f"{title}")
        pops = (sub["population"].fillna("all") if "population" in sub.columns
                else pd.Series("all", index=sub.index))
        labels = {key: str(key) if pop == "all" else f"{key} [{pop}]"
                  for key, pop in zip(sub[k["key"]], pops)}
        width = max(26, *(len(v) for v in labels.values()))
        print(f"{'':{width}s} {k['n_label']:>8s} {'trim%':>6s} "
              + " ".join(f"{view_label(family, v):>21s}" for v in views))
        print("-" * 104)
        rows = sub[sub["outcome"] == views[0]].sort_values(
            k["q"] if sort == "q" else k["est"], na_position="last", ascending=sort == "q")
        for _, row in rows.iterrows():
            cells = []
            for v in views:
                r = sub[(sub["outcome"] == v) & (sub[k["key"]] == row[k["key"]])]
                if r.empty:
                    cells.append(f"{'—':>21s}")
                    continue
                r = r.iloc[0]
                cells.append(f"{r[k['est']]:+8.4f} {stars(r[k['q']]):<3s}{r[k['p']]:9.3g}")
            print(f"{labels[row[k['key']]]:{width}s} {int(row[k['n']]):>8,d} "
                  f"{100 * row['frac_trimmed']:>5.0f}% " + " ".join(cells))
        print()

    if not skipped.empty:
        print("not estimable (positivity / support):")
        for name, grp in skipped.groupby(k["key"]):
            print(f"  {str(name):30s} {', '.join(sorted(grp['outcome']))}: {grp.iloc[0]['note']}")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--outcome", default=None, choices=[f[0] for f in FAMILIES],
                    help="Restrict to one outcome family")
    ap.add_argument("--adjust", choices=[*ADJUST, "all"], default="all")
    ap.add_argument("--kind", choices=["single", "pairs", "all"], default="all")
    ap.add_argument("--sort", choices=["q", "effect"], default="q")
    args = ap.parse_args()

    found = False
    for kind in (["single", "pairs"] if args.kind == "all" else [args.kind]):
        for adj in (list(ADJUST) if args.adjust == "all" else [args.adjust]):
            path = args.tables / f"{FILES[kind]}{ADJUST[adj]}.csv"
            if not path.exists():
                if (adj.endswith("_indicated") or adj == "transformer") and args.adjust == "all":
                    continue   # optional analysis; only mention it when asked for by name
                print(f"(no {path.name} — run merge_results.py, or that job has not finished)\n")
                continue
            found = True
            print_table(pd.read_csv(path), kind, HEADER[adj], args.outcome, args.sort)
    if not found:
        raise SystemExit(f"no results tables in {args.tables}")

    print("effects are risk differences (0.01 = 1 percentage point); columns show estimate, "
          "BH-FDR stars, p")
    print("stars: *** q<0.01  ** q<0.05  * q<0.10 (BH-FDR within outcome)")
    print("A kidney-failure effect is only believable if it points the same way in all three "
          "columns.")


if __name__ == "__main__":
    main()
