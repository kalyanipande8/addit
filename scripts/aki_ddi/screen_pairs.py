"""Which drug-class pairs the all-pairs interaction screen can estimate (aggregate counts only).

    python scripts/aki_ddi/screen_pairs.py                 # screen the base classes
    python scripts/aki_ddi/screen_pairs.py --level all     # also the pairs with RAAS, DIURETIC, NEPHROTOXIC_ABX

The screen covers every pair of drug classes. Before any model runs, this counts, for every
pair, the patients in the four arms (neither, A only, B only, both) and their kidney-failure events, in the population the models
would use. A pair with a single-indication drug (run_ddi_analysis.INDICATED) is analysed in that
drug's population. A pair whose two indications conflict is left out, as the AIPW --indicated
runs leave it out; the transformer would otherwise fall back to the whole cohort.

Also left out:
- pairs whose classes share ingredients (RAAS with ACEI or ARB, DIURETIC with its components,
  K_SPARING with MRA), because their arms are not disjoint;
- calcineurin inhibitors, which have no workable population (run_ddi_analysis.py);
- classes exposed in fewer than --min_exposure_prev of the cohort, as in run_ddi_analysis.py.

The base classes are the single-drug targets that are not composites. --level all adds the
pairs involving RAAS, DIURETIC and NEPHROTOXIC_ABX, which overlap the base pairs they are built
from. A pair is screenable when each arm has at least --min_cell patients and the both arm has
at least --min_both_events kidney-failure events.

Writes, in --out ($AKI_DDI_OUT):
- aki_ddi_screen_pairs.csv: every pair with its counts, and why any pair was left out;
- aki_ddi_screen_targets.txt: the screenable pairs of the chosen level, one A:B per line, read
  by tx_targets.sh with TX_TARGET_SET=screen.
Prints the counts with 1-10 shown as <11.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ddi_analysis import (INDICATED, POPULATIONS, in_population, indicated_population,  # noqa: E402
                              outcome_arrays, outcome_rows)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
OUTCOME = "kidney_failure"
NO_POPULATION = {"CALCINEURIN_INH"}     # no transplant flag, so no comparable population
ARMS = ["neither", "A only", "B only", "both"]
SMALL = 11
# The 11 pre-specified pairs (tx_targets.sh), flagged in the screen.
PRESPECIFIED = {frozenset(p.split(":")) for p in (
    "NSAID:RAAS", "NSAID:DIURETIC", "RAAS:DIURETIC", "NSAID:PPI", "RAAS:BETA_BLOCKER", "STATIN:RAAS",
    "RAAS:SGLT2", "DIURETIC:SGLT2", "METFORMIN:RAAS", "RAAS:MRA", "PLATINUM_CHEMO:NSAID")}


def overlapping(spec: dict, a: str, b: str) -> bool:
    """The arms are not disjoint when one class is built from the other or they share codes."""
    parts = lambda g: set(spec[g].get("composed_of") or [])  # noqa: E731
    return b in parts(a) or a in parts(b) or bool(set(spec[a]["codes"]) & set(spec[b]["codes"]))


def population(pair: tuple[str, str]) -> str | None:
    """'all', the indicated population, or None when the two indications conflict."""
    if not any(g in INDICATED for g in pair):
        return "all"
    return indicated_population(pair)


def masked(v: int) -> str:
    return f"<{SMALL}" if 0 < v < SMALL else f"{v:,}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--level", choices=["base", "all"], default="base",
                    help="base: pairs of base classes; all: also pairs with a composite class")
    ap.add_argument("--min_cell", type=int, default=25, help="Minimum patients in each of the four arms")
    ap.add_argument("--min_both_events", type=int, default=10,
                    help="Minimum kidney-failure events among patients on both drugs")
    ap.add_argument("--min_exposure_prev", type=float, default=0.005)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    spec = json.loads(args.groups.read_text())
    names = set(pq.read_schema(args.cohort).names)
    wanted = [f"exp_{g}" for g in spec] + [f"atrisk_{OUTCOME}", f"y_{OUTCOME}", "index_year",
                                           "cm_diabetes", "cm_heart_failure", "cm_cancer"]
    df = pd.read_parquet(args.cohort, columns=[c for c in wanted if c in names])
    classes = sorted(g for g in spec if f"exp_{g}" in df.columns and g not in NO_POPULATION)
    composite = {g for g in classes if spec[g].get("composed_of")}
    prev = {g: df[f"exp_{g}"].mean() for g in classes}
    sub = outcome_rows(df, OUTCOME)
    if sub is None:
        raise SystemExit(f"the cohort has no {OUTCOME} outcome")
    y_all, _ = outcome_arrays(sub, OUTCOME)
    sub = sub.assign(_y=y_all)

    rows = []
    for a, b in combinations(classes, 2):
        row = {"pair": f"{a}:{b}", "level": "combined" if {a, b} & composite else "base",
               "prespecified": frozenset((a, b)) in PRESPECIFIED, "left out": "", "detail": ""}
        pop = population((a, b))
        low = [g for g in (a, b) if prev[g] < args.min_exposure_prev]
        if overlapping(spec, a, b):
            row["left out"] = "classes share ingredients"
        elif low:
            row["left out"], row["detail"] = f"below {args.min_exposure_prev:.1%} exposure", ", ".join(low)
        elif pop is None:
            row["left out"], row["detail"] = "conflicting indications", f"{INDICATED[a]}, {INDICATED[b]}"
        else:
            base = sub if pop == "all" else in_population(sub, pop)
            arm = base[f"exp_{a}"].astype(int).to_numpy() + 2 * base[f"exp_{b}"].astype(int).to_numpy()
            g = pd.DataFrame({"arm": arm, "y": base["_y"].to_numpy()}).groupby("arm")["y"]
            n, ev = g.size().reindex(range(4), fill_value=0), g.sum().reindex(range(4), fill_value=0)
            row["population"] = pop if pop == "all" else POPULATIONS[pop][0]
            for k, name in enumerate(ARMS):
                row[f"n {name}"], row[f"events {name}"] = int(n[k]), int(ev[k])
            if n.min() < args.min_cell:
                row["left out"] = f"an arm below {args.min_cell} patients"
            elif ev[3] < args.min_both_events:
                row["left out"] = f"fewer than {args.min_both_events} events on both drugs"
        rows.append(row)
    t = pd.DataFrame(rows)
    t["screenable"] = t["left out"] == ""
    args.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out / "aki_ddi_screen_pairs.csv", index=False)
    chosen = t[t["screenable"] & ((t["level"] == "base") if args.level == "base" else True)]
    (args.out / "aki_ddi_screen_targets.txt").write_text("".join(f"{p}\n" for p in chosen["pair"]))

    print(f"{len(classes)} classes ({len(classes) - len(composite)} base, {len(composite)} combined: "
          f"{', '.join(sorted(composite))}); {len(t)} pairs; kidney failure at risk: {len(sub):,}")
    print("\nPairs by level and outcome of the check:")
    print(pd.crosstab(t["left out"].replace("", "screenable"), t["level"], margins=True).to_string())
    print(f"\nScreen ({args.level}): {len(chosen)} pairs written to {args.out / 'aki_ddi_screen_targets.txt'}"
          f" ({int(chosen['prespecified'].sum())} of them pre-specified)\n")
    if chosen.empty:
        return
    show = chosen.sort_values("n both", ascending=False)
    cols = [f"n {a}" for a in ARMS] + [f"events {a}" for a in ARMS]
    out = show[["pair", "population"]].copy()
    for c in cols:
        out[c] = show[c].astype(int).map(masked)
    out["pre"] = show["prespecified"].map({True: "*", False: ""})
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
