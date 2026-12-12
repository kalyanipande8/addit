"""Compare a rebuilt cohort with the one it replaces (aggregate counts only).

    python scripts/aki_ddi/compare_cohorts.py --old <cohort.parquet> --new <cohort.next.parquet> \
        --groups <aki_ddi_ingredient_groups.json> [--ok <marker file>]

The exposure fix of 2026-11-26 (26_rebuild_exposures.slurm) rebuilds the cohort from a new
medication extract. Only the medication-derived columns (exposure flags, start counts, dose
features) may change: the transformer's sequences are aligned to the cohort's row order, and every
outcome, covariate and label must stay as it was. This checks that, prints each class's exposure
prevalence before and after, and lists the base classes that share ingredients (pairs that do are
left out of the screen). It passes, and writes --ok, only when the patients and their order are
identical, no other column changed, and the only base classes sharing ingredients are
K_SPARING and MRA.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MED_PREFIXES = ("exp_", "nstarts_", "hasdose_", "nfills_", "dose_")
EXPECTED_SHARED = {frozenset({"K_SPARING", "MRA"})}


def n(x: int) -> str:
    return "<11" if 0 < x < 11 else f"{x:,}"


def differ(a: pd.Series, b: pd.Series) -> int:
    """Rows where the two columns disagree, counting NaN = NaN as equal."""
    av, bv = a.to_numpy(), b.to_numpy()
    try:
        both_nan = pd.isna(av) & pd.isna(bv)
    except TypeError:
        both_nan = np.zeros(len(av), bool)
    return int((~((av == bv) | both_nan)).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--ok", type=Path, default=None, help="Marker file written when the check passes")
    ap.add_argument("--may_change", nargs="*", default=[],
                    help="Column-name prefixes a deliberate change may alter or add (reported, not failed)")
    args = ap.parse_args()
    if args.ok is not None and args.ok.exists():
        args.ok.unlink()

    problems: list[str] = []
    old_cols, new_cols = pq.read_schema(args.old).names, pq.read_schema(args.new).names
    only_old = [c for c in old_cols if c not in new_cols]
    only_new = [c for c in new_cols if c not in old_cols]
    for label, cols in (("only in the old cohort", only_old), ("only in the new cohort", only_new)):
        if cols:
            print(f"columns {label}: {', '.join(cols)}")
            other = [c for c in cols if not c.startswith(MED_PREFIXES + tuple(args.may_change))]
            if other:
                problems.append(f"non-medication columns {label}: {', '.join(other)}")

    ids_old = pd.read_parquet(args.old, columns=["patient_id"])["patient_id"]
    ids_new = pd.read_parquet(args.new, columns=["patient_id"])["patient_id"]
    print(f"patients: old {len(ids_old):,}, new {len(ids_new):,}")
    if len(ids_old) != len(ids_new) or not (ids_old.to_numpy() == ids_new.to_numpy()).all():
        problems.append("the patients or their order differ (the sequences are aligned to this order)")

    common = [c for c in old_cols if c in new_cols and c != "patient_id"]
    changed_other: list[str] = []
    changed_med: dict[str, int] = {}
    changed_expected: dict[str, tuple] = {}
    may = tuple(args.may_change)
    if not problems:
        for i in range(0, len(common), 40):            # a block of columns at a time
            block = common[i:i + 40]
            a, b = pd.read_parquet(args.old, columns=block), pd.read_parquet(args.new, columns=block)
            for c in block:
                d = differ(a[c], b[c])
                if not d:
                    continue
                if c.startswith(MED_PREFIXES):
                    changed_med[c] = d
                elif may and c.startswith(may):
                    binary = pd.api.types.is_bool_dtype(a[c]) or set(pd.unique(a[c].dropna())) <= {0, 1}
                    changed_expected[c] = (d, (int(a[c].fillna(0).astype(int).sum()),
                                               int(b[c].fillna(0).astype(int).sum())) if binary else None)
                else:
                    changed_other.append(f"{c} ({n(d)} rows)")
    if changed_other:
        problems.append("non-medication columns changed: " + ", ".join(changed_other))
    print(f"medication-derived columns changed: {len(changed_med)} of "
          f"{sum(c.startswith(MED_PREFIXES) for c in common)}")
    if changed_expected:
        print("deliberately changed columns (rows changed; for 0/1 columns: count old -> new):")
        for c, (d, sums) in changed_expected.items():
            print(f"  {c:<34} {n(d):>9} rows" + (f"   {n(sums[0])} -> {n(sums[1])}" if sums else ""))

    groups = json.loads(args.groups.read_text())
    exp = sorted(c for c in common if c.startswith("exp_") and not c.startswith(("exp_pre_", "exp_post_")))
    if exp:
        a, b = pd.read_parquet(args.old, columns=exp), pd.read_parquet(args.new, columns=exp)
        N = len(a)
        print("\nexposure in the year before the AKI   old -> new (change)")
        for c in exp:
            o, w = int(a[c].sum()), int(b[c].sum())
            print(f"  {c[4:]:<18} {n(o):>9} ({100 * o / N:4.1f}%) -> {n(w):>9} ({100 * w / N:4.1f}%)   "
                  f"{'+' if w >= o else ''}{100 * (w - o) / max(o, 1):.1f}%")

    print("\ningredients, for the classes the fix changed:")
    for g in ("THIAZIDE", "NSAID", "LOOP_DIURETIC", "K_SPARING"):
        if g in groups:
            print(f"  {g}: {', '.join(sorted(set(groups[g]['ingredients'].values())))}")

    base = [g for g, s in groups.items() if not s.get("composed_of") and g != "CALCINEURIN_INH"]
    shared = {frozenset((x, y)) for x, y in combinations(base, 2)
              if set(groups[x]["codes"]) & set(groups[y]["codes"])}
    print("\nbase classes sharing ingredients: "
          + (", ".join("+".join(sorted(s)) for s in sorted(shared, key=sorted)) or "none"))
    if shared != EXPECTED_SHARED:
        problems.append(f"shared ingredients changed (expected only K_SPARING+MRA): "
                        f"{sorted('+'.join(sorted(s)) for s in shared)}")

    print()
    if problems:
        for p in problems:
            print(f"FAIL: {p}")
        return 1
    if args.ok is not None:  # noqa: SIM102
        args.ok.write_text("ok\n")
    print("PASS: same patients in the same order; only medication-derived columns changed")
    return 0


if __name__ == "__main__":
    status = main()
    # Exit without running library destructors: pyarrow's thread pool can deadlock at interpreter
    # shutdown (seen on macOS), which would hold the cluster job open after the report is out.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
