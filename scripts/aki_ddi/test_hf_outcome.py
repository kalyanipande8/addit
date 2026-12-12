"""Check the heart-failure outcome: its three views, the join, and the empty-population path.

    python scripts/aki_ddi/test_hf_outcome.py

Builds aki_ddi_hf_outcomes.parquet from a hand-made cohort whose answer is known patient by
patient, joins it as the analysis scripts do, and checks that the transformer's heart_failure
outcome group resolves to it. MRA's population is everyone with heart failure, so for new heart
failure it has no one at risk; that must come back as a not-estimable row, not a crash.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PY = sys.executable


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def main() -> None:
    failures: list[str] = []
    # patient: at risk?, HF in window?, died in window?
    #   a  at risk, HF                  -> hf 1, cs at risk 1, or_death 1
    #   b  at risk, no HF, died         -> hf 0, cs NOT at risk, or_death 1
    #   c  at risk, HF, then died       -> hf 1, cs at risk (the event happened), or_death 1
    #   d  at risk, nothing             -> hf 0, cs at risk, or_death 0
    #   e  prevalent HF                 -> not at risk in any view
    cohort = pd.DataFrame({
        "patient_id": list("abcde"),
        "y_cvd_heart_failure": [1, 0, 1, 0, 0],
        "atrisk_cvd_heart_failure": [True, True, True, True, False],
        "day_cvd_heart_failure": pd.array([400.0, None, 300.0, None, None], dtype="Float64"),
        "y_death": [0, 1, 1, 0, 0],
        "cm_heart_failure": [0, 0, 0, 0, 1],
    })
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cohort.to_parquet(tmp / "cohort.parquet", index=False)
        r = subprocess.run([PY, str(HERE / "build_hf_outcome.py"), "--cohort", str(tmp / "cohort.parquet"),
                            "--out", str(tmp / "hf.parquet")], capture_output=True, text=True)
        check(r.returncode == 0, "build_hf_outcome.py runs", failures)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(1)
        hf = pd.read_parquet(tmp / "hf.parquet").set_index("patient_id").loc[list("abcde")]
        expect = {
            "y_hf": [1, 0, 1, 0, 0], "atrisk_hf": [1, 1, 1, 1, 0],
            "y_hf_cs": [1, 0, 1, 0, 0], "atrisk_hf_cs": [1, 0, 1, 1, 0],
            "y_hf_or_death": [1, 1, 1, 0, 0], "atrisk_hf_or_death": [1, 1, 1, 1, 0],
        }
        for c, v in expect.items():
            check(hf[c].astype(int).tolist() == v, f"{c} = {v}", failures)
        check("y_death" not in hf.columns, "y_death is not copied into the outcome file", failures)

        # A cohort built before the heart-failure columns existed must be refused, not mislabelled.
        cohort.drop(columns="y_cvd_heart_failure").to_parquet(tmp / "old.parquet", index=False)
        r = subprocess.run([PY, str(HERE / "build_hf_outcome.py"), "--cohort", str(tmp / "old.parquet"),
                            "--out", str(tmp / "x.parquet")], capture_output=True, text=True)
        check(r.returncode != 0 and not (tmp / "x.parquet").exists(),
              "a cohort without the heart-failure label is refused", failures)

        from run_ddi_analysis import attach_outcomes, outcome_mask
        joined = attach_outcomes(cohort.drop(columns=[c for c in cohort if c.startswith(("y_cvd", "atrisk_cvd", "day_cvd"))]),
                                 tmp / "hf.parquet")

    import run_transformer_causal as rtc
    group = rtc.OUTCOME_GROUPS["heart_failure"]
    for o in group:
        m = outcome_mask(joined, o)
        check(m is not None and m.tolist() == [bool(v) for v in expect[f"atrisk_{o}"]],
              f"outcome_mask({o}) is the outcome file's at-risk set", failures)

    # Every report script knows the new outcomes.
    import compare_methods, print_results, summarize_results, te_performance
    check(all(o in compare_methods.OUTCOMES and o in compare_methods.LABEL for o in group),
          "compare_methods lists and labels hf, hf_cs, hf_or_death", failures)
    check(all(o in print_results.SHORT for o in group), "print_results abbreviates them", failures)
    check(any(v == group for _, _, v in summarize_results.FAMILIES), "summarize_results has an HF family", failures)
    check(all(o in te_performance.MAIN for o in group), "te_performance reports their model quality", failures)

    # MRA: everyone in the population has heart failure, so no one is at risk of a new one.
    pop = joined["cm_heart_failure"].to_numpy() == 1
    at = outcome_mask(joined, "hf") & pop
    rows = np.flatnonzero(at)
    args = SimpleNamespace(min_cell=25, max_frac_trimmed=0.4, trim=0.01, clip=0.01, clip_r=0.05)
    from tx_causal import estimate
    arm = np.zeros(len(joined), dtype=int)
    for target in (("MRA",), ("RAAS", "MRA")):
        res = estimate(target, "hf", joined["y_hf"].to_numpy(float)[rows], arm[rows], None, None, None,
                       None, np.ones(len(rows), bool), args)
        check(len(rows) == 0 and "insufficient support" in str(res.note),
              f"{'+'.join(target)}: no one at risk comes back as not estimable ({res.note})", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
