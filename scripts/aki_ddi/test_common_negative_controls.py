"""Check the common negative controls: extraction, labelling, the union outcome, the join, and
that the original negative-control file is built exactly as before.

    python scripts/aki_ddi/test_common_negative_controls.py

Writes a miniature raw diagnosis.csv for a hand-made cohort whose answer is known patient by
patient, runs the real extraction jobs and build_negative_controls.py (both sets), and checks
the labels exactly. nc_any is a first code from ANY negative-control list, so an original
negative control coded before the AKI takes a patient out of its at-risk set.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PY = sys.executable
INDEX = 19000            # every patient's AKI day (days since 1970)
COMMON = ["nc_cataract", "nc_cerumen", "nc_refraction", "nc_foot_tinea", "nc_corns_callus", "nc_any"]


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def run(cmd: list) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {cmd[1]}")


# patient -> [(code, day relative to the AKI)]
CODES = {
    "p1": [("H25.11", 200)],                    # incident cataract
    "p2": [("H25.11", -30)],                    # prevalent cataract
    "p3": [("L82.1", -30), ("H61.21", 300)],    # prevalent seborrheic keratosis, incident cerumen
    "p4": [("367.4", 150)],                     # ICD-9 presbyopia, incident
    "p5": [("L84", 50)],                        # corn during blanking: prevalent
    "p6": [("B35.1", 900)],                     # tinea after the window: ignored
    "p7": [],                                   # nothing
    "p8": [("H26.30", 200)],                    # drug-induced cataract: not on any list
    "p9": [("H52.4", 100), ("L60.0", 400)],     # presbyopia, then an ingrown nail
}
# outcome -> patient -> (at risk, event)
EXPECT = {
    "nc_cataract":     {"p1": (1, 1), "p2": (0, 0), "p8": (1, 0), "p7": (1, 0)},
    "nc_cerumen":      {"p3": (1, 1), "p7": (1, 0)},
    "nc_refraction":   {"p4": (1, 1), "p9": (1, 1), "p7": (1, 0)},
    "nc_foot_tinea":   {"p6": (1, 0), "p7": (1, 0)},
    "nc_corns_callus": {"p5": (0, 0), "p7": (1, 0)},
    "nc_any": {"p1": (1, 1), "p2": (0, 0), "p3": (0, 0), "p4": (1, 1), "p5": (0, 0), "p6": (1, 0),
               "p7": (1, 0), "p8": (1, 0), "p9": (1, 1)},
}


def main() -> None:
    failures: list[str] = []
    cohort = pd.DataFrame({"patient_id": list(CODES), "index_day": INDEX})
    rows = [(p, c, pd.Timestamp(INDEX + d, unit="D").strftime("%Y%m%d"))
            for p, cs in CODES.items() for c, d in cs]
    raw = pd.DataFrame(rows, columns=["patient_id", "code", "date"])
    raw.insert(1, "code_system", "ICD-10-CM")
    raw = pd.concat([raw, pd.DataFrame({"patient_id": ["p1", "p7"], "code_system": "ICD-10-CM",
                                        "code": ["E11.9", "N17.9"], "date": "20220101"})])   # noise

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "raw").mkdir()
        raw.to_csv(tmp / "raw" / "diagnosis.csv", index=False)
        cohort.to_parquet(tmp / "cohort.parquet", index=False)
        for job in ("negative_controls", "negative_controls_common"):
            run([PY, HERE / "extract_raw_subsets.py", "--raw_dir", tmp / "raw", "--cache", tmp / "cache",
                 "--only", job])
        cached = pd.concat(pd.read_parquet(p) for p in (tmp / "cache/events_nc_common").glob("part_*.parquet"))
        want = {"H2511", "L821", "H6121", "3674", "L84", "B351", "H524", "L600"}
        check(set(cached["code"]) == want,
              f"the common scan keeps every negative-control code and nothing else ({sorted(set(cached['code']))})",
              failures)

        run([PY, HERE / "build_negative_controls.py", "--set", "common", "--cache", tmp / "cache",
             "--cohort", tmp / "cohort.parquet", "--out", tmp / "ncc.parquet"])
        ncc = pd.read_parquet(tmp / "ncc.parquet").set_index("patient_id")
        check(sorted(c[2:] for c in ncc if c.startswith("y_")) == sorted(COMMON),
              "the common file holds the five outcomes and nc_any, and none of the original three", failures)
        for o, per in EXPECT.items():
            got = {p: (int(ncc.at[p, f"atrisk_{o}"]), int(ncc.at[p, f"y_{o}"])) for p in per}
            check(got == per, f"{o}: (at risk, event) = {got}", failures)
        check(ncc.at["p9", "day_nc_any"] == INDEX + 100, "nc_any dates the first code of any list", failures)

        # The original set: same file, same columns, same labels as before this change.
        run([PY, HERE / "build_negative_controls.py", "--cache", tmp / "cache",
             "--cohort", tmp / "cohort.parquet", "--out", tmp / "nc.parquet"])
        nc = pd.read_parquet(tmp / "nc.parquet").set_index("patient_id")
        check(sorted(c[2:] for c in nc if c.startswith("y_")) ==
              ["nc_ingrown_nail", "nc_lipoma", "nc_seborrheic_keratosis"],
              "the original file still holds exactly the original three", failures)
        check(int(nc.at["p9", "y_nc_ingrown_nail"]) == 1 and not bool(nc.at["p3", "atrisk_nc_seborrheic_keratosis"]),
              "and labels them as before", failures)

        from run_ddi_analysis import attach_outcomes, outcome_mask
        import run_transformer_causal as rtc
        joined = attach_outcomes(cohort, tmp / "ncc.parquet")
        group = rtc.OUTCOME_GROUPS["negative_controls_common"]
        check(group == COMMON, "the transformer's negative_controls_common group is these six", failures)
        check(all(outcome_mask(joined, o) is not None for o in group),
              "every one resolves to its at-risk set once the file is joined", failures)

        # The cluster jobs find the file through extra_files once it exists.
        sh = (f'AKI_DDI_OUT="{tmp}"; source "{HERE}/cluster/tx_targets.sh" >/dev/null; extra_files')
        before = subprocess.run(["bash", "-c", sh], capture_output=True, text=True).stdout
        (tmp / "aki_ddi_negative_controls_common.parquet").write_bytes((tmp / "ncc.parquet").read_bytes())
        after = subprocess.run(["bash", "-c", sh], capture_output=True, text=True,
                               env={**os.environ, "TX_TARGET_SET": "main"}).stdout
        check("negative_controls_common" not in before and "aki_ddi_negative_controls_common.parquet" in after,
              "extra_files lists the file only once it exists", failures)

    import compare_methods, print_results, summarize_results
    check(all(o in compare_methods.NEGATIVE_CONTROLS and o in compare_methods.LABEL for o in COMMON[:-1])
          and "nc_any" not in compare_methods.NEGATIVE_CONTROLS and "nc_any" in compare_methods.OUTCOMES
          and "nc_any" in compare_methods.LABEL,
          "compare_methods counts the five as negative controls; nc_any is reported, not counted", failures)
    check(all(o in print_results.SHORT for o in COMMON), "print_results abbreviates them", failures)
    check(any(v == COMMON for _, _, v in summarize_results.FAMILIES), "summarize_results has their family", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
