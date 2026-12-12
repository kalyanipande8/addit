"""Check screen_pairs.py on a synthetic cohort.

    python scripts/aki_ddi/test_screen_pairs.py

Plants every reason a pair can be left out and checks that
  1. pairs whose classes share ingredients (a composite and its parts, K_SPARING and MRA) and
     calcineurin inhibitors are left out;
  2. a class below the exposure threshold, and a pair whose two indications conflict, are left out;
  3. a pair is counted in its indicated population, and the arm and event counts are exact;
  4. a pair with a small arm is left out, and counts of 1-10 print as <11;
  5. the target list holds the base pairs, or with --level all also the composite ones, and the
     pre-specified pairs are flagged;
  6. screen_summary.py lists the pairs below the q threshold in q order, counts each pair's
     negative controls whose interval excludes 0, marks and lists the pre-specified pairs, and
     summarizes the negative controls over the screen.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd: list) -> str:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("screen_pairs.py failed")
    return r.stdout


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def main() -> None:
    rng = np.random.default_rng(7)
    n = 20000
    groups = {g: {"atc": [], "codes": codes} for g, codes in (
        ("NSAID", ["1"]), ("PPI", ["2"]), ("ACEI", ["3"]), ("ARB", ["4"]), ("K_SPARING", ["5", "6"]),
        ("MRA", ["6"]), ("SGLT2", ["7"]), ("STATIN", ["8"]), ("CALCINEURIN_INH", ["9"]), ("RARE", ["10"]),
        ("TINY", ["11"]))}
    groups["RAAS"] = {"atc": [], "composed_of": ["ACEI", "ARB"], "codes": ["3", "4"]}
    d = pd.DataFrame({"cm_diabetes": rng.random(n) < .3, "cm_heart_failure": rng.random(n) < .2,
                      "cm_cancer": rng.random(n) < .1, "index_year": rng.integers(2016, 2023, n)}).astype(
        {"cm_diabetes": int, "cm_heart_failure": int, "cm_cancer": int})
    for g, p in (("NSAID", .3), ("PPI", .3), ("ACEI", .2), ("ARB", .2), ("K_SPARING", .06), ("SGLT2", .1),
                 ("STATIN", .4), ("CALCINEURIN_INH", .05), ("RARE", .003)):
        d[f"exp_{g}"] = (rng.random(n) < p).astype(int)
    d["exp_RAAS"] = d["exp_ACEI"] | d["exp_ARB"]
    d["exp_MRA"] = d["exp_K_SPARING"] & (rng.random(n) < .5)
    tiny = (d["exp_NSAID"] == 0) & (rng.random(n) < .05)       # TINY users almost never take NSAIDs
    tiny |= d.index.isin(d.index[d["exp_NSAID"] == 1][:5])
    d["exp_TINY"] = tiny.astype(int)
    d["atrisk_kidney_failure"] = (rng.random(n) < .95).astype(int)
    d["y_kidney_failure"] = (rng.random(n) < .05).astype(int)
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        d.to_parquet(work / "cohort.parquet", index=False)
        (work / "groups.json").write_text(json.dumps(groups))
        base = [PY, HERE / "screen_pairs.py", "--cohort", work / "cohort.parquet", "--groups", work / "groups.json"]
        run(base + ["--out", work / "base"])
        t = pd.read_csv(work / "base" / "aki_ddi_screen_pairs.csv").set_index("pair")
        t[["left out", "detail"]] = t[["left out", "detail"]].fillna("")
        why = t["left out"]
        targets = (work / "base" / "aki_ddi_screen_targets.txt").read_text().split()

        print("1. overlapping classes and calcineurin inhibitors")
        check(why["ACEI:RAAS"] == why["ARB:RAAS"] == why["K_SPARING:MRA"] == "classes share ingredients",
              "a composite with its parts, and K_SPARING with MRA, share ingredients", failures)
        check(not any("CALCINEURIN_INH" in p for p in t.index), "calcineurin inhibitors are not paired", failures)

        print("2. rare classes and conflicting indications")
        check(why["NSAID:RARE"].startswith("below") and t.loc["NSAID:RARE", "detail"] == "RARE",
              "a class below 0.5% exposure is left out", failures)
        check(why["MRA:SGLT2"] == "conflicting indications", "heart failure and diabetes 2019+ conflict", failures)

        print("3. populations and counts")
        at = d[d["atrisk_kidney_failure"] == 1]
        both = at[(at["exp_NSAID"] == 1) & (at["exp_PPI"] == 1)]
        r = t.loc["NSAID:PPI"]
        check(r["population"] == "all" and r[[c for c in t.columns if c.startswith("n ")]].sum() == len(at)
              and r["n both"] == len(both) and r["events both"] == both["y_kidney_failure"].sum(),
              "a pair without an indicated drug is counted in everyone at risk, arm by arm", failures)
        dia = at[(at["cm_diabetes"] == 1) & (at["index_year"] >= 2019)]
        r = t.loc["NSAID:SGLT2"]
        check(r["population"] == "diabetes, index 2019+"
              and r[[c for c in t.columns if c.startswith("n ")]].sum() == len(dia),
              "a pair with SGLT2 is counted in the diabetes 2019+ population", failures)

        print("4. small arms")
        check(why["NSAID:TINY"] == "an arm below 25 patients", "a pair with 5 patients on both is left out", failures)
        out = run(base + ["--out", work / "loose", "--min_cell", "1", "--min_both_events", "0"])
        line = next(l for l in out.splitlines() if l.strip().startswith("NSAID:TINY"))
        check("<11" in line and " 5 " not in line, "counts of 1-10 print as <11", failures)

        print("5. target lists")
        check("NSAID:PPI" in targets and not any("RAAS" in p for p in targets) and "NSAID:TINY" not in targets,
              "the base screen holds the screenable base pairs only", failures)
        run(base + ["--out", work / "all", "--level", "all"])
        everything = (work / "all" / "aki_ddi_screen_targets.txt").read_text().split()
        check("NSAID:RAAS" in everything and set(targets) <= set(everything),
              "--level all adds the pairs with a composite class", failures)
        check(bool(t.loc["NSAID:PPI", "prespecified"]) and not bool(t.loc["NSAID:STATIN", "prespecified"]),
              "pre-specified pairs are flagged", failures)

        print("6. the screen summary")
        rows = []
        for target, kf_q, nc_lo in (("NSAID + PPI", .02, -.001), ("CCB + PPI", .08, .0005), ("ACEI + STATIN", .5, -.001)):
            base = {"kind": "pairs", "target": target, "population": "all", "diff": .001, "same_sign": 1,
                    "both_sig_same": 0, "sig_opposite": 0, "aipw_est": .002, "aipw_q": .3}
            rows.append({**base, "outcome": "kidney_failure", "tx_est": .004, "tx_lo": .001, "tx_hi": .007, "tx_q": kf_q,
                         "tx_common_est": .0045, "aipw_common_est": .0017, "frac_kept_both": .52})
            for o in ("nc_seborrheic_keratosis", "nc_ingrown_nail", "nc_lipoma"):
                rows.append({**base, "outcome": o, "tx_est": .001, "tx_lo": nc_lo if o == "nc_lipoma" else -.001,
                             "tx_hi": .003, "tx_q": .5, "aipw_q": .01 if target == "CCB + PPI" else .5})
        (work / "screen").mkdir()
        pd.DataFrame(rows).to_csv(work / "screen" / "method_comparison.csv", index=False)
        out = run([PY, HERE / "screen_summary.py", "--tables", work / "screen"])
        kf = out.split("KIDNEY FAILURE:")[1].split("\n\n")[0]
        lines = [l for l in kf.splitlines() if "PPI" in l or "STATIN" in l]
        check("2 of 3 pairs with q < 0.1" in kf and len(lines) == 2 and "NSAID + PPI" in lines[0]
              and "CCB + PPI" in lines[1], "the pairs below q 0.10 are listed in q order", failures)
        check("1/8" in lines[1] and "0/8" in lines[0] and lines[0].rstrip().endswith("*"),
              "negative controls off 0 are counted per pair, and pre-specified pairs are marked", failures)
        pre = out.split("PRE-SPECIFIED PAIRS")[1].split("NEGATIVE CONTROLS")[0]
        nc_lines = out.split("NEGATIVE CONTROLS over the screen")[1].splitlines()
        check("NSAID + PPI" in pre and "CCB + PPI" not in pre
              and any(l.split()[:4] == ["all", "eight", "AIPW", "9"] and l.split()[-1] == "3" for l in nc_lines)
              and any(l.split()[:4] == ["rare", "three", "AIPW", "9"] for l in nc_lines),
              "the pre-specified pairs are listed, and the negative controls summarized over the screen", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
