"""Check the exposure fix of 2026-11-26 and the two cluster steps that apply it.

    python scripts/aki_ddi/test_exposure_fix.py

  1. Drug classes (build_ingredient_groups.build on a miniature terminology): THIAZIDE has the
     thiazide-like diuretics, by ATC path or by name, and no potassium; DIURETIC no potassium;
     LOOP still none; NSAID no glucosamine or chondroitin; aspirin in no class.
  2. Exposure (build_aki_cohort.add_exposures): with --systemic_only an eye-drop- or cream-only
     user is unexposed, while oral, injectable, rectal and unknown-route users stay exposed;
     without it nothing changes.
  3. Covariates (run_ddi_analysis.build_covariates): no KDIGO stage or creatinine ratio unless
     asked for, in the full and the parsimonious sets.
  4. compare_cohorts.py on synthetic cohorts built twice: passes when only exposure columns
     differ, fails on a changed outcome or a reordered cohort.
  5. 26_full_rerun.sh, dry run with fake sbatch/squeue and a stub env.sh: refuses without step 1's
     marker or with jobs in the queue; otherwise swaps the cohort, archives old tables and heads,
     and submits the primary, heart-failure and screen runs (the first and last with the common
     negative controls) and the prediction benchmark.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = sys.executable
sys.path.insert(0, str(HERE))


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def test_groups(tmp: Path, failures: list[str]) -> None:
    import build_ingredient_groups as B
    rows = [  # code, name, ATC path
        ("5487", "hydrochlorothiazide", "0/C/C03/C03A/C03AA/5487"),
        ("8588", "potassium", "0/C/C03/C03A/C03AB/8588"),
        ("8588", "potassium", "0/C/C03/C03C/C03CB/8588"),
        ("2409", "chlorthalidone", "0/C/C03/C03B/C03BA/2409"),
        ("5764", "indapamide", "0/C/C03/C03B/C03BA/5764"),
        ("6916", "metolazone", "0/X/X99/6916"),                # wrong path: in by name
        ("4603", "furosemide", "0/C/C03/C03C/C03CA/4603"),
        ("5640", "ibuprofen", "0/M/M01/M01A/M01AE/5640"),
        ("4844", "glucosamine", "0/M/M01/M01A/M01AX/4844"),
        ("2425", "chondroitin sulfates", "0/M/M01/M01A/M01AX/2425"),
        ("1191", "aspirin", "0/N/N02/N02B/N02BA/1191"),
        ("1191", "aspirin", "0/B/B01/B01A/B01AC/1191"),
    ]
    term = pd.DataFrame(rows, columns=["code", "code_description", "path"]).assign(code_system="RxNorm")
    term.to_csv(tmp / "term.csv", index=False)
    g = B.build(tmp / "term.csv")
    name = lambda grp: set(g[grp]["ingredients"].values())  # noqa: E731
    check(name("THIAZIDE") == {"hydrochlorothiazide", "chlorthalidone", "indapamide", "metolazone"},
          f"THIAZIDE: the thiazides and thiazide-like diuretics, no potassium ({sorted(name('THIAZIDE'))})",
          failures)
    check("potassium" not in name("DIURETIC") and "potassium" not in name("LOOP_DIURETIC"),
          "no potassium in DIURETIC or LOOP_DIURETIC", failures)
    check(name("NSAID") == {"ibuprofen"}, f"NSAID without glucosamine, chondroitin or aspirin "
          f"({sorted(name('NSAID'))})", failures)
    check(all("1191" not in s["codes"] for s in g.values()), "aspirin is in no class", failures)


def test_routes(failures: list[str]) -> None:
    import build_aki_cohort as BC
    groups = {"NSAID": {"codes": ["5640"]}, "AMINOGLYCOSIDE": {"codes": ["7299"]}}
    cohort = pd.DataFrame({"patient_id": [f"p{i}" for i in range(7)], "index_day": 20000,
                           "blanking_end_day": 20090})
    meds = pd.DataFrame([
        ("p0", "5640", 19900, "Oral Product"),
        ("p1", "5640", 19900, "Topical Product"),              # gel only
        ("p2", "5640", 19900, "Injectable Product"),           # ketorolac in hospital
        ("p3", "5640", 19900, "Rectal Product"),
        ("p4", "5640", 19900, "Unknown"),
        ("p5", "7299", 19900, "Ophthalmic Product"),           # tobramycin eye drops only
        ("p6", "7299", 19900, "Ophthalmic Product"),
        ("p6", "7299", 19950, "Injectable Product"),           # and IV: exposed
    ], columns=["patient_id", "code", "day", "route"])
    old = BC.add_exposures(meds, cohort.copy(), groups, "pre_index", 1)
    new = BC.add_exposures(meds, cohort.copy(), groups, "pre_index", 1, systemic_only=True)
    check(old["exp_NSAID"].tolist() == [1, 1, 1, 1, 1, 0, 0] and old["exp_AMINOGLYCOSIDE"].tolist() == [0] * 5 + [1, 1],
          "without --systemic_only every route counts, as before", failures)
    check(new["exp_NSAID"].tolist() == [1, 0, 1, 1, 1, 0, 0],
          "systemic only: the gel-only user is unexposed; oral, injectable, rectal and unknown count", failures)
    check(new["exp_AMINOGLYCOSIDE"].tolist() == [0] * 5 + [0, 1],
          "systemic only: eye drops alone are not aminoglycoside exposure, eye drops plus IV are", failures)


def test_covariates(failures: list[str]) -> None:
    import run_ddi_analysis as R
    rng = np.random.default_rng(0)
    n = 50
    df = pd.DataFrame({"age": rng.normal(60, 10, n), "is_male": rng.integers(0, 2, n),
                       "n_baseline_dx_days": rng.integers(0, 20, n), "cm_ckd": rng.integers(0, 2, n),
                       "cm_diabetes": 1, "lab_Creatinine_max": rng.normal(1.5, .3, n), "exp_A": 0,
                       "exp_B": 1, "index_year": 2018, "kdigo_1": 1, "kdigo_2": 0, "kdigo_3": 0,
                       "kdigo_unknown": 0, "creat_ratio": 1.6})
    _, cols = R.build_covariates(df, ["A", "B"], exclude={"A"})
    _, cols_sev = R.build_covariates(df, ["A", "B"], exclude={"A"}, severity=True)
    _, pcols = R.build_covariates(df, ["A", "B"], exclude={"A"}, parsimonious=True)
    sev = set(R.SEVERITY_COVARS)
    check(not (sev & set(cols)) and not (sev & set(pcols)),
          "no KDIGO stage or creatinine ratio by default (full and parsimonious sets)", failures)
    check(sev <= set(cols_sev), "with severity=True they are back", failures)
    R.ADJUST_FOR_SEVERITY = True
    _, cols_flag = R.build_covariates(df, ["A", "B"], exclude={"A"})
    R.ADJUST_FOR_SEVERITY = False
    check(sev <= set(cols_flag), "--with_severity (ADJUST_FOR_SEVERITY) turns them on", failures)


def run(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def test_compare(tmp: Path, failures: list[str]) -> None:
    cache = tmp / "synth"
    r = run([PY, HERE / "make_synthetic_cache.py", "--cache", cache, "--n", "3000"])
    assert r.returncode == 0, r.stderr[-2000:]
    old, new = tmp / "old.parquet", tmp / "new.parquet"
    for out, extra in ((old, []), (new, ["--systemic_only"])):
        r = run([PY, HERE / "build_aki_cohort.py", "--cache", cache, "--out", out, *extra])
        assert r.returncode == 0, r.stderr[-2000:]
    groups = REPO / "aki_ddi_ingredient_groups.json"
    cmp = lambda a, b: run([PY, HERE / "compare_cohorts.py", "--old", a, "--new", b,  # noqa: E731
                            "--groups", groups, "--ok", tmp / "ok"])
    # Shift one class's exposure, as the fix does.
    d = pd.read_parquet(new)
    flip = d.index[:40]
    d.loc[flip, "exp_NSAID"] = 1 - d.loc[flip, "exp_NSAID"]
    d.to_parquet(new, index=False)
    r = cmp(old, new)
    check(r.returncode == 0 and (tmp / "ok").exists() and "PASS" in r.stdout,
          "compare_cohorts passes when only exposure columns differ, and writes the marker", failures)
    check("NSAID" in r.stdout and "->" in r.stdout, "and prints the prevalence before and after", failures)
    bad = d.copy()
    bad.loc[bad.index[:3], "y_kidney_failure"] = 1 - bad.loc[bad.index[:3], "y_kidney_failure"]
    bad.to_parquet(tmp / "bad.parquet", index=False)
    r = cmp(old, tmp / "bad.parquet")
    check(r.returncode == 1 and not (tmp / "ok").exists() and "y_kidney_failure" in r.stdout,
          "it fails, and removes the marker, when an outcome changed", failures)
    d.iloc[::-1].to_parquet(tmp / "rev.parquet", index=False)
    r = cmp(old, tmp / "rev.parquet")
    check(r.returncode == 1 and "order" in r.stdout, "it fails when the patients' order changed", failures)


def test_full_rerun(tmp: Path, failures: list[str]) -> None:
    code = tmp / "code"
    shutil.copytree(REPO / "scripts", code / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    out, cache, bindir = tmp / "out", tmp / "cache", tmp / "bin"
    for d in (out, cache, bindir, code / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    (code / "scripts/aki_ddi/cluster/env.sh").write_text(
        f'export AKI_DDI_DATASET="${{AKI_DDI_DATASET:-aki_research}}"\nexport AKI_DDI_OUT="{out}"\n'
        f'export AKI_DDI_CACHE="{cache}"\nexport AKI_DDI_RAW="{tmp}/raw"\nexport AKI_CODE="{code}"\n')
    (bindir / "sbatch").write_text('#!/usr/bin/env bash\nn=$(( $(cat "$(dirname "$0")/n" 2>/dev/null || echo 100) + 1 ))\n'
                                   'echo $n > "$(dirname "$0")/n"\necho "$n $*" >> "$(dirname "$0")/calls"\necho $n\n')
    (bindir / "squeue").write_text('#!/usr/bin/env bash\ncat "$(dirname "$0")/queue" 2>/dev/null || true\n')
    (bindir / "python").write_text(f'#!/usr/bin/env bash\nexec "{PY}" "$@"\n')   # the cluster has `python`
    for f in ("sbatch", "squeue", "python"):
        (bindir / f).chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "AKI_CODE": str(code), "USER": "tester"}
    for f in ("aki_ddi_cohort.parquet", "aki_ddi_negative_controls.parquet", "aki_ddi_hf_outcomes.parquet"):
        (out / f).write_text("old" if f.startswith("aki_ddi_cohort") else "x")
    (out / "aki_ddi_cohort.next.parquet").write_text("new")
    (out / "transformer/pretrained").mkdir(parents=True)
    (out / "transformer/pretrained/done.json").write_text("{}")
    (out / "paper_outputs/tables_screen").mkdir(parents=True)
    (out / "paper_outputs/tables_screen/screen_targets.txt").write_text("ACEI:ARB\nNSAID:PPI\nCCB:STATIN\n")
    for d in ("paper_outputs/tables_pretrained", "paper_outputs/tables_screen_pretrained"):
        (out / d).mkdir(parents=True)
    for d in ("tx_heads_pre", "tx_heads_pre_seed43", "tx_heads_pre_ensemble", "tx_heads_screen_pretrained_seed44",
              "tx_heads_hf_pre", "tx_heads_ncc_pre_seed45", "tx_heads"):
        (cache / d).mkdir()
    script = code / "scripts/aki_ddi/cluster/26_full_rerun.sh"

    r = run(["bash", script], env=env, cwd=code)
    check(r.returncode != 0 and "step 1 has not passed" in r.stderr, "refuses without step 1's marker", failures)
    (out / "aki_ddi_cohort.next.parquet.ok").write_text("ok")
    r = run(["bash", script], env=env, cwd=code)
    check(r.returncode != 0 and "common negative" in r.stderr,
          "refuses before the common negative controls are built", failures)
    (out / "aki_ddi_negative_controls_common.parquet").write_text("x")
    (bindir / "queue").write_text("aki-txcausal\naki-txcausal\n")
    r = run(["bash", script], env=env, cwd=code)
    check(r.returncode != 0 and "aki-txcausal" in r.stderr and (out / "aki_ddi_cohort.parquet").read_text() == "old",
          "refuses, touching nothing, while analysis jobs are queued", failures)
    (bindir / "queue").unlink()
    r = run(["bash", script], env=env, cwd=code)
    check(r.returncode == 0, f"runs once everything is ready{'' if r.returncode == 0 else ': ' + r.stderr[-800:]}",
          failures)
    check((out / "aki_ddi_cohort.parquet").read_text() == "new"
          and (out / "aki_ddi_cohort_v1_2026-11-26.parquet").read_text() == "old"
          and not (out / "aki_ddi_cohort.next.parquet.ok").exists(),
          "swaps the new cohort in, keeps the old one, removes the marker", failures)
    arch = cache / "archive_v1_2026-11-26"
    check(sorted(p.name for p in arch.iterdir()) == ["tx_heads_hf_pre", "tx_heads_ncc_pre_seed45", "tx_heads_pre",
                                                     "tx_heads_pre_ensemble", "tx_heads_pre_seed43",
                                                     "tx_heads_screen_pretrained_seed44"]
          and (cache / "tx_heads").is_dir(),
          "archives the pretrained heads and leaves the from-scratch ones", failures)
    check(sorted(p.name for p in (out / "paper_outputs/archive_v1_2026-11-26").iterdir())
          == ["tables_pretrained", "tables_screen_pretrained"], "archives the old tables", failures)
    calls = (bindir / "calls").read_text().splitlines()
    tx = [c for c in calls if "10_transformer_causal_array" in c]
    main = [c for c in tx if "tables_pretrained " in c]
    hf = [c for c in tx if "tables_hf_pretrained " in c]
    scr = [c for c in tx if "tables_screen_pretrained " in c]
    check(len(main) == 5 and len(hf) == 5 and len(scr) == 5, "five seeds each: primary, heart failure, screen", failures)
    check(all("negative_controls_common" in c for c in main + scr) and not any("negative_controls_common " in c for c in hf),
          "the primary and screen runs get the common negative controls; heart failure does not", failures)
    check(all("--pretrained" in c for c in tx), "every run fine-tunes from the pretrained encoder", failures)
    check(any("16_prediction_benchmark" in c for c in calls), "the prediction benchmark is resubmitted", failures)
    r = run(["bash", script], env=env, cwd=code)
    check(r.returncode != 0 and "step 1 has not passed" in r.stderr, "a second run refuses (no marker left)", failures)


def main() -> None:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        print("1. drug classes"); test_groups(tmp, failures)
        print("2. systemic routes"); test_routes(failures)
        print("3. covariates"); test_covariates(failures)
        print("4. compare_cohorts"); test_compare(tmp, failures)
        print("5. 26_full_rerun.sh"); test_full_rerun(tmp, failures)
    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
