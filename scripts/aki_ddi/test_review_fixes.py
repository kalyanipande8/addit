"""Check the fixes from the pre-run code review of 2026-11-27.

    python scripts/aki_ddi/test_review_fixes.py

  1. Sequence length no longer gives the treatment away: with whole histories stored and the cap
     applied after masking, a propensity model cannot tell a RANDOM treatment (AUC ~0.5); capping
     first, as before, it can (the test has power).
  2. Collate: a user and a non-user with the same other history get identical inputs.
  3. build_sequences.build_one keeps whole histories by default, with the same code ids as a
     capped build (so the pretrained encoder's vocabulary hash still matches).
  4. Token removal hides the targets' own codes and their companion drugs, not whole related
     classes (MRA no longer hides loop diuretics, ACEI no longer hides ARBs).
  5. The extended medication-status codes match what they should and nothing else.
  6. Drug classes: tenofovir salts, tirzepatide, methotrexate out, companion drugs as hide_codes.
  7. Exposure: oral vancomycin is not exposure with --systemic_only; IV vancomycin is.
  8. Outcomes and covariates: ICD-10 V56 (transport accident) is not kidney failure, ICD-9 V56.31
     is; a kidney-failure code before the index day is flagged and excluded from non-recovery;
     C44 is not cancer; ICD-9 lymphoma is; fatty liver (571.8) is not cirrhosis; creatinine tests
     are counted by distinct day.
  9. ensemble_seeds: a target with no saved heads exits cleanly without writing; a seed missing a
     file is an error.
 10. 27_swap_v2.sh (dry run, fake sbatch/squeue/scontrol): refuses without the rebuild's marker,
     with old code, or with tasks running; otherwise swaps cohort and sequences, resubmits the
     prediction benchmark and releases the held jobs.
 11. Collection (4th review): nc_any is reported but not counted as a ninth negative control, and
     the summaries break the eight into the rare three and the common five; paper_tables refuses
     partial heads; the single-drug AIPW re-checks support after trimming.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = sys.executable
sys.path.insert(0, str(HERE))


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}", flush=True)
    if not cond:
        failures.append(msg)


def write_seqs(d: Path, med_codes: list, med_rels: list, vocab_med, store_cap: int = 0) -> None:
    """A sequences directory with given medication histories (dx/px trivial)."""
    n = len(med_codes)
    np.save(d / "patient_id.npy", np.array([f"p{i}" for i in range(n)], dtype=object), allow_pickle=True)
    for m in ("dx", "px"):
        np.savez(d / f"{m}.npz", offsets=np.arange(n + 1, dtype=np.int64), codes=np.zeros(n, np.int32),
                 rel=np.zeros(n, np.int16), vocab=np.array([f"{m}0"], dtype=object))
    offs, codes, rels = [0], [], []
    for c, r in zip(med_codes, med_rels):
        if store_cap:
            c, r = c[-store_cap:], r[-store_cap:]
        codes += list(c)
        rels += list(r)
        offs.append(len(codes))
    np.savez(d / "med.npz", offsets=np.array(offs, np.int64), codes=np.array(codes, np.int32),
             rel=np.array(rels, np.int16), vocab=vocab_med)


def test_leak(failures: list[str]) -> None:
    import torch
    from sklearn.metrics import roc_auc_score
    import tx_data as D
    from tx_causal import Targets, fit_fold, predict_fold
    rng = np.random.default_rng(0)
    n = 2500
    treated = rng.random(n) < 0.4
    vocab = np.array([f"m{i}" for i in range(60)] + ["TARGET"], dtype=object)
    tid = len(vocab) - 1
    codes, rels = [], []
    for i in range(n):
        k = rng.integers(60, 300)
        c, r = list(rng.integers(0, 60, k)), list(rng.integers(-2000, 1, k))
        if treated[i]:
            j = rng.integers(6, 20)
            c += [tid] * j
            r += list(rng.integers(-365, 0, j))
        o = np.argsort(r, kind="stable")
        codes.append(np.array(c)[o])
        rels.append(np.array(r)[o])
    args = types.SimpleNamespace(min_freq=1, batch_size=128, workers=0, hidden=32, heads=2, layers=1, dropout=0.1,
                                 lr=1e-3, weight_decay=0.01, epochs=6, alpha=1.0, pretrained=None,
                                 dose_tokens=False, patience=0)
    cohort = pd.DataFrame({"patient_id": [f"p{i}" for i in range(n)], "age": rng.normal(60, 10, n)})
    auc = {}
    for label, store_cap in (("whole histories, cap after masking (now)", 0), ("capped before masking (before)", 128)):
        with tempfile.TemporaryDirectory() as t:
            write_seqs(Path(t), codes, rels, vocab, store_cap)
            seqs = D.Sequences(Path(t))
            rows, arm = np.arange(n), treated.astype(np.int64)
            tg = Targets(n, arm, rows, [{"name": "y", "rows": rows, "y": rng.random(n) < 0.1, "r": None}])
            fold = rng.integers(0, 2, n)
            e = np.zeros(n)
            for k in range(2):
                torch.manual_seed(k)
                model, coll = fit_fold(cohort, seqs, rows[fold != k], tg, 2, {"TARGET"}, args,
                                       torch.device("cpu"), seed=k)
                ids, ek, _, _, _ = predict_fold(model, coll, rows[fold == k], 1, args, torch.device("cpu"))
                e[ids] = ek[:, 1]
            auc[store_cap] = roc_auc_score(treated, e)
            print(f"    {label}: propensity AUC for a random treatment {auc[store_cap]:.3f}", flush=True)
    check(auc[0] < 0.56, f"whole histories + cap after masking: no leak (AUC {auc[0]:.3f})", failures)
    check(auc[128] > 0.62, f"the test has power: capping first leaks (AUC {auc[128]:.3f})", failures)


def test_collate(failures: list[str]) -> None:
    import tx_data as D
    vocab = np.array([f"m{i}" for i in range(10)] + ["TARGET"], dtype=object)
    other = np.arange(200) % 10
    rel = np.arange(-200, 0)
    user_c = np.concatenate([other[:150], [10] * 30, other[150:]])
    user_r = np.concatenate([rel[:150], np.full(30, -45), rel[150:]])
    with tempfile.TemporaryDirectory() as t:
        write_seqs(Path(t), [other, user_c], [rel, user_r], vocab)
        seqs = D.Sequences(Path(t))
        luts = {m: np.arange(len(seqs.arr[m][3])) + 1 for m in D.MODS}
        luts["med"][10] = 0                                      # the target, masked
        out = D.Collate(seqs, luts, np.zeros((2, 0), np.float32), None)([0, 1])
        check(out["med"].shape[1] == 128 and bool((out["med"][0] == out["med"][1]).all())
              and bool((out["med_days"][0] == out["med_days"][1]).all()),
              "Collate: a user and a non-user with the same other history get identical medication inputs",
              failures)


def test_build_sequences(failures: list[str]) -> None:
    import build_sequences as BS
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seq_med"
        d.mkdir()
        df = pd.DataFrame({"pidx": [0] * 5 + [1] * 2, "code": ["a", "b", "c", "a", "d", "e", "a"],
                           "rel": [-50, -40, -30, -20, -10, -5, -1]})
        df.to_parquet(d / "part_00000.parquet")
        (d / "_DONE").write_text("")
        whole, capped = BS.build_one(d, 2, 0), BS.build_one(d, 2, 2)
        check(whole["n_rows_kept"] == 7 and list(whole["offsets"]) == [0, 5, 7],
              "build_sequences keeps whole histories by default", failures)
        check(list(capped["offsets"]) == [0, 2, 4] and list(whole["vocab"]) == list(capped["vocab"]),
              "a capped build keeps the last N, with exactly the same code ids", failures)


def test_drop_codes(failures: list[str]) -> None:
    from run_transformer_causal import drop_codes_for
    g = {"LOOP_DIURETIC": {"codes": ["furo"], "hide_codes": ["kcl"]},
         "THIAZIDE": {"codes": ["hctz"], "hide_codes": ["kcl"]},
         "K_SPARING": {"codes": ["amil", "spiro"], "hide_codes": []},
         "MRA": {"codes": ["spiro", "eple"], "hide_codes": []},
         "DIURETIC": {"codes": ["furo", "hctz", "amil", "spiro"], "hide_codes": ["kcl"],
                      "composed_of": ["LOOP_DIURETIC", "THIAZIDE", "K_SPARING"]},
         "ACEI": {"codes": ["lisin"], "hide_codes": []}, "ARB": {"codes": ["losar"], "hide_codes": []},
         "RAAS": {"codes": ["lisin", "losar"], "hide_codes": [], "composed_of": ["ACEI", "ARB"]},
         "PLATINUM_CHEMO": {"codes": ["cis"], "hide_codes": ["mesna"]}}
    check(drop_codes_for(g, ("MRA",)) == {"spiro", "eple"}, "MRA hides its own codes only (loop diuretics stay)", failures)
    check(drop_codes_for(g, ("ACEI", "PLATINUM_CHEMO")) == {"lisin", "cis", "mesna"},
          "ACEI + platinum: their codes and mesna; ARBs stay", failures)
    check(drop_codes_for(g, ("RAAS", "DIURETIC")) == {"lisin", "losar", "furo", "hctz", "amil", "spiro", "kcl"},
          "composites hide their components' codes and companions", failures)


def test_status(failures: list[str]) -> None:
    from tx_causal import STATUS_CODES as S
    yes = {"dx": ["Z7901", "V5861", "T39395A", "T464X5A", "T365X5A", "E9350", "N140", "N141", "Z5111", "Z9221",
                  "V5811", "V8741"],
           "px": ["J3370", "J9060", "Q0138", "G8506", "C9113", "4010F", "0025U", "80202", "80150", "96413",
                  "96549", "3E03305", "9925"]}
    no = {"dx": ["T510X1A", "N142", "I10", "Z5100", "E119", "N179"],
          "px": ["90935", "99213", "80048", "96360", "5A1D70Z", "36800", "93000"]}
    check(all(S[m].match(c) for m in yes for c in yes[m]), "status codes: every drug-revealing code matches", failures)
    check(not any(S[m].match(c) for m in no for c in no[m]), "status codes: dialysis, visits, labs do not", failures)


def test_groups(tmp: Path, failures: list[str]) -> None:
    import build_ingredient_groups as B
    rows = [("117466", "tenofovir", "0/J/J05/J05A/J05AF/117466"), ("300195", "tenofovir disoproxil", "0/X/300195"),
            ("1721603", "tenofovir alafenamide", "0/X/1721603"), ("2601723", "tirzepatide", "0/A/A10/A10B/A10BX/2601723"),
            ("6809", "metformin", "0/A/A10/A10B/A10BA/6809"), ("2555", "cisplatin", "0/L/L01/L01X/L01XA/2555"),
            ("6851", "methotrexate", "0/L/L01/L01B/L01BA/6851"), ("44", "mesna", "0/V/V03/V03A/V03AF/44"),
            ("276237", "emtricitabine", "0/J/J05/J05A/J05AF/276237"), ("8591", "potassium chloride", "0/A/A12/A12B/8591"),
            ("4603", "furosemide", "0/C/C03/C03C/C03CA/4603"), ("5487", "hydrochlorothiazide", "0/C/C03/C03A/C03AA/5487")]
    pd.DataFrame(rows, columns=["code", "code_description", "path"]).assign(code_system="RxNorm").to_csv(tmp / "t.csv", index=False)
    g = B.build(tmp / "t.csv")
    ing = lambda k, key="ingredients": set(g[k][key].values())  # noqa: E731
    check({"tenofovir disoproxil", "tenofovir alafenamide"} <= ing("ANTIVIRAL_NEPHRO"), "tenofovir salts are antivirals", failures)
    check("tirzepatide" in ing("GLP1_RA"), "tirzepatide is a GLP-1 RA", failures)
    check(ing("PLATINUM_CHEMO") == {"cisplatin"} and ing("PLATINUM_CHEMO", "hide_ingredients") == {"mesna"},
          "methotrexate is out of nephrotoxic chemotherapy; mesna is hidden with it", failures)
    check(ing("ANTIVIRAL_NEPHRO", "hide_ingredients") == {"emtricitabine"}
          and ing("DIURETIC", "hide_ingredients") == {"potassium chloride"},
          "emtricitabine hidden with antivirals; potassium with diuretics (composite inherits)", failures)


def test_exposure_and_outcomes(failures: list[str]) -> None:
    import build_aki_cohort as BC
    import run_ddi_analysis as R
    from aki_severity import stage_aki
    groups = {"GLYCOPEPTIDE": {"codes": ["11124"]}}
    cohort = pd.DataFrame({"patient_id": ["a", "b", "c"], "index_day": 20000, "blanking_end_day": 20090})
    meds = pd.DataFrame([("a", "11124", 19900, "Oral Product"), ("b", "11124", 19900, "Injectable Product"),
                         ("c", "11124", 19900, "Unknown")], columns=["patient_id", "code", "day", "route"])
    exp = BC.add_exposures(meds, cohort.copy(), groups, "pre_index", 1, systemic_only=True)["exp_GLYCOPEPTIDE"].tolist()
    check(exp == [0, 1, 1], "oral vancomycin is not exposure; IV and unknown-route are", failures)

    co = pd.DataFrame({"patient_id": list("pqrs"), "index_day": 20000, "blanking_end_day": 20090, "pred_end_day": 20820})
    ev = pd.DataFrame([("p", "dx", "V560XXA", 20200), ("q", "dx", "V5631", 20200), ("r", "dx", "N186", 19000),
                       ("s", "dx", "Z992", 20050)], columns=["patient_id", "source", "code", "day"])
    lab = BC.label_outcome(ev, co.copy(), __import__("codes").KIDNEY_FAILURE_DX_NORM, (), "kidney_failure", "exclude")
    check(lab["y_kidney_failure"].tolist() == [0, 1, 0, 0], "ICD-10 V56 is not kidney failure; ICD-9 V56.31 is", failures)
    check(lab["before_index_kidney_failure"].tolist() == [False, False, True, False]
          and lab["atrisk_kidney_failure"].tolist() == [True, True, False, False],
          "before_index flags only a code on or before the index day (blanking codes stay 'not at risk')", failures)
    d = pd.DataFrame({"creat_baseline": [1.0, 1.0], "creat_n_prior": [3, 3],
                      "before_index_kidney_failure": [False, True]})
    check(R.MEASURED_OUTCOMES["nonrecovery_routine"][1](d).tolist() == [True, False],
          "non-recovery leaves out patients with kidney failure before the AKI", failures)

    dx = pd.DataFrame([("a", "dx", "C449", 19000), ("b", "dx", "C509", 19000), ("c", "dx", "20280", 19000),
                       ("a", "dx", "5718", 19000), ("b", "dx", "5712", 19000)], columns=["patient_id", "source", "code", "day"])
    cm = BC.add_comorbidities(dx, cohort[["patient_id", "index_day"]].copy())
    check(cm["cm_cancer"].tolist() == [0, 1, 1], "C44 is not cancer; breast cancer and ICD-9 lymphoma are", failures)
    check(cm["cm_cirrhosis"].tolist() == [0, 1, 0], "571.8 fatty liver is not cirrhosis; 571.2 is", failures)

    labs = pd.DataFrame([("a", "Creatinine", 19900, 1.0), ("a", "Creatinine", 19900, 1.0),
                         ("b", "Creatinine", 19900, 1.0), ("b", "Creatinine", 19950, 1.1)],
                        columns=["patient_id", "analyte", "day", "value"])
    st = stage_aki(labs, cohort[["patient_id", "index_day"]].copy())
    check(st["creat_n_prior"].tolist() == [1, 2, 0], "creatinine tests are counted by distinct day", failures)


def test_ensemble(tmp: Path, failures: list[str]) -> None:
    import ensemble_seeds as E
    pd.DataFrame({"patient_id": ["a", "b"]}).to_parquet(tmp / "co.parquet")
    for s in ("s42", "s43"):
        (tmp / s).mkdir()
    r = subprocess.run([PY, HERE / "ensemble_seeds.py", "--target", "NSAID:PPI", "--cohort", tmp / "co.parquet",
                        "--tables", tmp / "tables", "--heads_dirs", tmp / "s42", tmp / "s43"],
                       capture_output=True, text=True)
    check(r.returncode == 0 and not (tmp / "tables" / "by_target_ensemble").exists(),
          f"no saved heads: exits 0 and writes nothing{'' if r.returncode == 0 else ': ' + r.stderr[-300:]}", failures)
    np.savez(tmp / "s42" / "x.npz", fingerprint="f")
    try:
        E.load_seeds([tmp / "s42", tmp / "s43"], "x.npz", "f")
        check(False, "a seed missing a file is an error", failures)
    except SystemExit as e:
        check("missing" in str(e), "a seed missing a file is an error", failures)


def test_swap(tmp: Path, failures: list[str]) -> None:
    code = tmp / "code"
    shutil.copytree(REPO / "scripts", code / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    out, cache, b = tmp / "out", tmp / "cache", tmp / "bin"
    for d in (out / "sequences", out / "sequences_next", cache, b, code / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    (code / "scripts/aki_ddi/cluster/env.sh").write_text(
        f'export AKI_DDI_DATASET="${{AKI_DDI_DATASET:-aki_research}}"\nexport AKI_DDI_OUT="{out}"\n'
        f'export AKI_DDI_CACHE="{cache}"\nexport AKI_CODE="{code}"\n')
    (b / "sbatch").write_text('#!/usr/bin/env bash\necho "sbatch $*" >> "$(dirname "$0")/calls"\necho 900\n')
    (b / "scancel").write_text('#!/usr/bin/env bash\necho "scancel $*" >> "$(dirname "$0")/calls"\n')
    (b / "scontrol").write_text('#!/usr/bin/env bash\necho "scontrol $*" >> "$(dirname "$0")/calls"\n')
    (b / "squeue").write_text('#!/usr/bin/env bash\n'
                              'case "$*" in *"-t R"*) cat "$(dirname "$0")/running" 2>/dev/null ;; '
                              '*"-n aki-predbench"*) echo 78018 ;; '
                              '*"-t PD"*) printf "77993_[0-144%%4] aki-txcausal (JobHeldUser)\\n78000_[0-31%%4] aki-txcausal (JobHeldUser)\\n77998_[0-144%%16] aki-ensemble (Dependency)\\n" ;; esac\n')
    for f in ("sbatch", "scancel", "scontrol", "squeue"):
        (b / f).chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "AKI_CODE": str(code), "USER": "tester"}
    (out / "aki_ddi_cohort.parquet").write_text("old")
    (out / "aki_ddi_cohort.next.parquet").write_text("new")
    (out / "sequences/meta.json").write_text("old")
    (out / "sequences_next/meta.json").write_text("new")
    script = code / "scripts/aki_ddi/cluster/27_swap_v2.sh"
    run = lambda: subprocess.run(["bash", script], env=env, cwd=code, capture_output=True, text=True)  # noqa: E731
    r = run()
    check(r.returncode != 0 and "has not passed" in r.stderr, "swap refuses without the rebuild's marker", failures)
    (out / "aki_ddi_cohort.next.parquet.ok").write_text("ok")
    (b / "running").write_text("aki-txcausal\n")
    r = run()
    check(r.returncode != 0 and "running" in r.stderr and (out / "aki_ddi_cohort.parquet").read_text() == "old",
          "swap refuses, touching nothing, while analysis tasks run", failures)
    (b / "running").unlink()
    r = run()
    calls = (b / "calls").read_text() if (b / "calls").exists() else ""
    check(r.returncode == 0 and (out / "aki_ddi_cohort.parquet").read_text() == "new"
          and (out / "aki_ddi_cohort_pre_2026-11-27.parquet").read_text() == "old"
          and (out / "sequences/meta.json").read_text() == "new"
          and (out / "sequences_pre_2026-11-27/meta.json").read_text() == "old",
          f"swap moves the new cohort and sequences in and keeps the old ones{'' if r.returncode == 0 else ': ' + r.stderr[-300:]}",
          failures)
    check("scancel 78018" in calls and "16_prediction_benchmark" in calls,
          "the old prediction benchmark is cancelled and resubmitted", failures)
    check("scontrol release 77993 78000" in calls, "the held jobs (only those) are released", failures)


def test_collection(tmp: Path, failures: list[str]) -> None:
    import compare_methods as CM
    import paper_tables as PT
    from single_estimator import estimate_single
    rows = [{"kind": "pairs", "target": t, "outcome": o, "diff": 0.0, "tx_est": 0.001, "aipw_est": 0.002,
             "tx_q": 0.5, "aipw_q": 0.5} for t in ("A:B", "C:D") for o in CM.NEGATIVE_CONTROLS + ["nc_any"]]
    nb = CM.negative_control_bias(pd.DataFrame(rows))
    n_all = nb.loc[(nb["negative controls"] == "all eight") & (nb["method"] == "transformer"), "estimates"].tolist()
    n_com = nb.loc[(nb["negative controls"] == "common five") & (nb["method"] == "transformer"), "estimates"].tolist()
    check(n_all == [16] and n_com == [10], f"NC summary counts 8 per pair, not 9 (nc_any left out): {n_all}, {n_com}",
          failures)
    hd = tmp / "heads"
    hd.mkdir()
    (hd / "A_x_B__kidney_failure.npz").write_bytes(b"")
    try:
        PT.pair_tables(pd.DataFrame({"patient_id": ["a"]}), hd, 0.01, 0.01, 25, expect_pairs=11)
        check(False, "paper_tables refuses heads for 1 of 11 pairs", failures)
    except SystemExit as e:
        check("1 of 11" in str(e), "paper_tables refuses heads for 1 of 11 pairs", failures)
    rng = np.random.default_rng(1)
    n = 600
    x = rng.normal(size=(n, 3))
    a = (rng.random(n) < 0.5).astype(int)
    y = (rng.random(n) < 0.2).astype(int)
    pop = np.ones(n, bool)
    pop[np.flatnonzero(a == 1)[10:]] = False                    # keep only 10 treated patients
    res = estimate_single(y, a, x, population=pop, max_frac_trimmed=1.0)
    check("insufficient support after trimming" in str(res.note),
          "single-drug AIPW refuses an arm of 10 patients after trimming", failures)


def main() -> None:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        print("1. sequence-length leak"); test_leak(failures)
        print("2. Collate"); test_collate(failures)
        print("3. build_sequences"); test_build_sequences(failures)
        print("4. token removal"); test_drop_codes(failures)
        print("5. status codes"); test_status(failures)
        print("6. drug classes"); test_groups(tmp, failures)
        print("7-8. exposure, outcomes, covariates"); test_exposure_and_outcomes(failures)
        print("9. ensemble"); test_ensemble(tmp, failures)
        print("10. 27_swap_v2.sh"); test_swap(tmp, failures)
        print("11. collection"); test_collection(tmp, failures)
    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
