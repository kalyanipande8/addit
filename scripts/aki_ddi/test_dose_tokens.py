"""Check the dose-aware analysis and statin intensity end to end on a synthetic cohort.

    python scripts/aki_ddi/test_dose_tokens.py [--work /path/to/scratch]

Builds the synthetic cohort and sequences as test_same_population.py does, gives the medication
records strengths, and checks that

  1. build_sequences.py --dose reproduces the unweighted medication tokens exactly, adds weights
     2*sigmoid(z) in (0, 2) with 1 for a token without a dose, and refuses a cache whose tokens
     differ;
  2. Collate drops a masked target's dose weights together with its tokens;
  3. the plumbing is exact: weights of 1 give the unweighted estimate to the last digit, and the
     real weights change it;
  4. AIPW's dose covariates are the other classes' doses, never the target's, and change the
     AIPW estimate (compare_same_population.py --dose_covariates);
  5. compare_methods.py takes the single drugs' AIPW refit where there is no AIPW sweep;
  6. dose_categories.py assigns ACC/AHA intensity from the last oral fill, and STATIN@intensity
     compares high with moderate users, leaving low out and counting them;
  7. compare_variants.py decides on the negative controls alone.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
GROUPS = ROOT / "aki_ddi_ingredient_groups.json"


def run(cmd: list, ok: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {' '.join(str(c) for c in cmd[1:3])}")
    return r


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def write_cache(d: Path, df: pd.DataFrame, fingerprint: str | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part_00000.parquet", index=False)
    (d / "_DONE").write_text(f"{len(df)}\n")
    if fingerprint:
        (d / "cohort_fingerprint.txt").write_text(fingerprint + "\n")


def estimate(path: Path, outcome: str = "kidney_failure", col: str = "ate") -> float:
    d = pd.read_csv(path)
    return float(d.loc[d["outcome"] == outcome, col].iloc[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="aki_dose_tokens_"))
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    from extract_sequences import cohort_fingerprint
    from test_transformer_pipeline import make_seq_cache
    failures: list[str] = []

    cache, cohort_path = work / "cache", work / "cohort.parquet"
    print(f"synthetic cohort in {work}")
    run([PY, HERE / "make_synthetic_cache.py", "--cache", cache, "--seed", 2, "--groups", GROUPS,
         "--severity_observed", "--n", 12000])
    run([PY, HERE / "build_aki_cohort.py", "--cache", cache, "--out", cohort_path, "--groups", GROUPS])
    cohort = pd.read_parquet(cohort_path)
    make_seq_cache(cohort, src_dir=cache, work=work)
    seq = work / "sequences"
    run([PY, HERE / "build_sequences.py", "--cache", work / "cache", "--cohort", cohort_path, "--out_dir", seq])
    fp = cohort_fingerprint(cohort["patient_id"].astype(str))

    print("1. dose-weighted sequences")
    rng = np.random.default_rng(0)
    med = pd.read_parquet(work / "cache" / "seq_med" / "part_00000.parquet")
    mg = rng.choice([5.0, 10.0, 20.0, 40.0, 80.0], size=len(med))
    med_dose = med.assign(log_mg=np.where(rng.random(len(med)) < 0.3, np.nan, np.log(mg)).astype(np.float32),
                          route="Oral Product")
    write_cache(work / "cache" / "seq_med_dose", med_dose, fp)
    seq_dose = work / "sequences_dose"
    run([PY, HERE / "build_sequences.py", "--cache", work / "cache", "--cohort", cohort_path, "--dose",
         "--check_against", seq, "--out_dir", seq_dose])
    a, b = np.load(seq / "med.npz", allow_pickle=True), np.load(seq_dose / "med.npz", allow_pickle=True)
    check(all(np.array_equal(a[k], b[k]) for k in ("offsets", "codes", "rel")) and list(a["vocab"]) == list(b["vocab"]),
          "the dose-weighted medication tokens are exactly the unweighted ones", failures)
    w = b["dose_w"]
    check(len(w) == len(b["codes"]) and bool(((w > 0) & (w < 2)).all()) and (w == 1).any() and (w != 1).any(),
          f"weights in (0, 2), 1 without a dose ({(w != 1).mean():.0%} of tokens weighted)", failures)
    bad = work / "cache_bad"
    shutil.copytree(work / "cache", bad)
    write_cache(bad / "seq_med_dose", med_dose.iloc[1:], fp)
    r = run([PY, HERE / "build_sequences.py", "--cache", bad, "--cohort", cohort_path, "--dose",
             "--check_against", seq, "--out_dir", work / "sequences_bad"], ok=False)
    check(r.returncode != 0 and not (work / "sequences_bad" / "med.npz").exists(),
          "a cache whose tokens differ is refused and nothing is written", failures)

    print("2. a masked target's weights go with its tokens")
    import tx_data as D
    from tx_causal import masked_luts
    seqs = D.Sequences(seq_dose)
    spec = json.loads(GROUPS.read_text())
    luts = masked_luts(seqs.lookup_tables(np.arange(len(cohort)), 1), seqs, {str(c) for c in spec["NSAID"]["codes"]})
    off, codes, _, vocab = seqs.arr["med"]
    nsaid = np.isin(np.asarray(vocab).astype(str), [str(c) for c in spec["NSAID"]["codes"]])
    i = int(next(j for j in range(len(cohort)) if nsaid[codes[off[j]:off[j + 1]]].any()
                 and (~nsaid[codes[off[j]:off[j + 1]]]).any()))
    batch = D.Collate(seqs, luts, np.zeros((len(cohort), 1), np.float32), None, dose=True)([i])
    keep = luts["med"][codes[off[i]:off[i + 1]]] > 0
    n = int(keep.sum())
    check(np.allclose(batch["med_w"][0, :n].numpy(), seqs.dose["med"][off[i]:off[i + 1]][keep])
          and not nsaid[codes[off[i]:off[i + 1]][keep]].any(),
          f"patient {i}: {int((~keep).sum())} NSAID tokens and their weights dropped, the rest aligned", failures)

    print("3. the transformer with dose weights")
    common = ["--cohort", cohort_path, "--groups", GROUPS, "--outcome_groups", "kidney_failure", "--workers", "0",
              "--min_freq", "1", "--epochs", "1"]
    seq_ones = work / "sequences_ones"
    shutil.copytree(seq_dose, seq_ones)
    z = dict(np.load(seq_ones / "med.npz", allow_pickle=True))
    z["dose_w"] = np.ones_like(z["dose_w"])
    np.savez(seq_ones / "med.npz", **z)
    for name, extra in (("plain", ["--seq_dir", seq]), ("ones", ["--seq_dir", seq_ones, "--dose_tokens"]),
                        ("dose", ["--seq_dir", seq_dose, "--dose_tokens", "--save_heads", "--heads_dir", work / "heads"])):
        run([PY, HERE / "run_transformer_causal.py", "--target", "NSAID", *common, *extra,
             "--tables", work / f"tables_{name}"])
    est = {k: estimate(work / f"tables_{k}" / "by_target" / "tx_single__NSAID.csv") for k in ("plain", "ones", "dose")}
    check(est["ones"] == est["plain"], f"weights of 1 reproduce the unweighted estimate exactly ({est['plain']:+.6f})",
          failures)
    check(est["dose"] != est["plain"], f"the real weights change it ({est['dose']:+.6f})", failures)
    check(bool(pd.read_csv(work / "tables_dose" / "by_target" / "tx_single__NSAID.csv")["dose_tokens"].all()),
          "the result rows record --dose_tokens", failures)
    r = run([PY, HERE / "run_transformer_causal.py", "--target", "NSAID", *common, "--seq_dir", seq, "--dose_tokens",
             "--tables", work / "tables_x"], ok=False)
    check(r.returncode != 0 and "no dose weights" in (r.stdout + r.stderr),
          "--dose_tokens on sequences without weights is refused", failures)

    print("4. AIPW's dose covariates")
    from run_ddi_analysis import build_covariates, overlap_closure
    dosed = cohort.copy()
    for g in ("NSAID", "STATIN", "DIURETIC"):
        if f"exp_{g}" in dosed.columns:
            user = dosed[f"exp_{g}"].to_numpy() == 1
            dosed[f"dose_z_{g}"] = np.where(user & (rng.random(len(dosed)) < 0.6), rng.normal(size=len(dosed)), np.nan)
    dosed_path = work / "cohort_dosed.parquet"
    dosed.to_parquet(dosed_path, index=False)
    groups = sorted(g for g in spec if f"exp_{g}" in dosed.columns)
    _, cols = build_covariates(dosed, groups, exclude=overlap_closure(spec, ("NSAID",)), dose=True)
    _, plain_cols = build_covariates(dosed, groups, exclude=overlap_closure(spec, ("NSAID",)))
    added = sorted(set(cols) - set(plain_cols))
    check("dose_z_STATIN" in added and "dose_unknown_STATIN" in added and not any("NSAID" in c for c in added),
          f"dose covariates added for the other classes only: {added}", failures)
    for name, extra in (("plain", []), ("dose", ["--dose_covariates"])):
        run([PY, HERE / "compare_same_population.py", "--target", "NSAID", "--heads_dir", work / "heads",
             "--cohort", dosed_path, "--groups", GROUPS, "--tables", work / f"samepop_{name}", *extra])
    aipw = {k: pd.read_csv(work / f"samepop_{k}" / "by_target_common" / "common__NSAID.csv").set_index("outcome")
            .loc["kidney_failure", "aipw_own_est"] for k in ("plain", "dose")}
    check(aipw["plain"] != aipw["dose"], f"they change AIPW's estimate ({aipw['plain']:+.6f} -> {aipw['dose']:+.6f})",
          failures)

    print("5. compare_methods without an AIPW sweep")
    td = work / "tables_dose"
    run([PY, HERE / "compare_same_population.py", "--target", "NSAID", "--heads_dir", work / "heads",
         "--cohort", dosed_path, "--groups", GROUPS, "--tables", td, "--dose_covariates"])
    run([PY, HERE / "compare_same_population.py", "--collect", "--tables", td])
    run([PY, HERE / "run_transformer_causal.py", "--collect", "--tables", td])
    run([PY, HERE / "merge_results.py", "--tables", td])
    rep = run([PY, HERE / "compare_methods.py", "--tables", td, "--tx", "tx", "--kind", "single"]).stdout
    mc = pd.read_csv(td / "method_comparison.csv")
    row = mc[(mc["kind"] == "single") & (mc["outcome"] == "kidney_failure")].iloc[0]
    check("aki_single_ate_samepop.csv" in rep and abs(row["aipw_est"] - aipw["dose"]) < 1e-12,
          "single drugs take AIPW's refit (with dose covariates) where there is no sweep", failures)

    print("6. statin intensity")
    users = cohort.loc[cohort["exp_STATIN"] == 1, ["patient_id", "index_day"]].head(90).reset_index(drop=True)
    plan = [("83367", "80 MG", 2), ("83367", "20 MG", 1), ("36567", "10 MG", 0)]   # high, moderate, low
    rows = []
    for j, (pid, day) in enumerate(zip(users["patient_id"], users["index_day"])):
        code, strength, _ = plan[j % 3]
        rows.append({"patient_id": pid, "code": code, "day": day - 30, "strength": strength, "route": "Oral Product"})
        rows.append({"patient_id": pid, "code": "83367", "day": day - 200, "strength": "40 MG", "route": "Oral Product"})
    med_cache = work / "statin_cache"
    write_cache(med_cache / "medications", pd.DataFrame(rows))
    cat_file = work / "dose_categories.parquet"
    run([PY, HERE / "dose_categories.py", "--cache", med_cache, "--cohort", cohort_path, "--out", cat_file])
    cat = pd.read_parquet(cat_file).set_index("patient_id")["intensity_STATIN"]
    want = {pid: plan[j % 3][2] for j, pid in enumerate(users["patient_id"])}
    check(all(cat[p] == v for p, v in want.items()) and cat.drop(list(want)).isna().all(),
          "intensity from the last oral fill before index (an earlier 40 mg does not count); none elsewhere", failures)
    run([PY, HERE / "run_transformer_causal.py", "--target", "STATIN@intensity", *common, "--seq_dir", seq,
         "--extra_outcomes", cat_file, "--tables", work / "tables_intensity"])
    from run_ddi_analysis import outcome_mask
    d = pd.read_csv(work / "tables_intensity" / "by_target" / "tx_dose__STATIN@intensity.csv")
    r0 = d[d["outcome"] == "kidney_failure"].iloc[0]
    at_risk = outcome_mask(cohort, "kidney_failure")
    level = cohort["patient_id"].map(want)
    n_high, n_mod = int((at_risk & (level == 2)).sum()), int((at_risk & (level == 1)).sum())
    check(int(r0["n_treated"]) == n_high and int(r0["n_control"]) == n_mod and int(r0["n_users_low_intensity"]) == 30,
          f"STATIN@intensity: high ({n_high}) vs moderate ({n_mod}) users at risk; the 30 low counted and left out",
          failures)

    print("7. compare_variants decides on the negative controls")
    base = {"kind": "single", "target": "NSAID", "population": "all"}
    for name, scale in (("vm", 1.0), ("vd", 0.5)):
        rows = [{**base, "outcome": o, "tx_est": scale * e, "tx_lo": scale * e - .002, "tx_hi": scale * e + .002,
                 "aipw_est": e, "aipw_lo": e - .002, "aipw_hi": e + .002}
                for o, e in (("nc_lipoma", .003), ("nc_ingrown_nail", -.001), ("kidney_failure", .05))]
        (work / name).mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(work / name / "method_comparison.csv", index=False)
    out = run([PY, HERE / "compare_variants.py", "--main", work / "vm", "--dose", work / "vd"]).stdout
    check("dose-aware analysis is PRIMARY" in out and (work / "vd" / "variant_comparison.csv").exists(),
          "the analysis with the smaller negative-control bias becomes primary; kidney outcomes not used", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
