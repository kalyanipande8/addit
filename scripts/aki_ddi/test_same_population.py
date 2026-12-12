"""Check the method comparison on a synthetic cohort: compare_same_population.py and compare_methods.py.

    python scripts/aki_ddi/test_same_population.py --work /path/to/scratch

Builds a synthetic cohort (make_synthetic_cache.py, severity observed), runs the transformer
estimator with --save_heads and the AIPW baselines on NSAID and NSAID + RAAS, then checks that

  1. AIPW given its own overlap mask as `population` reproduces the ordinary AIPW estimate
     exactly, so the common-population AIPW differs from the main one only by the population;
  2. the saved heads reproduce the main transformer table (tx_own == the table's estimate);
  3. the common population is no larger than either method's own, and both estimators are
     evaluated on the same number of patients there;
  4. compare_methods.py runs on the tables and carries the same-population columns;
  5. both methods' nuisance models are scored (AUROC etc. in range) on the common patients;
  6. the two-seed ensemble (ensemble_seeds.py) averages the heads exactly, adds the seed spread
     to its interval, and flows through collect / merge / compare_methods --tx txens;
  7. effect_scores.py reports DDI = together - A alone - B alone for both methods;
  8. prediction_benchmark.py scores the Part 1 transformer and three baselines on one split;
  9. the drug pairs without the trimmed-share limit: --max_frac_trimmed reaches the ensemble and
     both estimators, AIPW refitted on the pairs reproduces the AIPW sweep and is what
     compare_methods.py shows for them, and an arm emptied by trimming is refused.
"""
from __future__ import annotations

import argparse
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
TARGETS = ["NSAID", "NSAID:RAAS"]


def run(cmd: list) -> str:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {' '.join(str(c) for c in cmd[1:3])}")
    return r.stdout


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=None, help="Scratch directory (default: a new temp dir)")
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="aki_samepop_"))
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    from test_transformer_pipeline import make_seq_cache

    cache, cohort_path, tables, heads = work / "cache", work / "cohort.parquet", work / "tables", work / "heads"
    print(f"synthetic cohort in {work}")
    run([PY, HERE / "make_synthetic_cache.py", "--cache", cache, "--seed", 1, "--groups", GROUPS,
         "--severity_observed"])
    run([PY, HERE / "build_aki_cohort.py", "--cache", cache, "--out", cohort_path, "--groups", GROUPS])
    make_seq_cache(pd.read_parquet(cohort_path), src_dir=cache, work=work)
    run([PY, HERE / "build_sequences.py", "--cache", work / "cache", "--cohort", cohort_path,
         "--out_dir", work / "sequences"])

    common = ["--cohort", cohort_path, "--groups", GROUPS, "--tables", tables]
    for t in TARGETS:
        run([PY, HERE / "run_transformer_causal.py", "--target", t, "--outcome_groups", "kidney_failure",
             "--seq_dir", work / "sequences", "--workers", "0", "--min_freq", "1", "--epochs", args.epochs,
             "--save_heads", "--heads_dir", heads, *common])
        # a second seed, written beside the main run as 14_seed_ensemble.sh does
        run([PY, HERE / "run_transformer_causal.py", "--target", t, "--outcome_groups", "kidney_failure",
             "--seq_dir", work / "sequences", "--workers", "0", "--min_freq", "1", "--epochs", args.epochs,
             "--seed", "43", "--save_heads", "--heads_dir", work / "heads_seed43",
             "--out_dir", tables / "by_target_seed43", *common])
    run([PY, HERE / "run_transformer_causal.py", "--collect", "--tables", tables])
    kf = ["kidney_failure", "kidney_failure_cs", "kidney_failure_or_death"]
    run([PY, HERE / "run_single_drug.py", "--cohort", cohort_path, "--groups", GROUPS, "--drugs", "NSAID",
         "--outcomes", *kf, "--out", tables / "by_outcome/aki_single_ate__kf.csv"])
    run([PY, HERE / "run_ddi_analysis.py", "--cohort", cohort_path, "--groups", GROUPS, "--pairs", "NSAID:RAAS",
         "--outcomes", *kf, "--out", tables / "by_outcome/aki_ddi_ate__kf.csv"])
    run([PY, HERE / "merge_results.py", "--tables", tables])
    for t in TARGETS:
        run([PY, HERE / "compare_same_population.py", "--target", t, "--heads_dir", heads, *common])
    run([PY, HERE / "compare_same_population.py", "--collect", "--tables", tables])
    report = run([PY, HERE / "compare_methods.py", "--tables", tables, "--tx", "tx"])
    for t in TARGETS:
        run([PY, HERE / "ensemble_seeds.py", "--target", t, "--cohort", cohort_path, "--tables", tables,
             "--heads_dirs", heads, work / "heads_seed43", "--ens_dir", work / "heads_ens"])
        run([PY, HERE / "compare_same_population.py", "--target", t, "--heads_dir", work / "heads_ens",
             "--tag", "ens", *common])
    run([PY, HERE / "ensemble_seeds.py", "--collect", "--tables", tables])
    run([PY, HERE / "merge_results.py", "--tables", tables])
    run([PY, HERE / "compare_same_population.py", "--collect", "--tag", "ens", "--tables", tables])
    report_ens = run([PY, HERE / "compare_methods.py", "--tables", tables])
    # A negative limit refuses every estimate, which shows the option reaches every estimator.
    refuse = ["--max_frac_trimmed", "-1"]
    run([PY, HERE / "ensemble_seeds.py", "--target", "NSAID:RAAS", "--cohort", cohort_path,
         "--tables", work / "tables_refuse", "--heads_dirs", heads, work / "heads_seed43",
         "--ens_dir", work / "heads_ens_refuse", *refuse])
    run([PY, HERE / "compare_same_population.py", "--target", "NSAID:RAAS", "--heads_dir", work / "heads_ens",
         "--tag", "refuse", *common, *refuse])
    scores = run([PY, HERE / "effect_scores.py", "--tables", tables, "--outcome", "kidney_failure"])
    perf = run([PY, HERE / "te_performance.py", "--tables", tables, "--synthetic", work / "none.csv"])
    run([PY, HERE / "train_transformer.py", "--cohort", cohort_path, "--seq_dir", work / "sequences",
         "--out", work / "transformer", "--epochs", "1", "--workers", "0", "--min_freq", "1"])
    run([PY, HERE / "encode_phi.py", "--out", work / "transformer", "--workers", "0"])
    bench = run([PY, HERE / "prediction_benchmark.py", "--cohort", cohort_path, "--groups", GROUPS,
                 "--transformer", work / "transformer", "--tables", tables, "--n_boot", "50"])
    failures: list[str] = []

    print("1. AIPW with its own overlap mask as `population` reproduces the ordinary estimate")
    from ddi_estimator import estimate_pair, overlap_pair
    from run_ddi_analysis import build_covariates, outcome_arrays, outcome_rows, overlap_closure
    from single_estimator import estimate_single, overlap_single
    import json
    cohort = pd.read_parquet(cohort_path)
    spec = json.loads(GROUPS.read_text())
    groups = sorted(g for g in spec if f"exp_{g}" in cohort.columns)
    base = outcome_rows(cohort, "kidney_failure")
    y, r = outcome_arrays(base, "kidney_failure")
    a, b = base["exp_NSAID"].to_numpy(), base["exp_RAAS"].to_numpy()
    x1, _ = build_covariates(base, groups, exclude=overlap_closure(spec, ("NSAID",)), outcome="kidney_failure")
    x2, _ = build_covariates(base, groups, exclude=overlap_closure(spec, ("NSAID", "RAAS")), outcome="kidney_failure")
    s0 = estimate_single(y, a, x1, group="NSAID", outcome="kidney_failure")
    s1 = estimate_single(y, a, x1, group="NSAID", outcome="kidney_failure", population=overlap_single(y, a, x1))
    check(s0.ate == s1.ate and s0.ate_se == s1.ate_se and s0.n_trimmed == s1.n_trimmed,
          f"single: {s0.ate:+.6f} == {s1.ate:+.6f}", failures)
    p0 = estimate_pair(y, a, b, x2, group_a="NSAID", group_b="RAAS", outcome="kidney_failure")
    p1 = estimate_pair(y, a, b, x2, group_a="NSAID", group_b="RAAS", outcome="kidney_failure",
                       population=overlap_pair(y, a, b, x2))
    check(p0.ddi_ate == p1.ddi_ate and p0.ddi_ate_se == p1.ddi_ate_se and p0.n_trimmed == p1.n_trimmed,
          f"pair: {p0.ddi_ate:+.6f} == {p1.ddi_ate:+.6f}", failures)

    print("2-3. same-population table")
    c = pd.read_csv(tables / "method_comparison_common.csv")
    m = pd.read_csv(tables / "method_comparison.csv")
    check(len(c) == 2 * len(kf), f"one row per target and outcome ({len(c)})", failures)
    check(bool(m["heads_match"].all()), "saved heads reproduce the main transformer table", failures)
    check(bool((c["frac_kept_both"] <= c[["frac_kept_tx", "frac_kept_aipw"]].min(axis=1) + 1e-12).all()),
          "common population is no larger than either method's own", failures)
    est = c[c["tx_common_est"].notna() & c["aipw_common_est"].notna()]
    check(len(est) > 0 and bool((est["tx_common_n"] == est["aipw_common_n"]).all()),
          "both estimators analysed the same number of patients on the common population", failures)
    pair = c[c["target"] == "NSAID + RAAS"]
    check(bool((pair["frac_kept_both"] < 1).all()) and bool(pair["tx_common_est"].notna().all()),
          "the pair is trimmed by both methods and still estimated on the common population", failures)
    aipw_main = pd.read_csv(tables / "aki_single_ate.csv")
    row = c[(c["target"] == "NSAID") & (c["outcome"] == "kidney_failure")].iloc[0]
    main_keep = 1 - aipw_main.set_index("outcome").loc["kidney_failure", "frac_trimmed"]
    check(abs(row["frac_kept_aipw"] - main_keep) < 1e-12, "AIPW's overlap mask matches its main run's trimming", failures)

    print("5. nuisance metrics on the common patients")
    ce = pd.read_csv(tables / "method_comparison_common_ens.csv")
    for m in ("tx", "aipw"):
        au = ce[f"{m}_outcome_auroc"]
        check(bool(au.notna().all() and au.between(0.5, 1).all()), f"{m} outcome AUROC in (0.5, 1]: {au.round(3).tolist()}", failures)
        pa = ce[f"{m}_propensity_auroc"]
        check(bool(pa.notna().all() and pa.between(0.5, 1).all()), f"{m} propensity AUROC in (0.5, 1]", failures)

    print("6. seed ensemble")
    h1 = np.load(heads / "NSAID__kidney_failure.npz")
    h2 = np.load(work / "heads_seed43" / "NSAID__kidney_failure.npz")
    he = np.load(work / "heads_ens" / "NSAID__kidney_failure.npz")
    check(np.allclose(he["q__kidney_failure"], (h1["q__kidney_failure"].astype(float) + h2["q__kidney_failure"]) / 2, atol=1e-6)
          and int(he["n_seeds"]) == 2, "ensemble heads are the per-patient mean of the two seeds", failures)
    ens = pd.read_csv(tables / "aki_single_ate_txens.csv").set_index("outcome")
    r = ens.loc["kidney_failure"]
    check(np.isfinite(r["seed_sd"]) and r["ate_se"] >= r["ate_se_if"] - 1e-12 and int(r["n_seeds"]) == 2,
          f"ensemble interval adds the seed spread (SD {r['seed_sd']:.4f}; se {r['ate_se_if']:.4f} -> {r['ate_se']:.4f})", failures)
    check("transformer ensemble" in report_ens and "both on common patients" in report_ens,
          "compare_methods picks up the ensemble and its same-population file", failures)

    print("7. effect scores")
    es = pd.read_csv(tables / "effect_scores.csv")
    prs = es[(es["kind"] == "pair") & es["ddi"].notna()]
    check(len(prs) == 2 and np.allclose(prs["ddi"], prs["together"] - prs["a_alone"] - prs["b_alone"], atol=1e-9),
          "DDI = together - A alone - B alone, for both methods", failures)
    check("DDI = together − A alone − B alone" in scores and "SINGLE DRUGS" in scores, "effect_scores prints both tables", failures)
    check("NUISANCE MODELS" in perf and "outcome AUROC" in perf, "te_performance prints the nuisance table", failures)

    print("8. prediction benchmark")
    pb = pd.read_csv(tables / "prediction_benchmark_kidney_failure.csv")
    check(len(pb) == 4 and pb["auroc"].between(0, 1).all() and pb["f1"].between(0, 1).all()
          and pb.loc[pb["model"] == "Linear SVM", "brier"].isna().all(),
          f"4 models scored on one test set (AUROC {pb['auroc'].round(3).tolist()})", failures)
    check(bool((pb["auroc_lo"] <= pb["auroc"]).all() and (pb["auroc"] <= pb["auroc_hi"]).all()
               and pb["brier_platt"].notna().all() and pb["cal_slope_platt"].notna().all()
               and pb.loc[pb["model"] == "Linear SVM", "cal_slope"].isna().all()
               and pb.loc[pb["model"].str.startswith("Transformer"), "auroc_diff_vs_transformer"].eq(0).all()),
          "bootstrap intervals, Platt-recalibrated Brier and calibration slope for every model", failures)
    pc = pd.read_csv(tables / "prediction_calibration_kidney_failure.csv")
    check(set(pc["scores"]) == {"raw", "platt"} and (pc.groupby(["model", "scores"])["n"].sum() == pb["n_test"].iloc[0]).all(),
          "reliability bins cover the test set, raw and recalibrated", failures)

    print("9. drug pairs without the trimmed-share limit")
    cap_tx = pd.read_csv(work / "tables_refuse" / "by_target_ensemble" / "tx_pairs__NSAID_x_RAAS.csv")
    cap_sp = pd.read_csv(tables / "by_target_common_refuse" / "common__NSAID_x_RAAS.csv")
    check(bool(cap_tx["ddi_ate"].isna().all() and cap_tx["note"].str.contains("no common support").all()
               and cap_sp["tx_own_est"].isna().all() and cap_sp["aipw_own_est"].isna().all()),
          "--max_frac_trimmed reaches the ensemble and both estimators of the same-population run", failures)
    sp = pd.read_csv(tables / "aki_ddi_ate_samepop_ens.csv")
    sweep = pd.read_csv(tables / "aki_ddi_ate.csv")
    both = sp.merge(sweep, on=["pair", "outcome"], suffixes=("_sp", "_sweep"))
    check(len(both) == len(kf) and np.allclose(both["ddi_ate_sp"], both["ddi_ate_sweep"], rtol=0, atol=1e-12),
          f"AIPW refitted on the pair reproduces the AIPW sweep ({len(both)} outcomes)", failures)
    mc = pd.read_csv(tables / "method_comparison.csv")
    shown = mc[mc["kind"] == "pairs"].merge(sp, left_on=["target", "outcome"], right_on=["pair", "outcome"])
    check(len(shown) == len(kf) and np.allclose(shown["aipw_est"], shown["ddi_ate"], rtol=0, atol=1e-12)
          and "aki_ddi_ate_samepop_ens.csv" in report_ens,
          "compare_methods shows that refit as AIPW's pair estimate", failures)
    from types import SimpleNamespace
    from tx_causal import estimate as tx_estimate
    rng = np.random.default_rng(0)
    n = 4000
    arm_s = rng.integers(0, 4, n)
    y_s = rng.binomial(1, 0.1, n).astype(float)
    e_s, q_s = np.full((n, 4), 0.25), np.full((n, 4), 0.1)
    half = rng.random(n) < 0.5
    est = lambda keep, limit: tx_estimate(("A", "B"), "y", y_s, arm_s, e_s, q_s, None, None, keep,  # noqa: E731
                                          SimpleNamespace(trim=0.01, clip=0.01, clip_r=0.05,
                                                          max_frac_trimmed=limit, min_cell=25))
    capped, free = est(half, 0.40), est(half, 1.0)
    check("no common support" in capped.note and np.isnan(capped.ddi_ate) and np.isfinite(free.ddi_ate),
          "half the patients trimmed: refused under the 40% limit, estimated without it", failures)
    thin = np.ones(n, bool)
    thin[np.flatnonzero(arm_s == 3)[10:]] = False
    t = est(thin, 1.0)
    check("after trimming" in t.note and np.isnan(t.ddi_ate) and t.n_analyzed == 0,
          f"an arm left with 10 patients after trimming is refused ({t.note})", failures)

    print("4. compare_methods.py")
    check("AGREEMENT BY OUTCOME" in report and "both on common patients" in report,
          "prints the side-by-side table with the same-population columns", failures)
    print()
    print("\n".join(scores.splitlines()[:14]))
    print("\n".join(bench.splitlines()[-8:]))
    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
