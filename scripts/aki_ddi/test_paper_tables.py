"""Check the paper tables (paper_tables.py) and the prediction benchmark's calibration helpers.

    python scripts/aki_ddi/test_paper_tables.py

Builds a synthetic cohort (make_synthetic_cache.py, build_aki_cohort.py). It writes ensemble
heads for NSAID + RAAS whose propensities come from a model of the arms on the patients'
characteristics, so who is trimmed and how much weighting improves balance are known. It then checks:
1. Table 1 counts equal the cohort's own;
2. the pair table's arm counts, trimmed share and kept/trimmed descriptions;
3. that weighting improves balance and that the SMD matches a direct computation;
4. that small cells are suppressed, dose-pair heads are skipped and heads from another cohort
   are refused.

The calibration helpers are checked on simulated scores with a known answer:
- calibrated probabilities give intercept 0 and slope 1;
- probabilities shifted on the logit scale are detected, and Platt scaling fixes them;
- the bootstrap interval covers the AUROC.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
GROUPS = ROOT / "aki_ddi_ingredient_groups.json"
sys.path.insert(0, str(HERE))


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


def main() -> None:
    from paper_tables import PAIR_CHARS, char_matrix, smd
    from run_ddi_analysis import outcome_mask
    from run_transformer_causal import cohort_fingerprint
    import prediction_benchmark as pb

    failures: list[str] = []
    work = Path(tempfile.mkdtemp(prefix="aki_paper_tables_"))
    cache, cohort_path, tables, heads = work / "cache", work / "cohort.parquet", work / "tables", work / "heads"
    run([PY, HERE / "make_synthetic_cache.py", "--cache", cache, "--seed", 3, "--groups", GROUPS])
    run([PY, HERE / "build_aki_cohort.py", "--cache", cache, "--out", cohort_path, "--groups", GROUPS])
    cohort = pd.read_parquet(cohort_path)
    n = len(cohort)
    print(f"synthetic cohort: {n:,} patients in {work}")

    # Ensemble heads for NSAID + RAAS: propensities from a multinomial model of the arms on the
    # patients' characteristics, so weighting by them should balance those characteristics.
    arm = (cohort["exp_NSAID"].to_numpy() + 2 * cohort["exp_RAAS"].to_numpy()).astype(int)
    x = char_matrix(cohort)
    xf = x.fillna(x.median()).to_numpy()
    xf = (xf - xf.mean(axis=0)) / np.where(xf.std(axis=0) > 0, xf.std(axis=0), 1)
    e = LogisticRegression(max_iter=2000).fit(xf, arm).predict_proba(xf)
    rng = np.random.default_rng(0)
    low = rng.choice(n, size=40, replace=False)          # 40 patients pushed below the trim
    e[low] = np.array([0.004, 0.332, 0.332, 0.332])
    rows = np.arange(n)
    heads.mkdir(parents=True)
    common = {"group": np.array("kidney_failure"), "calibrated": np.array(False), "rows": rows,
              "arm": arm.astype(np.int8), "e": e.astype(np.float32), "e_cal": e.astype(np.float32),
              "outcomes": np.array(["kidney_failure"]), "n_seeds": np.array(5)}
    np.savez_compressed(heads / "NSAID_x_RAAS__kidney_failure.npz", target=np.array("NSAID:RAAS"),
                        fingerprint=np.array(cohort_fingerprint(cohort)), **common)
    np.savez_compressed(heads / "NSAID@dose_x_RAAS__kidney_failure.npz", target=np.array("NSAID@dose:RAAS"),
                        fingerprint=np.array(cohort_fingerprint(cohort)), **common)
    keep = e.min(axis=1) >= 0.01

    run([PY, HERE / "paper_tables.py", "--cohort", cohort_path, "--groups", GROUPS, "--extra_outcomes",
         "--heads_dir", heads, "--tables", tables, "--min_cell", 1])

    print("1. Table 1")
    t1 = pd.read_csv(tables / "table1.csv")
    get = lambda c: t1.loc[t1["characteristic"] == c].iloc[0]  # noqa: E731
    check(int(get("Patients")["n"]) == n, f"patients = {n:,}", failures)
    check(int(get("Male")["n"]) == int(cohort["is_male"].sum()), "male count", failures)
    check(int(get("NSAID")["n"]) == int(cohort["exp_NSAID"].sum()), "NSAID exposure count", failures)
    check(abs(get("Age, years")["mean"] - cohort["age"].mean()) < 1e-9, "mean age", failures)
    kf = get("Kidney failure, days 90-820")
    m = outcome_mask(cohort, "kidney_failure")
    check(int(kf["at_risk"]) == int(m.sum()) and int(kf["events"]) == int(cohort.loc[m, "y_kidney_failure"].sum()),
          "kidney failure at risk and events", failures)
    nr = t1[t1["characteristic"].str.startswith("Renal non-recovery")]
    check(len(nr) == 1 and nr.iloc[0]["measured"] <= nr.iloc[0]["at_risk"], "non-recovery: measured <= eligible", failures)
    stages = t1[t1["section"] == "KDIGO stage of the index AKI"]["n"].sum()
    check(int(stages) == n, "KDIGO stages (incl. not staged) add up to the cohort", failures)

    print("2. pair table")
    ov = pd.read_csv(tables / "pair_overlap.csv")
    check(len(ov) == 1 and ov.iloc[0]["pair"] == "NSAID + RAAS", "one plain pair; the dose pair is skipped", failures)
    r = ov.iloc[0]
    check(int(r["n_population"]) == n and int(r["n_trimmed"]) == int((~keep).sum()) >= 40,
          f"trimmed {int(r['n_trimmed'])} (>= the 40 planted)", failures)
    counts = np.bincount(arm, minlength=4)
    kept_counts = np.bincount(arm[keep], minlength=4)
    check(all(int(r[f"n_{a}_all"]) == counts[j] and int(r[f"n_{a}_kept"]) == kept_counts[j]
              for j, a in enumerate(["neither", "A_only", "B_only", "both"])), "arm counts before and after trimming", failures)
    check(abs(r["age__kept"] - cohort.loc[keep, "age"].mean()) < 1e-9
          and abs(r["age__trimmed"] - cohort.loc[~keep, "age"].mean()) < 1e-9, "kept vs trimmed mean age", failures)

    print("3. balance")
    bal = pd.read_csv(tables / "pair_balance.csv")
    check(set(bal["characteristic"]) <= {lab for _, lab, _ in PAIR_CHARS} and len(bal) > 5, "one row per characteristic", failures)
    worst_before, worst_after = bal["max_abs_smd_unweighted"].max(), bal["max_abs_smd_weighted"].max()
    check(worst_after < worst_before, f"weighting improves the worst SMD ({worst_before:.3f} -> {worst_after:.3f})", failures)
    xk, ak = x[keep].reset_index(drop=True), arm[keep]
    w = 1 / np.clip(e[keep][np.arange(keep.sum()), ak], 0.01, 1)
    v = xk["age"].to_numpy()
    direct = max(abs(np.average(v[ak == a], weights=w[ak == a]) - v.mean()) / v.std() for a in range(4))
    got = bal.loc[bal["characteristic"] == "Age, years", "max_abs_smd_weighted"].iloc[0]
    check(abs(direct - got) < 1e-9 and abs(smd(xk[["age"]], ak, w, 4)["age"] - direct) < 1e-12,
          f"weighted SMD for age = direct computation ({got:.4f})", failures)

    print("4. suppression and refusal")
    small = int(kept_counts.min())
    run([PY, HERE / "paper_tables.py", "--cohort", cohort_path, "--groups", GROUPS, "--extra_outcomes",
         "--heads_dir", heads, "--tables", work / "t_small", "--min_cell", small + 1, "--skip", "table1"])
    ov2 = pd.read_csv(work / "t_small" / "pair_overlap.csv").iloc[0]
    j = int(np.argmin(kept_counts))
    check(pd.isna(ov2[f"n_{['neither', 'A_only', 'B_only', 'both'][j]}_kept"]), f"an arm of {small} is suppressed at --min_cell {small + 1}", failures)
    other = cohort.iloc[::-1].reset_index(drop=True)
    other.to_parquet(work / "other.parquet", index=False)
    bad = run([PY, HERE / "paper_tables.py", "--cohort", work / "other.parquet", "--groups", GROUPS, "--extra_outcomes",
               "--heads_dir", heads, "--tables", work / "t_bad", "--skip", "table1"], ok=False)
    check(bad.returncode != 0 and "different cohort" in bad.stdout + bad.stderr, "heads from another cohort are refused", failures)

    print("5. calibration helpers (prediction_benchmark.py)")
    rng = np.random.default_rng(1)
    lp = rng.normal(-3, 1.2, 200_000)
    p = 1 / (1 + np.exp(-lp))
    y = (rng.random(len(p)) < p).astype(int)
    a, b = pb.calibration(y, p)
    check(abs(a) < 0.03 and abs(b - 1) < 0.03, f"calibrated scores: intercept {a:+.3f}, slope {b:.3f}", failures)
    inflated = 1 / (1 + np.exp(-(lp + 1.0)))           # what a focal loss does, roughly
    a2, _ = pb.calibration(y, inflated)
    check(abs(a2 + 1.0) < 0.05, f"inflated scores: intercept {a2:+.3f} (expected -1)", failures)
    half = len(y) // 2
    fixed = pb.platt(y[:half], inflated[:half], inflated[half:], True)
    a3, b3 = pb.calibration(y[half:], fixed)
    brier_raw = np.mean((inflated[half:] - y[half:]) ** 2)
    brier_fix = np.mean((fixed - y[half:]) ** 2)
    check(abs(a3) < 0.05 and abs(b3 - 1) < 0.05 and brier_fix < brier_raw,
          f"Platt fixes them: intercept {a3:+.3f}, slope {b3:.3f}, Brier {brier_raw:.4f} -> {brier_fix:.4f}", failures)
    boot = pb.bootstrap(y[half:], {"m": inflated[half:]}, 200, 0)
    lo, hi = np.percentile(boot["m"]["auroc"], [2.5, 97.5])
    auc = roc_auc_score(y[half:], inflated[half:])
    check(lo < auc < hi and hi - lo < 0.02, f"bootstrap AUROC interval [{lo:.3f}, {hi:.3f}] covers {auc:.3f}", failures)
    rel = pd.DataFrame(pb.reliability("m", "platt", y[half:], fixed, 10, 11))
    check(len(rel) == 10 and rel["n"].sum() == len(y) - half
          and (rel["observed_rate"] - rel["mean_predicted"]).abs().max() < 0.02,
          "10 reliability bins on the diagonal after Platt scaling", failures)
    rel_big = pd.DataFrame(pb.reliability("m", "platt", y[half:], fixed, 10, 10**6))
    check(rel_big["events"].isna().all() and rel_big["observed_rate"].isna().all(), "small bins are suppressed", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
