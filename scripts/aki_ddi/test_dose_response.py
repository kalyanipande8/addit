"""Check the dose-response targets of the transformer estimator end to end on synthetic data.

    python scripts/aki_ddi/test_dose_response.py [--work /tmp/aki_dose_test]

Builds a small synthetic cohort and its sequences (as test_pipeline_end_to_end.py and
test_transformer_pipeline.py do), gives 70% of the NSAID users a recorded dose that is pure
noise and the rest none, then runs NSAID@dose, NSAID@fills and the dose x drug target
NSAID@dose:RAAS for two seeds and their ensemble. Neither the dose nor the number of fills
enters the generated risk, so the true high-versus-low effect is zero, and so is the difference
in RAAS's effect between high and low NSAID dose. The checks: only users are analysed, users
without a dose are left out of the dose targets and counted, the split is the users' median
(the same for NSAID@dose and NSAID@dose:RAAS), the pair arms are NSAID dose by RAAS, the results
land in their own tables (never among the single-drug or pair ones), and every interval covers
zero.

Then AIPW on the same targets (compare_same_population.py on the ensemble's heads) and the
side-by-side (compare_methods.py --kind dose and --kind pair_dose, te_performance.py): the heads
reproduce the ensemble's estimates, AIPW is estimated on the transformer's arms and its
intervals cover zero, the dose rows stay out of the drug and pair files, and both methods'
models are scored.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_transformer_pipeline import make_seq_cache  # noqa: E402

PY = sys.executable


def run(cmd):
    print("+", " ".join(str(c) for c in cmd[1:4]), "...", flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit(f"command failed: {cmd[1]}")
    return r.stdout


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path("/tmp/aki_dose_test"))
    args = ap.parse_args()
    w = args.work
    w.mkdir(parents=True, exist_ok=True)

    run([PY, HERE / "make_synthetic_cache.py", "--cache", w / "e2e", "--n", "20000"])
    run([PY, HERE / "build_aki_cohort.py", "--cache", w / "e2e", "--out", w / "e2e" / "cohort.parquet"])
    cohort = pd.read_parquet(w / "e2e" / "cohort.parquet")
    make_seq_cache(cohort, w / "e2e", w / "tx")
    run([PY, HERE / "build_sequences.py", "--cache", w / "tx" / "cache", "--cohort", w / "e2e" / "cohort.parquet",
         "--out_dir", w / "tx" / "sequences"])

    rng = np.random.default_rng(7)
    users = cohort["exp_NSAID"].to_numpy() == 1
    has = users & (rng.random(len(cohort)) < 0.7)
    cohort["dose_z_NSAID"] = np.where(has, rng.normal(size=len(cohort)), np.nan)
    cohort["hasdose_NSAID"] = has.astype(int)
    cohort.to_parquet(w / "cohort_dose.parquet", index=False)

    tables = w / "tables"
    common = ["--cohort", w / "cohort_dose.parquet", "--seq_dir", w / "tx" / "sequences",
              "--groups", HERE.parents[1] / "aki_ddi_ingredient_groups.json", "--tables", tables,
              "--outcome_groups", "kidney_failure", "--workers", "0", "--min_freq", "1", "--epochs", "2"]
    targets = ("NSAID@dose", "NSAID@fills", "NSAID@dose:RAAS")
    for t in targets:
        for seed in (42, 43):
            out = [] if seed == 42 else ["--out_dir", tables / f"by_target_seed{seed}"]
            run([PY, HERE / "run_transformer_causal.py", "--target", t, "--seed", seed, "--save_heads",
                 "--heads_dir", w / f"heads_{seed}", *out, *common])
        run([PY, HERE / "ensemble_seeds.py", "--target", t, "--cohort", w / "cohort_dose.parquet",
             "--heads_dirs", w / "heads_42", w / "heads_43", "--ens_dir", w / "heads_ens", "--tables", tables])
    run([PY, HERE / "run_transformer_causal.py", "--collect", "--tables", tables])
    shown = run([PY, HERE / "ensemble_seeds.py", "--collect", "--tables", tables])
    print(shown)

    failures: list[str] = []
    names = sorted(p.name for p in (tables / "by_target").glob("tx_*.csv"))
    check(names == ["tx_dose__NSAID@dose.csv", "tx_dose__NSAID@fills.csv", "tx_pair_dose__NSAID@dose_x_RAAS.csv"],
          f"dose results get their own files, never tx_single__ or tx_pairs__ ({names})", failures)
    check(not (tables / "by_outcome" / "aki_single_ate_tx__all.csv").exists()
          and not (tables / "by_outcome" / "aki_ddi_ate_tx__all.csv").exists(),
          "collect builds no single-drug or pair table from dose runs", failures)

    ens = pd.read_csv(tables / "by_outcome" / "aki_dose_ate_txens__all.csv")
    kf = ens[ens["outcome"] == "kidney_failure"].set_index("group")
    at_risk = cohort["atrisk_kidney_failure"].astype(bool).to_numpy()
    d, f = kf.loc["NSAID@dose"], kf.loc["NSAID@fills"]
    check(d["n_total"] == int((has & at_risk).sum()),
          f"dose: only users with a dose are analysed ({d['n_total']} of {int((users & at_risk).sum())} at-risk users)",
          failures)
    check(d["n_users_without_value"] == int((users & ~has).sum()) and f["n_users_without_value"] == 0,
          "users without a dose are counted as left out; every user has a fills count", failures)
    check(abs(d["dose_split"] - float(np.median(cohort.loc[has, "dose_z_NSAID"]))) < 1e-9
          and d["n_treated"] + d["n_control"] == d["n_total"],
          "the dose split is the users' median and the two arms partition them", failures)
    check(f["n_total"] == int((users & at_risk).sum()), "fills: every at-risk user is analysed", failures)
    check(set(ens["n_seeds"]) == {2}, "the ensemble combines both seeds", failures)
    for name, r in (("dose", d), ("fills", f)):
        check(bool(r["ate_lo"] <= 0 <= r["ate_hi"]),
              f"{name}: high vs low {100 * r['ate']:+.2f} pp [{100 * r['ate_lo']:+.2f}, {100 * r['ate_hi']:+.2f}] "
              "covers the true zero", failures)

    # Dose x drug: NSAID users with a dose, NSAID's bit = above their median, RAAS's bit = RAAS.
    pens = pd.read_csv(tables / "by_outcome" / "aki_ddi_dose_ate_txens__all.csv")
    pr = pens[(pens["outcome"] == "kidney_failure") & (pens["pair"] == "NSAID@dose + RAAS")].iloc[0]
    rows = has & at_risk
    high = cohort["dose_z_NSAID"].to_numpy() > float(np.median(cohort.loc[has, "dose_z_NSAID"]))
    raas = cohort["exp_RAAS"].to_numpy() == 1
    cells = [int((rows & (high == hb) & (raas == rb)).sum()) for hb, rb in ((0, 0), (1, 0), (0, 1), (1, 1))]
    check(pr["n_total"] == int(rows.sum()) and pr["dose_group"] == "NSAID"
          and abs(pr["dose_split"] - d["dose_split"]) < 1e-12,
          f"dose x drug: NSAID users with a dose only ({pr['n_total']}), split as NSAID@dose splits them", failures)
    check([int(pr[c]) for c in ("n_00", "n_10", "n_01", "n_11")] == cells,
          f"dose x drug arms are NSAID dose (low/high) by RAAS (no/yes): {cells}", failures)
    check(int(pr["n_seeds"]) == 2 and bool(pr["ddi_ate_lo"] <= 0 <= pr["ddi_ate_hi"]),
          f"dose x drug: RAAS effect high minus low NSAID dose {100 * pr['ddi_ate']:+.2f} pp "
          f"[{100 * pr['ddi_ate_lo']:+.2f}, {100 * pr['ddi_ate_hi']:+.2f}] covers the true zero", failures)

    # AIPW on the same targets, from the ensemble's heads, and the two methods side by side.
    for t in targets:
        run([PY, HERE / "compare_same_population.py", "--target", t, "--cohort", w / "cohort_dose.parquet",
             "--groups", HERE.parents[1] / "aki_ddi_ingredient_groups.json", "--heads_dir", w / "heads_ens",
             "--tables", tables, "--tag", "ens"])
    run([PY, HERE / "compare_same_population.py", "--collect", "--tables", tables, "--tag", "ens"])
    run([PY, HERE / "merge_results.py", "--tables", tables])
    shown = run([PY, HERE / "compare_methods.py", "--kind", "dose", "--tx", "txens", "--tables", tables])
    print(shown)
    shown_pd = run([PY, HERE / "compare_methods.py", "--kind", "pair_dose", "--tx", "txens", "--tables", tables])
    print(shown_pd)
    perf = run([PY, HERE / "te_performance.py", "--tables", tables, "--tx", "txens", "--synthetic", w / "none.csv"])
    print(perf)

    both = pd.read_csv(tables / "method_comparison_dose_ens.csv")
    check(not (tables / "method_comparison_common_ens.csv").exists()
          and set(both["target"]) == {"NSAID@dose", "NSAID@fills"},
          "dose rows go to method_comparison_dose_ens.csv, never the drug and pair file", failures)
    ens_both = ens.set_index(["group", "outcome"]).loc[list(zip(both["target"], both["outcome"])), "ate"]
    check(bool(np.allclose(both["tx_own_est"], ens_both, rtol=0, atol=1e-9)),
          "the ensemble's heads reproduce its dose and fills estimates (tx_own == aki_dose_ate_txens)", failures)
    common = both[both["target"] == "NSAID@dose"].set_index("outcome")
    aipw = pd.read_csv(tables / "aki_dose_ate.csv")
    aipw = aipw[aipw["group"] == "NSAID@dose"].set_index("outcome")
    c, a = common.loc["kidney_failure"], aipw.loc["kidney_failure"]
    check(int(c["n_total"]) == int(d["n_total"]) and int(a["n_analyzed"]) <= int(c["n_total"]),
          f"AIPW is fitted on the transformer's arms ({int(c['n_total'])} users with a dose; "
          f"{int(a['n_analyzed'])} in AIPW's overlap population)", failures)
    check(bool(a["ate_lo"] <= 0 <= a["ate_hi"]) and np.isfinite(a["ate_q"]),
          f"AIPW: high vs low {100 * a['ate']:+.2f} pp [{100 * a['ate_lo']:+.2f}, {100 * a['ate_hi']:+.2f}] "
          "covers the true zero, with a q-value", failures)
    check(bool(c["frac_kept_both"] <= min(c["frac_kept_tx"], c["frac_kept_aipw"]) + 1e-12
               and c["tx_common_n"] == c["aipw_common_n"]),
          "the common population is no larger than either method's, and both are evaluated on it", failures)
    scored = all(0 <= c[f"{m}_{k}"] <= 1 for m in ("tx", "aipw") for k in ("outcome_auroc", "propensity_auroc"))
    check(scored, "both methods' outcome and propensity models are scored on the common patients", failures)
    comp = pd.read_csv(tables / "method_comparison.csv")
    check(set(comp["kind"]) == {"dose", "pair_dose"} and bool(comp["heads_match"].all())
          and comp["aipw_est"].notna().all() and "DOSE-RESPONSE" in shown and "DOSE x DRUG" in shown_pd,
          "compare_methods.py --kind dose and --kind pair_dose put AIPW beside the transformer, heads matching",
          failures)
    nuisance = perf.split("2. NEGATIVE CONTROLS")[0]
    check("dose" in nuisance and "pair_dose" in nuisance,
          "te_performance.py reports the dose and dose x drug targets' models as their own kinds", failures)

    pboth = pd.read_csv(tables / "method_comparison_pair_dose_ens.csv").set_index("outcome")
    paipw = pd.read_csv(tables / "aki_ddi_dose_ate.csv").set_index("outcome")
    pc, pa = pboth.loc["kidney_failure"], paipw.loc["kidney_failure"]
    check(set(pboth["target"]) == {"NSAID@dose + RAAS"} and np.isclose(pc["tx_own_est"], pr["ddi_ate"], rtol=0, atol=1e-9),
          "dose x drug rows go to method_comparison_pair_dose_ens.csv, and the heads reproduce the ensemble", failures)
    check(int(pc["n_total"]) == int(pr["n_total"]) and bool(pa["ddi_ate_lo"] <= 0 <= pa["ddi_ate_hi"])
          and np.isfinite(pa["ddi_ate_q"]),
          f"AIPW on the dose x drug arms: {100 * pa['ddi_ate']:+.2f} pp [{100 * pa['ddi_ate_lo']:+.2f}, "
          f"{100 * pa['ddi_ate_hi']:+.2f}] covers the true zero, with a q-value", failures)
    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
