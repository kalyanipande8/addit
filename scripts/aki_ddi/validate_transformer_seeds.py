"""Repeat the transformer validation over many synthetic cohorts: bias and interval coverage.

    python scripts/aki_ddi/validate_transformer_seeds.py --seed 3 --scenario observed --work /tmp/txval
    python scripts/aki_ddi/validate_transformer_seeds.py --summarize /tmp/txval

test_transformer_causal.py checks one synthetic cohort, which shows the estimator can work but
not how reliably: a correct 95% interval still misses one time in twenty, and a single run
cannot separate that from bias. Here every seed generates a fresh cohort (make_synthetic_cache
writes each one's exact true effects to truth.json) and runs every method on it, in one of
two scenarios:

    observed   severity, the confounder, is also recorded exactly (make_synthetic_cache.py
               --severity_observed), so the confounding is fully adjustable: bias near zero
               and ~95% coverage test that the estimator is CORRECT
    proxy      severity is visible only through noisy labs and diagnosis codes, so some
               confounding is unmeasured: this tests ROBUSTNESS, and every method is expected
               to carry some bias

Methods:

    transformer_dr        the main estimator (run_transformer_causal.py)
    transformer_plugin    its heads without the doubly-robust correction
    aipw_engineered       the classical baseline (run_ddi_analysis.py / run_single_drug.py)
    token_edit            the AMIA/BIBM estimator on a Part 1 model (skip with --no_token_edit)

--summarize then reports, per method and effect, mean bias, empirical SD, RMSE, mean interval
width and coverage (the share of intervals containing the truth; ~95% is the target).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
GROUPS = ROOT / "aki_ddi_ingredient_groups.json"
TARGETS = ["NSAID", "NSAID:RAAS", "NSAID:DIURETIC"]


def run(cmd: list) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {' '.join(str(c) for c in cmd[1:3])}")


def one_seed(seed: int, work: Path, epochs: int, token_edit: bool, scenario: str) -> pd.DataFrame:
    sys.path.insert(0, str(HERE))
    from test_transformer_pipeline import make_seq_cache

    work.mkdir(parents=True, exist_ok=True)
    cache, cohort_path, tables = work / "cache", work / "cohort.parquet", work / "tables"
    run([PY, HERE / "make_synthetic_cache.py", "--cache", cache, "--seed", seed, "--groups", GROUPS,
         *(["--severity_observed"] if scenario == "observed" else [])])
    run([PY, HERE / "build_aki_cohort.py", "--cache", cache, "--out", cohort_path, "--groups", GROUPS])
    make_seq_cache(pd.read_parquet(cohort_path), src_dir=cache, work=work)
    run([PY, HERE / "build_sequences.py", "--cache", work / "cache", "--cohort", cohort_path,
         "--out_dir", work / "sequences"])
    truth = json.loads((cache / "truth.json").read_text())["kidney_failure"]

    common = ["--cohort", cohort_path, "--seq_dir", work / "sequences", "--groups", GROUPS,
              "--tables", tables, "--workers", "0", "--min_freq", "1", "--epochs", epochs,
              "--seed", seed]
    for t in TARGETS:
        run([PY, HERE / "run_transformer_causal.py", "--target", t, "--outcome_groups", "kidney_failure", *common])
    run([PY, HERE / "run_transformer_causal.py", "--collect", "--tables", tables])
    run([PY, HERE / "run_ddi_analysis.py", "--cohort", cohort_path, "--groups", GROUPS,
         "--pairs", *[t for t in TARGETS if ":" in t], "--outcomes", "kidney_failure",
         "--out", work / "aipw_pairs.csv"])
    run([PY, HERE / "run_single_drug.py", "--cohort", cohort_path, "--groups", GROUPS,
         "--drugs", *[t for t in TARGETS if ":" not in t], "--outcomes", "kidney_failure",
         "--out", work / "aipw_single.csv"])

    kf = lambda d: d[d["outcome"] == "kidney_failure"]
    tx_p = kf(pd.read_csv(tables / "by_outcome/aki_ddi_ate_tx__all.csv")).set_index("pair")
    tx_s = kf(pd.read_csv(tables / "by_outcome/aki_single_ate_tx__all.csv")).set_index("group")
    aw_p = kf(pd.read_csv(work / "aipw_pairs.csv")).set_index("pair")
    aw_s = kf(pd.read_csv(work / "aipw_single.csv")).set_index("group")

    edit = None
    if token_edit:
        run([PY, HERE / "train_transformer.py", "--cohort", cohort_path, "--seq_dir", work / "sequences",
             "--out", work / "transformer", "--epochs", 3, "--workers", 0, "--min_freq", 1, "--seed", seed])
        for t in TARGETS:
            run([PY, HERE / "run_transformer_causal.py", "--target", t, "--token_edit",
                 work / "transformer/kidney_failure/model.pt", *common])
        run([PY, HERE / "run_transformer_causal.py", "--collect", "--tables", tables])
        edit = pd.read_csv(tables / "transformer_token_edit.csv").set_index("target")

    rows = []
    for t in TARGETS:
        name = t.replace(":", " + ")
        pair = ":" in t
        est, lo, hi = ("ddi_ate", "ddi_ate_lo", "ddi_ate_hi") if pair else ("ate", "ate_lo", "ate_hi")
        tx, aw = (tx_p, aw_p) if pair else (tx_s, aw_s)
        base = {"scenario": scenario, "seed": seed, "effect": name, "truth": truth[name]}
        rows.append({**base, "method": "transformer_dr", "estimate": tx.loc[name, est],
                     "lo": tx.loc[name, lo], "hi": tx.loc[name, hi]})
        rows.append({**base, "method": "transformer_plugin",
                     "estimate": tx.loc[name, "gcomp_ddi_ate" if pair else "gcomp_ate"]})
        rows.append({**base, "method": "aipw_engineered", "estimate": aw.loc[name, est],
                     "lo": aw.loc[name, lo], "hi": aw.loc[name, hi]})
        if edit is not None:
            rows.append({**base, "method": "token_edit", "estimate": edit.loc[name, "ddi_ate" if pair else "ate"]})
    return pd.DataFrame(rows)


def summarize(results: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(results.glob("*seed_*.csv"))], ignore_index=True)
    df["err"] = df["estimate"] - df["truth"]
    df["covered"] = np.where(df["lo"].notna(), (df["lo"] <= df["truth"]) & (df["truth"] <= df["hi"]), np.nan)
    df["width"] = df["hi"] - df["lo"]
    out = (df.groupby(["scenario", "effect", "method"], sort=False)
             .agg(seeds=("seed", "nunique"), truth=("truth", "mean"), mean_estimate=("estimate", "mean"),
                  bias=("err", "mean"), sd=("estimate", "std"),
                  rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                  coverage=("covered", "mean"), mean_width=("width", "mean"))
             .reset_index())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--work", type=Path, default=Path("/tmp/txval"),
                    help="Scratch root; seed N works in <work>/seed_N and writes <work>/seed_N.csv")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--scenario", choices=["observed", "proxy"], default="observed")
    ap.add_argument("--no_token_edit", action="store_true")
    ap.add_argument("--summarize", type=Path, default=None, help="Directory of <scenario>_seed_*.csv files")
    args = ap.parse_args()

    if args.summarize:
        out = summarize(args.summarize)
        out.to_csv(args.summarize / "summary.csv", index=False)
        with pd.option_context("display.width", 160, "display.float_format", "{:+.4f}".format):
            print(out.to_string(index=False))
        print("\ncoverage: share of 95% intervals containing the truth (target ~0.95); "
              "bias and RMSE in risk-difference units")
        return
    if args.seed is None:
        raise SystemExit("--seed is required (or use --summarize)")
    tag = f"{args.scenario}_seed_{args.seed}"
    df = one_seed(args.seed, args.work / tag, args.epochs, not args.no_token_edit, args.scenario)
    path = args.work / f"{tag}.csv"
    df.to_csv(path, index=False)
    print(df.to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
