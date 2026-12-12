"""Validate the transformer causal estimator against planted effects, beside every other method.

    python scripts/aki_ddi/test_pipeline_end_to_end.py      # builds the synthetic cohort
    python scripts/aki_ddi/test_transformer_pipeline.py     # builds sequences + the Part 1 model
    python scripts/aki_ddi/test_transformer_causal.py

The synthetic cohort plants, on kidney failure,

    risk = 0.06 + 0.03 s + (0.02 + 0.02 s) NSAID + (0.01 + 0.02 s) RAAS + 0.05 NSAID x RAAS

where severity s drives who gets NSAIDs and RAAS inhibitors and is visible to the models only
through diagnosis codes and labs. So the NSAID x RAAS interaction is +0.05, NSAID x DIURETIC
is 0, and the single-drug NSAID effect in the cohort is 0.02 + 0.05 * (share on RAAS), since
the severity term averages to zero.

The transformer estimator must cover each truth with its 95% interval. The other methods are
printed beside it for the thesis comparison table: AIPW with engineered covariates and with
the frozen representation Phi, the transformer heads' plug-in, and the token-editing estimator
of the AMIA/BIBM papers on the Part 1 model.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
E2E = Path("/tmp/aki_ddi_e2e")
TX = Path("/tmp/aki_tx_test")
WORK = Path("/tmp/aki_txc_test")
PY = sys.executable


def run(cmd):
    print("+", " ".join(str(c) for c in cmd[1:3]), "...", flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit(f"command failed: {cmd[1]}")
    return r.stdout


def main() -> None:
    for need in (E2E / "cohort.parquet", TX / "sequences", TX / "transformer/kidney_failure/model.pt"):
        if not need.exists():
            raise SystemExit(f"{need} missing — run test_pipeline_end_to_end.py and "
                             "test_transformer_pipeline.py first")
    cohort = pd.read_parquet(E2E / "cohort.parquet")
    risk = cohort[cohort["atrisk_kidney_failure"].astype(bool)]
    truth = {"NSAID": 0.02 + 0.05 * risk["exp_RAAS"].mean(), "NSAID + RAAS": 0.05, "NSAID + DIURETIC": 0.0}

    common = ["--cohort", E2E / "cohort.parquet", "--seq_dir", TX / "sequences",
              "--groups", HERE.parents[1] / "aki_ddi_ingredient_groups.json", "--tables", WORK,
              "--workers", "0", "--min_freq", "1", "--epochs", "4"]
    for t in ("NSAID:RAAS", "NSAID:DIURETIC", "NSAID"):
        run([PY, HERE / "run_transformer_causal.py", "--target", t,
             "--outcome_groups", "kidney_failure", *common])
        run([PY, HERE / "run_transformer_causal.py", "--target", t,
             "--token_edit", TX / "transformer/kidney_failure/model.pt", *common])
    run([PY, HERE / "run_transformer_causal.py", "--collect", "--tables", WORK])

    tx_pairs = pd.read_csv(WORK / "by_outcome/aki_ddi_ate_tx__all.csv")
    tx_single = pd.read_csv(WORK / "by_outcome/aki_single_ate_tx__all.csv")
    edit = pd.read_csv(WORK / "transformer_token_edit.csv").set_index("target")
    eng = pd.read_csv(E2E / "ate.csv")
    phi = pd.read_csv(TX / "ate_phi.csv")
    kf = lambda d: d[d["outcome"] == "kidney_failure"]

    rows, ok = [], True
    for name, t in truth.items():
        if "+" in name:
            r = kf(tx_pairs).set_index("pair").loc[name]
            est, lo, hi, plug = r["ddi_ate"], r["ddi_ate_lo"], r["ddi_ate_hi"], r["gcomp_ddi_ate"]
            e_eng = kf(eng).set_index("pair")["ddi_ate"].get(name, float("nan"))
            e_phi = kf(phi).set_index("pair")["ddi_ate"].get(name, float("nan"))
            e_edit = edit.loc[name, "ddi_ate"]
        else:
            r = kf(tx_single).set_index("group").loc[name]
            est, lo, hi, plug = r["ate"], r["ate_lo"], r["ate_hi"], r["gcomp_ate"]
            e_eng = e_phi = float("nan")       # the e2e runs estimate pairs only
            e_edit = edit.loc[name, "ate"]
        hit = lo <= t <= hi
        ok &= bool(hit)
        rows.append((name, t, est, lo, hi, hit, plug, e_edit, e_eng, e_phi))

    print(f"\n{'effect on kidney failure':24s} {'truth':>7s} | {'transformer DR':>14s} {'95% CI':>19s}   "
          f"| {'tx plug-in':>10s} {'token edit':>10s} {'AIPW eng':>9s} {'AIPW Phi':>9s}")
    print("-" * 122)
    for name, t, est, lo, hi, hit, plug, e_edit, e_eng, e_phi in rows:
        print(f"{name:24s} {t:+7.4f} | {est:+14.4f} [{lo:+.4f}, {hi:+.4f}] {'OK  ' if hit else 'MISS'}"
              f"| {plug:+10.4f} {e_edit:+10.4f} {e_eng:+9.4f} {e_phi:+9.4f}")
    print()
    print("PASS — the transformer estimator's interval covers every planted effect." if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
