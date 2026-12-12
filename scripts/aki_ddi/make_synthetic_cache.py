"""Generate a synthetic parquet cache with the same schema as the real extraction.

Lets the cohort builder and the DDI analysis be exercised end-to-end without waiting hours
for the Drive scan, and — because the generator plants a known NSAID x RAAS interaction on
kidney failure — checks that a real signal survives the whole pipeline, not just the
estimator in isolation.

    python scripts/aki_ddi/make_synthetic_cache.py --cache /tmp/aki_synth
    python scripts/aki_ddi/build_aki_cohort.py --cache /tmp/aki_synth --out /tmp/aki_synth/cohort.parquet
    python scripts/aki_ddi/run_ddi_analysis.py --cohort /tmp/aki_synth/cohort.parquet --out /tmp/aki_synth/ate.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codes as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EPOCH = pd.Timestamp("1970-01-01")

PLANTED_INTERACTION = 0.05   # NSAID x RAAS on kidney failure, additive scale


def _write(cache: Path, name: str, df: pd.DataFrame) -> None:
    d = cache / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part_00000.parquet", index=False)
    (d / "_DONE").write_text(f"{len(df)}\n")
    print(f"  {name}: {len(df):,} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/aki_synth"))
    ap.add_argument("--groups", type=Path, default=ROOT / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--severity_observed", action="store_true",
                    help="Also record severity exactly, as a baseline albumin value, so the "
                         "confounding is fully adjustable (validation of estimator correctness)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    groups = json.loads(args.groups.read_text())
    n = args.n
    pids = np.array([f"S{i:06d}" for i in range(n)])

    index_day = rng.integers((pd.Timestamp("2015-01-01") - EPOCH).days,
                             (pd.Timestamp("2021-01-01") - EPOCH).days, size=n)
    severity = rng.normal(size=n)

    print("building synthetic cache ...")

    # --- patients -----------------------------------------------------------------
    yob = (EPOCH + pd.to_timedelta(index_day, unit="D")).year - rng.integers(30, 85, size=n)
    died = rng.random(n) < 0.06
    death_day = np.where(died, index_day + rng.integers(100, 800, size=n), np.nan)
    _write(args.cache, "patients", pd.DataFrame({
        "patient_id": pids,
        "sex": rng.choice(["M", "F"], size=n),
        "race": rng.choice(["White", "Black", "Asian", "Unknown"], size=n),
        "ethnicity": rng.choice(["Hispanic", "Not Hispanic"], size=n),
        "year_of_birth": yob.astype(float),
        "death_day": pd.array(death_day, dtype="Int32"),
    }))

    # --- exposures: NSAID and RAAS, both driven by severity (confounded) ------------
    p_nsaid = 1 / (1 + np.exp(-(-0.8 + 0.9 * severity)))
    p_raas = 1 / (1 + np.exp(-(-0.6 + 0.9 * severity)))
    nsaid = rng.binomial(1, p_nsaid).astype(bool)
    raas = rng.binomial(1, p_raas).astype(bool)
    other = {g: rng.binomial(1, 0.12, size=n).astype(bool)
             for g in ("DIURETIC", "PPI", "STATIN", "SGLT2", "GLYCOPEPTIDE")}

    med_rows = []

    def add_med(group: str, mask: np.ndarray) -> None:
        """Emit starts both before the index (chronic use) and in the blanking window, so
        every exposure_mode — pre_index, blanking, continued — sees the same exposed set."""
        code = groups[group]["codes"][0]
        idx = np.flatnonzero(mask)
        for lo, hi in [(-365, 0), (0, 90)]:
            reps = rng.integers(1, 4, size=idx.size)
            pid_rep = np.repeat(pids[idx], reps)
            day_rep = np.repeat(index_day[idx], reps) + rng.integers(lo, hi, size=reps.sum())
            med_rows.append(pd.DataFrame({"patient_id": pid_rep, "code": code,
                                          "day": pd.array(day_rep, dtype="Int32")}))

    add_med("NSAID", nsaid)
    add_med("RAAS", raas)
    for g, mask in other.items():
        add_med(g, mask)
    _write(args.cache, "medications", pd.concat(med_rows, ignore_index=True))

    # --- outcomes with a planted interaction ---------------------------------------
    sev_n = (severity - severity.mean()) / severity.std()

    def kf_risk(n_on, r_on):
        """Kidney-failure risk under given NSAID / RAAS exposure (0/1 arrays or scalars)."""
        return np.clip(
            0.06 + 0.03 * sev_n
            + (0.02 + 0.02 * sev_n) * n_on
            + (0.01 + 0.02 * sev_n) * r_on
            + PLANTED_INTERACTION * (n_on * r_on),
            1e-4, 0.95)

    risk_kf = kf_risk(nsaid.astype(int), raas.astype(int))
    risk_cvd = np.clip(0.10 + 0.04 * sev_n + 0.01 * nsaid + 0.005 * raas, 1e-4, 0.95)
    y_kf = rng.binomial(1, risk_kf).astype(bool)
    y_cvd = rng.binomial(1, risk_cvd).astype(bool)

    ev = []
    # cohort-entry AKI diagnosis on the index day
    ev.append(pd.DataFrame({"patient_id": pids, "code": "N170",
                            "day": pd.array(index_day, dtype="Int32"), "source": "dx"}))
    # outcome events land inside the (90, 820] window
    for mask, code in [(y_kf, "N186"), (y_cvd, "I219")]:
        idx = np.flatnonzero(mask)
        ev.append(pd.DataFrame({
            "patient_id": pids[idx], "code": code,
            "day": pd.array(index_day[idx] + rng.integers(91, 820, size=idx.size), dtype="Int32"),
            "source": "dx"}))
    # baseline comorbidities, correlated with severity so the covariates carry signal
    for code, base in [("N183", 0.25), ("E119", 0.30), ("I10", 0.45), ("I509", 0.15)]:
        mask = rng.random(n) < np.clip(base + 0.1 * sev_n, 0.01, 0.95)
        idx = np.flatnonzero(mask)
        ev.append(pd.DataFrame({
            "patient_id": pids[idx], "code": code,
            "day": pd.array(index_day[idx] - rng.integers(1, 400, size=idx.size), dtype="Int32"),
            "source": "dx"}))
    _write(args.cache, "events_dx", pd.concat(ev, ignore_index=True))
    _write(args.cache, "events_px", pd.DataFrame(
        {"patient_id": pd.Series(dtype=str), "code": pd.Series(dtype=str),
         "day": pd.Series(dtype="Int32"), "source": pd.Series(dtype=str)}))

    # --- baseline labs, also severity-linked ---------------------------------------
    lab_rows = []
    for analyte, mean, sd in [("Creatinine", 1.4, 0.6), ("eGFR", 65, 22), ("BUN", 24, 10),
                              ("Potassium", 4.2, 0.6)]:
        reps = rng.integers(1, 4, size=n)
        pid_rep = np.repeat(pids, reps)
        sev_rep = np.repeat(sev_n, reps)
        sign = -1 if analyte == "eGFR" else 1
        lab_rows.append(pd.DataFrame({
            "patient_id": pid_rep,
            "analyte": analyte,
            "value": mean + sign * sd * 0.5 * sev_rep + rng.normal(0, sd * 0.5, size=reps.sum()),
            "day": pd.array(np.repeat(index_day, reps) - rng.integers(0, 200, size=reps.sum()),
                            dtype="Int32"),
        }))
    # Severity confounds every drug effect but by default is visible only through the noisy
    # labs above and a few diagnosis codes, so some confounding is unmeasured and no estimator
    # can remove all of it. --severity_observed adds one exact reading, drawing no random
    # numbers, so the rest of the data is identical to the default run.
    if args.severity_observed:
        lab_rows.append(pd.DataFrame({
            "patient_id": pids, "analyte": "Albumin", "value": 4.0 - 0.5 * sev_n,
            "day": pd.array(index_day - 30, dtype="Int32")}))
    _write(args.cache, "labs", pd.concat(lab_rows, ignore_index=True))

    obs = (y_kf[nsaid & raas].mean() - y_kf[nsaid & ~raas].mean()
           - y_kf[~nsaid & raas].mean() + y_kf[~nsaid & ~raas].mean())
    # Exact effects in this population, from the generating risk (clipping included), so a
    # validation can score each estimate against its own dataset's truth. Classes other than
    # NSAID and RAAS do not enter the risk, so any pair containing one has no interaction.
    n_i, r_i = nsaid.astype(int), raas.astype(int)
    truth = {"kidney_failure": {
        "NSAID": float((kf_risk(1, r_i) - kf_risk(0, r_i)).mean()),
        "RAAS": float((kf_risk(n_i, 1) - kf_risk(n_i, 0)).mean()),
        "NSAID + RAAS": float((kf_risk(1, 1) - kf_risk(1, 0) - kf_risk(0, 1) + kf_risk(0, 0)).mean()),
        "NSAID + DIURETIC": 0.0, "NSAID + PPI": 0.0, "RAAS + STATIN": 0.0}}
    (args.cache / "truth.json").write_text(json.dumps(truth, indent=2))

    print(f"\nplanted NSAID x RAAS interaction on kidney failure: {PLANTED_INTERACTION:+.4f}")
    print(f"unadjusted four-cell contrast in the generated data:  {obs:+.4f}")
    print(f"\ncache written to {args.cache}")


if __name__ == "__main__":
    main()
