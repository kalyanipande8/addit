"""Aggregate tables for the paper: Table 1, and whom each drug-pair estimate applies to.

    python scripts/aki_ddi/paper_tables.py              # primary analysis (pretrained, 5-seed ensemble)
    python scripts/aki_ddi/paper_tables.py --heads_dir $AKI_DDI_CACHE/tx_heads_hf_pre_ensemble --tag hf

table1.csv: the cohort at baseline, overall. Covers demographics, index year, KDIGO stage of the
index AKI, comorbidities, baseline labs (the last value at or before the index day), prior
healthcare use (days with a diagnosis), drug-class exposure, and the outcomes (at risk, measured,
events), the negative-control outcomes included.

pair_overlap[_<tag>].csv: one row per drug pair and outcome group whose seed-ensemble heads are in
--heads_dir. The default is the primary analysis's tx_heads_pre_ensemble. Each row holds:
- the four arms (neither, A only, B only, both) before and after trimming; a patient is trimmed
  when the transformer's probability of some arm is below --trim, exactly as in the estimate;
- the share trimmed;
- the kept and the trimmed patients' characteristics side by side.

pair_balance[_<tag>].csv: covariate balance in the kept population. For each characteristic it
gives the largest absolute standardized difference between an arm and the kept population as a
whole, before and after inverse-propensity weighting (weights 1 / P(own arm), propensities
clipped at --clip as in the estimate). The usual threshold for good balance is 0.1.

Only aggregates leave the cluster. A count below --min_cell (default 11) is suppressed, and so is
any statistic computed on fewer patients.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ddi_analysis import _log, attach_outcomes, outcome_arrays, outcome_mask  # noqa: E402
from run_transformer_causal import cohort_fingerprint  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
CACHE = Path(os.environ.get("AKI_DDI_CACHE", OUT_DIR))

COMORBIDITIES = {
    "ckd": "Chronic kidney disease", "diabetes": "Diabetes", "hypertension": "Hypertension",
    "heart_failure": "Heart failure", "ihd": "Ischaemic heart disease", "afib": "Atrial fibrillation",
    "cirrhosis": "Cirrhosis", "sepsis": "Sepsis", "cancer": "Cancer", "copd": "COPD",
    "obesity": "Obesity", "shock": "Shock", "anemia": "Anaemia",
}
LABS = {"Creatinine": "Creatinine (mg/dL)", "eGFR": "eGFR (mL/min/1.73 m²)", "BUN": "BUN (mg/dL)",
        "Potassium": "Potassium (mmol/L)", "Sodium": "Sodium (mmol/L)", "Albumin": "Albumin (g/dL)",
        "Hemoglobin": "Haemoglobin (g/dL)"}
OUTCOMES = {"kidney_failure": "Kidney failure, days 90-820",
            "kidney_failure_or_death": "Kidney failure or death, days 90-820",
            "nonrecovery_routine": "Renal non-recovery, days 90-365 (routinely tested)",
            "hf": "New heart failure, days 90-820",
            "death": "Death, days 90-820",
            # negative-control outcomes: their base rates scale the negative-control bias analysis
            "nc_seborrheic_keratosis": "NC: seborrheic keratosis, days 90-820",
            "nc_ingrown_nail": "NC: ingrown nail, days 90-820",
            "nc_lipoma": "NC: lipoma, days 90-820",
            "nc_cataract": "NC: cataract, days 90-820",
            "nc_cerumen": "NC: impacted cerumen, days 90-820",
            "nc_refraction": "NC: refraction and accommodation disorders, days 90-820",
            "nc_foot_tinea": "NC: tinea of the foot or nail, days 90-820",
            "nc_corns_callus": "NC: corns and callosities, days 90-820",
            "nc_any": "NC: any of the eight, days 90-820"}
YEAR_BANDS = [(2014, 2016), (2017, 2019), (2020, 2022)]

# Characteristics compared between kept and trimmed patients and balanced across arms:
# (column, label, kind), kind "bin" (share), "mean" or "median" (observed values only).
PAIR_CHARS = [
    ("age", "Age, years", "mean"),
    ("is_male", "Male", "bin"),
    ("cm_ckd", "Chronic kidney disease", "bin"),
    ("cm_diabetes", "Diabetes", "bin"),
    ("cm_hypertension", "Hypertension", "bin"),
    ("cm_heart_failure", "Heart failure", "bin"),
    ("cm_ihd", "Ischaemic heart disease", "bin"),
    ("cm_sepsis", "Sepsis", "bin"),
    ("cm_cancer", "Cancer", "bin"),
    ("lab_Creatinine_last", "Baseline creatinine, mg/dL", "median"),
    ("lab_eGFR_last", "Baseline eGFR", "median"),
    ("n_baseline_dx_days", "Days with a diagnosis before index", "median"),
]
ARMS = ["neither", "A_only", "B_only", "both"]


def _row(section, characteristic, **kw) -> dict:
    return {"section": section, "characteristic": characteristic, **kw}


def count_row(section, label, n: int, denom: int, min_cell: int) -> dict:
    if 0 < n < min_cell:
        return _row(section, label, n=np.nan, pct=np.nan, note=f"<{min_cell}")
    return _row(section, label, n=int(n), pct=100 * n / denom if denom else np.nan)


def cont_row(section, label, x: pd.Series, min_cell: int) -> dict:
    x = pd.to_numeric(x, errors="coerce")
    obs = x.dropna()
    if len(obs) < min_cell:
        return _row(section, label, n_observed=len(obs), note=f"<{min_cell} observed")
    q1, med, q3 = obs.quantile([0.25, 0.5, 0.75])
    return _row(section, label, n_observed=int(len(obs)), mean=float(obs.mean()), sd=float(obs.std()),
                median=float(med), q1=float(q1), q3=float(q3),
                n_missing=int(x.isna().sum()), pct_missing=100 * float(x.isna().mean()))


def table1(cohort: pd.DataFrame, groups: list[str], min_cell: int) -> pd.DataFrame:
    n = len(cohort)
    rows = [_row("Cohort", "Patients", n=n, pct=100.0)]
    rows.append(cont_row("Demographics", "Age, years", cohort["age"], min_cell))
    rows.append(count_row("Demographics", "Male", int(cohort["is_male"].sum()), n, min_cell))
    yr = cohort["index_year"]
    for lo, hi in YEAR_BANDS:
        rows.append(count_row("Index year", f"{lo}-{hi}", int(yr.between(lo, hi).sum()), n, min_cell))
    other = int((~yr.between(YEAR_BANDS[0][0], YEAR_BANDS[-1][1])).sum())
    if other:
        rows.append(count_row("Index year", "other", other, n, min_cell))
    st = cohort["kdigo_stage"]
    for k, label in ((0, "AKI code, no creatinine rise"), (1, "Stage 1"), (2, "Stage 2"), (3, "Stage 3")):
        rows.append(count_row("KDIGO stage of the index AKI", label, int((st == k).sum()), n, min_cell))
    rows.append(count_row("KDIGO stage of the index AKI", "Not staged (no creatinine)", int(st.isna().sum()), n, min_cell))
    for key, label in COMORBIDITIES.items():
        if f"cm_{key}" in cohort.columns:
            rows.append(count_row("Comorbidities", label, int(cohort[f"cm_{key}"].sum()), n, min_cell))
    for key, label in LABS.items():
        if f"lab_{key}_last" in cohort.columns:
            rows.append(cont_row("Baseline labs (last value at or before index)", label,
                                 cohort[f"lab_{key}_last"], min_cell))
    rows.append(cont_row("Healthcare use", "Days with a diagnosis before index",
                         cohort["n_baseline_dx_days"], min_cell))
    for g in groups:
        rows.append(count_row("Drug classes (chronic use in the year before)", g,
                              int(cohort[f"exp_{g}"].sum()), n, min_cell))
    for o, label in OUTCOMES.items():
        m = outcome_mask(cohort, o)
        if m is None:
            continue
        y, r = outcome_arrays(cohort[m], o)
        at = int(m.sum())
        if r is None:
            rows.append(_row("Outcomes", label, at_risk=at, **_events(int(y.sum()), at, min_cell)))
        else:
            meas = int(r.sum())
            rows.append(_row("Outcomes", label, at_risk=at, measured=meas, pct_measured=100 * meas / at if at else np.nan,
                             **_events(int(y[r].sum()), meas, min_cell)))
    return pd.DataFrame(rows)


def _events(ev: int, denom: int, min_cell: int) -> dict:
    if 0 < ev < min_cell or 0 < denom - ev < min_cell:
        return {"events": np.nan, "pct": np.nan, "note": f"<{min_cell}"}
    return {"events": ev, "pct": 100 * ev / denom if denom else np.nan}


def char_matrix(sub: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=sub.index)
    for col, _, _ in PAIR_CHARS:
        if col == "kdigo3":
            out[col] = (sub["kdigo_stage"] == 3).astype(float)
        elif col in sub.columns:
            out[col] = pd.to_numeric(sub[col], errors="coerce").astype(float)
    return out


def describe(x: pd.DataFrame, min_cell: int) -> dict:
    """One value per characteristic: a share (%), a mean or a median of the observed values."""
    out = {}
    for col, _, kind in PAIR_CHARS:
        if col not in x.columns:
            continue
        v = x[col].dropna()
        if len(v) < min_cell or (kind == "bin" and 0 < min(v.sum(), len(v) - v.sum()) < min_cell):
            out[col] = np.nan
        elif kind == "bin":
            out[col] = 100 * float(v.mean())
        elif kind == "mean":
            out[col] = float(v.mean())
        else:
            out[col] = float(v.median())
    return out


def smd(x: pd.DataFrame, arm: np.ndarray, w: np.ndarray | None, k: int) -> dict:
    """Largest |standardized difference| between an arm's (weighted) mean and the whole
    population's mean, per characteristic; observed values only."""
    out = {}
    for col in x.columns:
        v = x[col].to_numpy(float)
        ok = np.isfinite(v)
        sd = float(np.std(v[ok])) if ok.sum() > 1 else 0.0
        if sd == 0:
            out[col] = np.nan
            continue
        mu = float(v[ok].mean())
        worst = 0.0
        for a in range(k):
            m = ok & (arm == a)
            if not m.any():
                continue
            ma = np.average(v[m], weights=None if w is None else w[m])
            worst = max(worst, abs(ma - mu) / sd)
        out[col] = worst
    return out


def pair_tables(cohort: pd.DataFrame, heads_dir: Path, trim: float, clip: float, min_cell: int,
                expect_pairs: int = 0):
    fingerprint = cohort_fingerprint(cohort)
    files = sorted(f for f in heads_dir.glob("*_x_*__*.npz") if "@" not in f.name)
    if not files:
        raise SystemExit(f"no drug-pair heads in {heads_dir}")
    n_pairs = len({f.name.split("__")[0] for f in files})
    if expect_pairs and n_pairs < expect_pairs:
        raise SystemExit(f"heads for only {n_pairs} of {expect_pairs} drug pairs in {heads_dir}: "
                         "wait for the ensemble jobs to finish")
    over, bal = [], []
    for f in files:
        h = np.load(f)
        if str(h["fingerprint"]) != fingerprint:
            raise SystemExit(f"{f} was saved against a different cohort")
        target, group = str(h["target"]).split(":"), str(h["group"])
        rows, arm = h["rows"], h["arm"].astype(int)
        e = np.asarray(h["e_cal"] if bool(h["calibrated"]) else h["e"], float)
        keep = e.min(axis=1) >= trim
        sub = cohort.iloc[rows]
        x = char_matrix(sub)
        rec = {"pair": f"{target[0]} + {target[1]}", "group": group, "n_population": len(rows),
               "n_trimmed": int((~keep).sum()), "pct_trimmed": 100 * float((~keep).mean()),
               "n_seeds": int(h["n_seeds"]) if "n_seeds" in h.files else np.nan}
        for j, name in enumerate(ARMS):
            for tag, m in (("all", np.ones(len(arm), bool)), ("kept", keep)):
                c = int(((arm == j) & m).sum())
                rec[f"n_{name}_{tag}"] = c if c == 0 or c >= min_cell else np.nan
        kept_d = describe(x[keep], min_cell)
        trim_d = describe(x[~keep], min_cell)
        for col, _, _ in PAIR_CHARS:
            if col in kept_d:
                rec[f"{col}__kept"] = kept_d[col]
                rec[f"{col}__trimmed"] = trim_d[col]
        over.append(rec)

        xk, ak = x[keep].reset_index(drop=True), arm[keep]
        w = 1 / np.clip(e[keep][np.arange(keep.sum()), ak], clip, 1)
        before, after = smd(xk, ak, None, 4), smd(xk, ak, w, 4)
        for col, label, _ in PAIR_CHARS:
            if col in before:
                bal.append({"pair": rec["pair"], "group": group, "characteristic": label,
                            "max_abs_smd_unweighted": before[col], "max_abs_smd_weighted": after[col]})
        _log(f"  {rec['pair']} [{group}]: {rec['n_population']:,} patients, {rec['pct_trimmed']:.1f}% trimmed, "
             f"largest weighted SMD {np.nanmax(list(after.values())):.3f}")
    return pd.DataFrame(over), pd.DataFrame(bal)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--extra_outcomes", type=Path, nargs="*",
                    default=[OUT_DIR / "aki_ddi_hf_outcomes.parquet", OUT_DIR / "aki_ddi_negative_controls.parquet",
                             OUT_DIR / "aki_ddi_negative_controls_common.parquet"],
                    help="Outcome files joined on patient_id when they exist (default: heart failure and all "
                         "the negative controls)")
    ap.add_argument("--expect_pairs", type=int, default=0,
                    help="Refuse unless heads exist for this many drug pairs (guards against running before "
                         "the ensembles have finished)")
    ap.add_argument("--heads_dir", type=Path, default=CACHE / "tx_heads_pre_ensemble")
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables_pretrained")
    ap.add_argument("--tag", default="", help="Suffix for the pair tables (e.g. hf)")
    ap.add_argument("--trim", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--min_cell", type=int, default=11)
    ap.add_argument("--skip", nargs="*", default=[], choices=["table1", "pairs"])
    args = ap.parse_args()

    cohort = pd.read_parquet(args.cohort)
    for extra in args.extra_outcomes or []:
        if extra.exists():
            cohort = attach_outcomes(cohort, extra)
    args.tables.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    if "table1" not in args.skip:
        groups = sorted(g for g in json.loads(args.groups.read_text()) if f"exp_{g}" in cohort.columns)
        t1 = table1(cohort, groups, args.min_cell)
        t1.to_csv(args.tables / "table1.csv", index=False)
        _log(f"wrote {args.tables / 'table1.csv'} ({len(t1)} rows)")
    if "pairs" not in args.skip:
        _log(f"drug-pair populations from {args.heads_dir}")
        over, bal = pair_tables(cohort, args.heads_dir, args.trim, args.clip, args.min_cell, args.expect_pairs)
        over.to_csv(args.tables / f"pair_overlap{suffix}.csv", index=False)
        bal.to_csv(args.tables / f"pair_balance{suffix}.csv", index=False)
        _log(f"wrote {args.tables / f'pair_overlap{suffix}.csv'} and pair_balance{suffix}.csv ({len(over)} pair x group rows)")


if __name__ == "__main__":
    main()
