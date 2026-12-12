"""Assemble the AKI drug-drug-interaction cohort from the local parquet cache.

Design (mirrors the 90-day blanking design used for the bibm_new dialysis cohort):

    index date        = first AKI diagnosis in [2014-01-01, 2023-07-01], age 18-100
    baseline window   = all history up to and including the index day (covariates)
    exposure window   = the 365 days before the index day (any recorded use of a drug class;
                        --systemic_only, used since 2026-11-26, ignores eye/ear/skin/inhaled forms)
    outcome window    = (index + 90d, index + 820d]    (2-year follow-up)

Two outcomes are labelled per patient:

    y_kidney_failure  — dialysis / ESRD (kidney replacement therapy)
    y_cvd             — MACE composite, plus one column per component

Patients whose outcome is already prevalent before the end of blanking are dropped from
that outcome's at-risk set (per-outcome ``atrisk_*`` flags), so the same file serves both
analyses without an incident/prevalent mix-up.

Output: ``aki_ddi_cohort.parquet`` — one row per patient, with covariates, per-outcome
labels and at-risk flags, and one 0/1 exposure column per drug class.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codes as C  # noqa: E402
from dose_features import build_dose_features, assign_groups  # noqa: E402
from aki_severity import stage_aki, add_renal_recovery  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = Path(os.environ.get("AKI_DDI_CACHE", Path.home() / "aki_ddi_local"))
# Outputs go beside the code by default; on the cluster AKI_DDI_OUT redirects them to
# /vast storage, since $HOME there is only 50 GB.
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

BLANKING_DAYS = 90
PRED_WINDOW_DAYS = 730
TOTAL_DAYS = BLANKING_DAYS + PRED_WINDOW_DAYS  # 820

EPOCH = pd.Timestamp("1970-01-01")
MIN_INDEX_DAY = (pd.Timestamp("2014-01-01") - EPOCH).days
# Diagnosis coverage in this extract runs to 2025-10, so an index as late as 2023-07 still
# leaves the full 820-day outcome window inside the data. The earlier 2023-01 cut-off was
# inherited from the creatinine cohort and discarded ~2,000 eligible patients for nothing.
MAX_INDEX_DAY = (pd.Timestamp("2023-07-01") - EPOCH).days
MIN_AGE = 18
# Look-back for exposure: any recorded use (one record is enough) in the year before the AKI.
PRE_INDEX_LOOKBACK_DAYS = 365
# Dose forms that act locally, not systemically: an eye drop, cream or inhaler of a class is not
# exposure to that class's kidney or haemodynamic effects. --systemic_only drops them (decided
# 2026-11-26: 28.8% of aminoglycoside "users" and 5.6% of NSAID users had only such records).
# Oral, injectable, rectal, intraperitoneal, implant and unknown routes all stay.
# Classes whose oral forms are not absorbed (oral vancomycin for C. difficile, oral neomycin for
# hepatic encephalopathy or bowel preparation): with --systemic_only their oral records are not
# exposure either (decided 2026-11-27).
NOT_ABSORBED_ORALLY = ("AMINOGLYCOSIDE", "GLYCOPEPTIDE")
NONSYSTEMIC_ROUTES = ("topical", "ophthalmic", "otic", "nasal", "vaginal", "inhal", "urethral",
                      "dental", "mucosal")

LAB_ANALYTES = ["Creatinine", "eGFR", "BUN", "Potassium", "Sodium", "Albumin", "Hemoglobin"]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read_cache(cache: Path, name: str, required: bool = True) -> pd.DataFrame:
    d = cache / name
    if not (d / "_DONE").exists():
        msg = f"cache {d} is incomplete — run extract_raw_subsets.py (--status shows progress)"
        if required:
            raise SystemExit(msg)
        _log(f"  WARNING: {msg}; continuing without it")
        return pd.DataFrame()
    parts = sorted(d.glob("part_*.parquet"))
    if not parts:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

    # Columns with few distinct values become categorical. On a cohort this size that is the
    # difference between fitting in memory and not: the AKI Research Network yields ~547M
    # diagnosis rows, ~580M medication rows and ~920M lab rows, and `code`, `source`, `route`
    # and `analyte` each take at most a few thousand distinct values across all of them.
    # Storing those as dictionary-encoded integers rather than per-row strings cuts the
    # footprint by an order of magnitude on exactly the columns that dominate it.
    #
    # patient_id is deliberately left alone: it is the merge key everywhere downstream, and
    # merging on categoricals whose categories differ between frames silently falls back to
    # object anyway, so converting it would cost time without saving memory.
    for col in ("code", "source", "analyte", "route", "strength"):
        if col in df.columns and df[col].dtype != "category":
            df[col] = df[col].astype("category")

    mb = df.memory_usage(deep=True).sum() / 1e6
    _log(f"  loaded {name}: {len(df):,} rows, {mb:,.0f} MB in memory")
    return df


def build_index(events: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    """First qualifying AKI diagnosis per patient."""
    dx = events[events["source"] == "dx"]
    aki = dx[dx["code"].str.startswith(C.AKI_NORM)]
    aki = aki[(aki["day"] >= MIN_INDEX_DAY) & (aki["day"] <= MAX_INDEX_DAY)]
    idx = aki.groupby("patient_id", sort=False)["day"].min().rename("index_day").reset_index()
    _log(f"  {len(idx):,} patients with an AKI diagnosis in the index window")

    idx = idx.merge(patients, on="patient_id", how="left")
    idx["index_year"] = EPOCH.year + (idx["index_day"] / 365.25)
    idx["index_year"] = (pd.to_datetime(idx["index_day"], unit="D", origin="unix")).dt.year
    idx["age"] = idx["index_year"] - idx["year_of_birth"]
    before = len(idx)
    idx = idx[idx["age"].between(MIN_AGE, 100)]
    _log(f"  {len(idx):,} after age >= {MIN_AGE} filter (dropped {before - len(idx):,})")

    idx["blanking_end_day"] = idx["index_day"] + BLANKING_DAYS
    idx["pred_end_day"] = idx["index_day"] + TOTAL_DAYS

    # Must survive the blanking period to be at risk for a post-blanking outcome.
    died_early = idx["death_day"].notna() & (idx["death_day"] <= idx["blanking_end_day"])
    idx = idx[~died_early]
    _log(f"  {len(idx):,} after dropping {int(died_early.sum()):,} deaths during blanking")
    return idx.reset_index(drop=True)


def icd10_lookalike(code: pd.Series) -> pd.Series:
    """True for an ICD-10 code that merely starts like an ICD-9-only prefix (C.ICD9_ONLY_NORM):
    ICD-9 V56.x (dialysis encounter) is at most 5 characters, ICD-10 V56 (transport accident) 7."""
    return code.str.startswith(C.ICD9_ONLY_NORM) & (code.str.len() > 5)


def label_outcome(events: pd.DataFrame, cohort: pd.DataFrame, dx_norm, px_norm, name: str,
                  blanking_policy: str) -> pd.DataFrame:
    """Attach ``y_<name>``, ``atrisk_<name>`` and ``day_<name>`` to the cohort."""
    dx_hit = (events["source"] == "dx") & events["code"].str.startswith(tuple(dx_norm)) if dx_norm else pd.Series(False, index=events.index)
    dx_hit &= ~icd10_lookalike(events["code"])
    px_hit = (events["source"] == "px") & events["code"].str.startswith(tuple(px_norm)) if px_norm else pd.Series(False, index=events.index)
    hits = events[dx_hit | px_hit]

    win = cohort[["patient_id", "index_day", "blanking_end_day", "pred_end_day"]]
    m = hits.merge(win, on="patient_id", how="inner")

    prevalent = m.loc[m["day"] <= m["index_day"], "patient_id"].unique()
    # Kept apart from the blanking-period exclusions: a code on or before the index day means the
    # condition was already there before the AKI (e.g. dialysis-dependent kidney failure).
    cohort[f"before_index_{name}"] = cohort["patient_id"].isin(prevalent)
    if blanking_policy == "exclude":
        prevalent = np.union1d(
            prevalent,
            m.loc[(m["day"] > m["index_day"]) & (m["day"] <= m["blanking_end_day"]), "patient_id"].unique(),
        )

    incident = m[(m["day"] > m["blanking_end_day"]) & (m["day"] <= m["pred_end_day"])]
    first_day = incident.groupby("patient_id", sort=False)["day"].min()

    cohort[f"atrisk_{name}"] = ~cohort["patient_id"].isin(prevalent)
    cohort[f"day_{name}"] = cohort["patient_id"].map(first_day).astype("Float64")
    cohort[f"y_{name}"] = (cohort[f"day_{name}"].notna() & cohort[f"atrisk_{name}"]).astype(int)

    n_at = int(cohort[f"atrisk_{name}"].sum())
    n_y = int(cohort.loc[cohort[f"atrisk_{name}"], f"y_{name}"].sum())
    _log(f"  {name}: {n_at:,} at risk, {n_y:,} events ({100 * n_y / max(n_at, 1):.2f}%), "
         f"{len(prevalent):,} excluded as prevalent")
    return cohort


def add_competing_views(cohort: pd.DataFrame, base: str) -> pd.DataFrame:
    """Attach the ``<base>_or_death`` and ``<base>_cs`` views of a labelled outcome, given
    ``y_death`` (death in the outcome window). See the competing-risk note in main()."""
    y, at = cohort[f"y_{base}"], cohort[f"atrisk_{base}"]
    cohort[f"y_{base}_or_death"] = ((y == 1) | (cohort["y_death"] == 1)).astype(int)
    cohort[f"atrisk_{base}_or_death"] = at

    # Cause-specific: drop patients who died before experiencing the event. Where the
    # event day is unknown but both occurred, keep them (the event did happen).
    died_event_free = (cohort["y_death"] == 1) & (y == 0)
    cohort[f"y_{base}_cs"] = y
    cohort[f"atrisk_{base}_cs"] = at & ~died_event_free
    n_at = int(cohort[f"atrisk_{base}_cs"].sum())
    n_y = int(cohort.loc[cohort[f"atrisk_{base}_cs"], f"y_{base}_cs"].sum())
    _log(f"  {base}: composite {int(cohort[f'y_{base}_or_death'].sum()):,} events | "
         f"cause-specific {n_y:,}/{n_at:,} ({100 * n_y / max(n_at, 1):.2f}%, "
         f"{int(died_event_free.sum()):,} removed as competing deaths)")
    return cohort


# Covariates are measured up to and including the index (AKI) day, never later. Exposure is
# chronic use in the year before the AKI, so anything recorded after day 0 happens after
# exposure and can be a consequence of it: a diagnosis in days 0-90 may be a drug's side
# effect, and creatinine in days 0-90 is the kidney's recovery trajectory. Adjusting for
# either blocks part of the effect being estimated, and for the non-recovery outcome a day-90
# creatinine is an early reading of the outcome itself. An earlier version measured covariates
# through the end of the 90-day blanking window; that was a bug.


def add_comorbidities(events: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Binary comorbidity flags from any diagnosis on or before the index day."""
    dx = events[events["source"] == "dx"]
    win = cohort[["patient_id", "index_day"]]
    m = dx.merge(win, on="patient_id", how="inner")
    m = m[m["day"] <= m["index_day"]]
    _log(f"  {len(m):,} baseline diagnosis rows for comorbidity flags")

    for name, prefixes in C.COMORBIDITY_NORM.items():
        hit = m["code"].str.startswith(tuple(prefixes))
        if name in C.COMORBIDITY_EXCLUDE_NORM:
            hit &= ~m["code"].str.startswith(C.COMORBIDITY_EXCLUDE_NORM[name])
        pids = m.loc[hit, "patient_id"].unique()
        cohort[f"cm_{name}"] = cohort["patient_id"].isin(pids).astype(int)

    # Utilization proxy: distinct baseline diagnosis-days. Sicker / more-observed patients
    # both accrue drugs and accrue outcomes, so this needs to be adjusted for.
    util = m.groupby("patient_id")["day"].nunique().rename("n_baseline_dx_days")
    cohort["n_baseline_dx_days"] = cohort["patient_id"].map(util).fillna(0).astype(int)
    return cohort


def add_labs(labs: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Baseline renal panel summarised over all history up to and including the index day."""
    if labs.empty:
        _log("  no lab cache — baseline lab covariates will be all-missing")
        for analyte in LAB_ANALYTES:
            for stat in ("mean", "min", "max", "last"):
                cohort[f"lab_{analyte}_{stat}"] = np.nan
        return cohort
    win = cohort[["patient_id", "index_day"]]
    m = labs.merge(win, on="patient_id", how="inner")
    m = m[m["day"] <= m["index_day"]]
    _log(f"  {len(m):,} baseline lab rows")

    agg = m.groupby(["patient_id", "analyte"])["value"].agg(["mean", "min", "max", "count"])
    # Last observed value at or before the AKI: the patient's state at presentation.
    last = m.sort_values("day").groupby(["patient_id", "analyte"])["value"].last().rename("last")
    agg = agg.join(last)

    for analyte in LAB_ANALYTES:
        if analyte not in agg.index.get_level_values("analyte"):
            for stat in ("mean", "min", "max", "last"):
                cohort[f"lab_{analyte}_{stat}"] = np.nan
            continue
        sub = agg.xs(analyte, level="analyte")
        for stat in ("mean", "min", "max", "last"):
            cohort[f"lab_{analyte}_{stat}"] = cohort["patient_id"].map(sub[stat])
    return cohort


def add_exposures(meds: pd.DataFrame, cohort: pd.DataFrame, groups: dict,
                  exposure_mode: str, min_starts: int, oral_only: bool = False,
                  systemic_only: bool = False) -> pd.DataFrame:
    """One 0/1 column per drug class: was it started during the exposure window?

    ``exposure_mode``:
      pre_index — used in the 365 days *before* the AKI. **The primary definition.** Exposure
                  is complete before the index event, so it cannot be a consequence of the AKI
                  or its severity.
      blanking  — started in [index, index+90d]. Available as a sensitivity analysis, but it
                  conflates chronic therapy with treatment given *for* the AKI admission:
                  vancomycin exposure jumps from 7.1% pre-index to 27.3% here, which is a
                  sepsis-severity marker rather than an exposure.
      continued — on the drug pre-index *and* again in [index, index+90d]. The deprescribing
                  question ("should this be stopped after AKI?"); cleanest clinically but the
                  thinnest cells, and continuation is itself a clinical decision.
      baseline  — any use on or before index+90d.

    ``systemic_only`` drops the rows whose route is a local dose form (NONSYSTEMIC_ROUTES).
    """
    code_to_groups: dict[str, list[str]] = {}
    for g, spec in groups.items():
        for code in spec["codes"]:
            code_to_groups.setdefault(code, []).append(g)

    win = cohort[["patient_id", "index_day", "blanking_end_day"]]
    m = meds.merge(win, on="patient_id", how="inner")
    if systemic_only and "route" in m.columns:
        route = m["route"].astype(str).str.strip().str.lower()
        local = route.str.contains("|".join(NONSYSTEMIC_ROUTES), regex=True)
        _log(f"  systemic routes only: dropped {int(local.sum()):,} of {len(m):,} medication rows "
             f"({', '.join(f'{k} {v:,}' for k, v in route[local].value_counts().head(6).items())})")
        m = m[~local.to_numpy()]
        no_oral = {c for g in NOT_ABSORBED_ORALLY for c in groups.get(g, {}).get("codes", [])}
        oral = (m["route"].astype(str).str.strip().str.lower() == "oral product") & m["code"].isin(no_oral)
        _log(f"  oral {'/'.join(NOT_ABSORBED_ORALLY).lower()} (not absorbed): dropped {int(oral.sum()):,} rows")
        m = m[~oral.to_numpy()]
    if oral_only and "route" in m.columns:
        # Restrict exposure to oral products, i.e. chronic outpatient therapy. An injectable
        # row is an inpatient administration, which for several classes is the *only* way they
        # appear: glycopeptides are 10.9% oral and aminoglycosides 2.0%, versus statins 96.5%
        # and diuretics 93.1%. Treating an IV administration as chronic exposure is what made
        # those classes unanalysable as pre-index exposures.
        before = len(m)
        m = m[m["route"].astype(str).str.strip().str.lower() == "oral product"]
        _log(f"  oral-only exposure: kept {len(m):,} of {before:,} medication rows")
    m = assign_groups(m, code_to_groups)

    pre_mask = (m["day"] >= m["index_day"] - PRE_INDEX_LOOKBACK_DAYS) & (m["day"] < m["index_day"])
    post_mask = (m["day"] >= m["index_day"]) & (m["day"] <= m["blanking_end_day"])

    def starts_wide(mask):
        # Count distinct start-days: a single stray order is weaker evidence of exposure than
        # repeated dispensings, and min_starts lets the analysis require the latter.
        s = m[mask].groupby(["patient_id", "group"])["day"].nunique().rename("n").reset_index()
        return s.pivot(index="patient_id", columns="group", values="n")

    pre_w, post_w = starts_wide(pre_mask), starts_wide(post_mask)

    def col(wide, g):
        s = cohort["patient_id"].map(wide[g]) if g in wide.columns else pd.Series(np.nan, index=cohort.index)
        return s.fillna(0).astype(int)

    new_cols = {}
    for g in sorted(groups):
        n_pre, n_post = col(pre_w, g), col(post_w, g)
        exp_pre = (n_pre >= min_starts).astype(int)
        exp_post = (n_post >= min_starts).astype(int)
        if exposure_mode == "pre_index":
            exp = exp_pre
        elif exposure_mode == "blanking":
            exp = exp_post
        elif exposure_mode == "continued":
            exp = (exp_pre & exp_post).astype(int)
        else:  # baseline: anything up to the end of blanking
            exp = ((n_pre + n_post) >= min_starts).astype(int)
        new_cols[f"nstarts_{g}"] = n_pre if exposure_mode == "pre_index" else n_post
        # Keep both timings regardless of mode, so sensitivity analyses need no rebuild.
        new_cols[f"exp_pre_{g}"] = exp_pre
        new_cols[f"exp_post_{g}"] = exp_post
        new_cols[f"exp_{g}"] = exp

    _log(f"  exposure mode '{exposure_mode}': "
         f"{int(pre_mask.sum()):,} pre-index rows, {int(post_mask.sum()):,} blanking-window rows")
    cohort = pd.concat([cohort, pd.DataFrame(new_cols, index=cohort.index)], axis=1)

    # Dose features over the same window the exposure flag uses, so dose and exposure always
    # refer to the same period. Only added when the extract carries `strength`.
    if "strength" in meds.columns:
        lo, hi = {
            "pre_index": (-PRE_INDEX_LOOKBACK_DAYS, 0),
            "blanking": (0, BLANKING_DAYS + 1),
            "continued": (-PRE_INDEX_LOOKBACK_DAYS, BLANKING_DAYS + 1),
        }.get(exposure_mode, (-PRE_INDEX_LOOKBACK_DAYS, BLANKING_DAYS + 1))
        windows = pd.DataFrame({
            "patient_id": cohort["patient_id"].values,
            "win_start": cohort["index_day"].values + lo,
            "win_end": cohort["index_day"].values + hi,
        })
        dose = build_dose_features(meds, windows, code_to_groups, sorted(groups), oral_only=True)
        cohort = cohort.merge(dose, on="patient_id", how="left")
        cov = {g: cohort.loc[cohort[f"exp_{g}"] == 1, f"hasdose_{g}"].mean()
               for g in sorted(groups) if f"hasdose_{g}"in cohort.columns}
        top = sorted(cov.items(), key=lambda kv: -(kv[1] if pd.notna(kv[1]) else 0))[:6]
        _log("  dose coverage among exposed (oral fills with a parseable strength): "
             + ", ".join(f"{g} {100 * v:.0f}%" for g, v in top if pd.notna(v)))
    return cohort


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--groups", type=Path, default=ROOT / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--exposure_mode", choices=["pre_index", "blanking", "continued", "baseline"],
                    default="pre_index")
    ap.add_argument("--oral_only", action="store_true",
                    help="Count only oral products as exposure (chronic outpatient therapy); "
                         "injectable rows are inpatient administrations")
    ap.add_argument("--systemic_only", action="store_true",
                    help="Drop local dose forms (eye, ear, nose, skin, inhaled, vaginal) from exposure")
    ap.add_argument("--min_starts", type=int, default=1,
                    help="Distinct start-days in the exposure window required to count as exposed")
    ap.add_argument("--blanking_event_policy", choices=["exclude", "ignore"], default="exclude",
                    help="exclude: an outcome during blanking makes the patient prevalent, not at risk")
    args = ap.parse_args()

    groups = json.loads(args.groups.read_text())

    _log("loading cache ...")
    patients = _read_cache(args.cache, "patients")
    # Diagnoses and medications are required (cohort entry, outcomes, exposure). Procedures and
    # labs only enrich the analysis, so a partial extraction still produces a usable cohort —
    # which matters because the raw scan runs for hours on the Drive mount.
    events_dx = _read_cache(args.cache, "events_dx")
    events_px = _read_cache(args.cache, "events_px", required=False)
    events = pd.concat([e for e in (events_dx, events_px) if not e.empty], ignore_index=True)
    if events_px.empty:
        _log("  NOTE: no procedure cache — kidney failure will be identified from ICD codes only")
    labs = _read_cache(args.cache, "labs", required=False)
    meds = _read_cache(args.cache, "medications")

    _log("building AKI index ...")
    cohort = build_index(events, patients)

    _log("labelling outcomes ...")
    cohort = label_outcome(events, cohort, C.KIDNEY_FAILURE_DX_NORM, C.KIDNEY_FAILURE_PX_NORM,
                           "kidney_failure", args.blanking_event_policy)
    # Primary cardiovascular outcome is acute MACE; heart failure is a separate outcome
    # because its codes recur chronically (see codes.py).
    cohort = label_outcome(events, cohort, C.MACE_NORM, (), "mace", args.blanking_event_policy)
    cohort = label_outcome(events, cohort, C.CVD_NORM, (), "cvd", args.blanking_event_policy)
    for comp, prefixes in C.CVD_COMPONENT_NORM.items():
        cohort = label_outcome(events, cohort, prefixes, (), f"cvd_{comp.lower()}",
                               args.blanking_event_policy)

    # Death is a competing risk, and a large one here: deaths outnumber kidney-failure events
    # roughly 3:1, and ~1,850 patients die without ever reaching kidney failure. Three
    # complementary views are labelled so a finding can be checked against all of them:
    #
    #   y_<outcome>            subdistribution / cumulative-incidence view. Patients who die
    #                          event-free stay in the denominator and simply never have the
    #                          event. This is what Fine-Gray targets, and it is the right
    #                          estimand for "what fraction actually progress" — but a drug
    #                          that raises mortality can lower it without helping the kidney.
    #   y_<outcome>_cs         cause-specific view: patients who die event-free are removed
    #                          from the at-risk set, so the contrast is about the event
    #                          process itself rather than the competing one.
    #   y_<outcome>_or_death   composite: immune to the competing risk by construction.
    #
    # An interaction that holds across all three is not an artifact of differential mortality.
    died_in_window = (
        cohort["death_day"].notna()
        & (cohort["death_day"] > cohort["blanking_end_day"])
        & (cohort["death_day"] <= cohort["pred_end_day"])
    )
    cohort["y_death"] = died_in_window.astype(int)
    cohort["atrisk_death"] = True
    _log(f"  death: {int(cohort['y_death'].sum()):,} deaths in the outcome window "
         f"({100 * cohort['y_death'].mean():.2f}%)")

    for base in ("kidney_failure", "mace", "cvd"):
        cohort = add_competing_views(cohort, base)

    _log("adding covariates ...")
    cohort = add_comorbidities(events, cohort)
    cohort = add_labs(labs, cohort)

    # KDIGO staging of the index episode. Dialysis during the episode is stage 3 by
    # definition, so those patients are identified from the kidney-replacement codes before
    # staging rather than left to the creatinine rule.
    krt = events[
        ((events["source"] == "dx") & events["code"].str.startswith(C.KIDNEY_FAILURE_DX_NORM)
         & ~icd10_lookalike(events["code"]))
        | ((events["source"] == "px") & events["code"].str.startswith(C.KIDNEY_FAILURE_PX_NORM))
    ].merge(cohort[["patient_id", "index_day"]], on="patient_id", how="inner")
    rrt_pids = set(krt.loc[(krt["day"] >= krt["index_day"])
                           & (krt["day"] <= krt["index_day"] + 7), "patient_id"])
    cohort = stage_aki(labs, cohort, rrt_pids=rrt_pids)
    staged = cohort["kdigo_known"].sum()
    dist = cohort["kdigo_stage"].value_counts(dropna=False).sort_index()
    _log(f"  KDIGO staged {staged:,}/{len(cohort):,} ({100 * staged / len(cohort):.1f}%); "
         + ", ".join(f"stage {int(k) if pd.notna(k) else 'NA'}: {v:,}" for k, v in dist.items()))
    src = cohort["baseline_source"].value_counts()
    _log(f"  baseline creatinine source: " + ", ".join(f"{k} {v:,}" for k, v in src.items()))

    # Renal recovery at ~day 90. Depends on creat_baseline, so it must follow staging.
    cohort = add_renal_recovery(labs, cohort)
    cohort = add_exposures(meds, cohort, groups, args.exposure_mode, args.min_starts,
                           oral_only=args.oral_only, systemic_only=args.systemic_only)

    cohort["is_male"] = (cohort["sex"] == "M").astype(int)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(args.out, index=False)
    _log(f"wrote {args.out}  ({len(cohort):,} patients x {cohort.shape[1]} columns)")

    _log("exposure prevalence in the cohort:")
    for g in sorted(groups):
        n = int(cohort[f"exp_{g}"].sum())
        _log(f"  {g:22s} {n:7,d}  ({100 * n / len(cohort):5.2f}%)")


if __name__ == "__main__":
    main()
