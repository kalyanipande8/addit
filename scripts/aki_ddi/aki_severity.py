"""KDIGO severity staging for the index AKI episode.

Severity is the largest confounder left in this analysis. A patient whose AKI is a transient
creatinine bump and one who needs dialysis in the same admission are both "AKI" in the cohort
today, yet they differ enormously in their risk of progressing to kidney failure *and* in what
they are prescribed afterwards — RAAS inhibitors and NSAIDs get withheld from the sick ones.
That is confounding by indication operating through a variable we were not measuring at all.

KDIGO stages the episode by how far creatinine rises above the patient's own baseline:

    stage 1   1.5-1.9x baseline, or a rise of >= 0.3 mg/dL
    stage 2   2.0-2.9x baseline
    stage 3   >= 3.0x baseline, or creatinine >= 4.0 mg/dL, or dialysis during the episode

The urine-output criterion is not available in this data, so staging is creatinine-only; that
under-stages some patients and is worth stating as a limitation, but the creatinine criterion
carries most of the prognostic signal in retrospective EHR work.

**Baseline choice matters.** KDIGO wants a stable pre-morbid creatinine. Taking the minimum
over a long look-back would ride the low tail of measurement noise and inflate every ratio, so
the baseline here is the *median* of values from 365 to 7 days before index — outside the
acute window, and robust to outliers. Patients with no pre-index creatinine fall back to the
lowest value in the episode window, which is the usual EHR compromise; ``baseline_source``
records which rule was used so the fallback group can be checked separately or excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Look-back for a stable pre-morbid creatinine, in days before index.
BASELINE_FROM, BASELINE_TO = 365, 7
# The acute episode: creatinine peak is taken over this window from index.
EPISODE_DAYS = 7
STAGE3_ABSOLUTE = 4.0   # mg/dL
STAGE1_DELTA = 0.3      # mg/dL

# --- renal recovery ---
# Recovery is read from the median creatinine over days 90-365 after the index AKI. Day 90 is
# where KDIGO's acute-kidney-disease window closes: dysfunction persisting beyond it is the
# AKI-to-CKD transition, so "not recovered after day 90" has a clinical meaning a shorter window
# lacks. Outpatient creatinine is drawn whenever someone happens to attend, so a window rather
# than a single day, and the median rather than one draw. On the AKI Research Network this
# window assessed 48.4% of the cohort with a non-recovery rate of 26.8%; windows from 60-120 to
# 60-365 gave rates of 25.2-26.8%, so the choice changes coverage, not what is measured.
RECOVERY_FROM = 90
RECOVERY_TO = 365
# ADQI/KDIGO consensus: complete recovery is creatinine back under 1.25x baseline. Patients
# between 1.25x and 1.5x are partial recoverers, and above 1.5x have not recovered at all.
RECOVERY_RATIO = 1.25
PARTIAL_RATIO = 1.50


def stage_aki(labs: pd.DataFrame, cohort: pd.DataFrame,
              rrt_pids: set[str] | None = None) -> pd.DataFrame:
    """Attach KDIGO staging columns to the cohort.

    Adds ``creat_baseline``, ``creat_peak``, ``creat_ratio``, ``kdigo_stage`` (0-3, where 0
    means an AKI code with no creatinine evidence of a rise), ``kdigo_known`` and
    ``baseline_source``. ``rrt_pids`` are patients receiving dialysis during the episode, who
    are stage 3 by definition regardless of creatinine.

    Also adds ``creat_n_prior``, the number of creatinine draws in the baseline window: how
    routinely the patient was being tested before the AKI. It is not a covariate in either
    adjustment set; it defines the routinely-tested population for the recovery outcome (see
    MEASURED_OUTCOMES in run_ddi_analysis.py).
    """
    out = cohort.copy()
    if labs.empty:
        for c in ("creat_baseline", "creat_peak", "creat_ratio"):
            out[c] = np.nan
        out["kdigo_stage"] = np.nan
        out["kdigo_known"] = 0
        out["baseline_source"] = "none"
        out["creat_n_prior"] = 0
        return out

    creat = labs[labs["analyte"] == "Creatinine"]
    # Physiologically implausible values are data errors, not severe AKI.
    creat = creat[(creat["value"] > 0.1) & (creat["value"] < 30)]

    win = cohort[["patient_id", "index_day"]]
    m = creat.merge(win, on="patient_id", how="inner")
    rel = m["day"] - m["index_day"]

    pre = m[(rel <= -BASELINE_TO) & (rel >= -BASELINE_FROM)]
    base_pre = pre.groupby("patient_id")["value"].median()

    episode = m[(rel >= 0) & (rel <= EPISODE_DAYS)]
    peak = episode.groupby("patient_id")["value"].max()
    # Fallback baseline for patients with no stable pre-index measurement.
    base_fallback = episode.groupby("patient_id")["value"].min()

    pid = out["patient_id"]
    # Distinct days, not rows: one draw stored twice (or under both creatinine LOINCs) is one test.
    out["creat_n_prior"] = pid.map(pre.groupby("patient_id")["day"].nunique()).fillna(0).astype(int)
    b_pre = pid.map(base_pre)
    b_fb = pid.map(base_fallback)
    out["creat_baseline"] = b_pre.fillna(b_fb)
    out["baseline_source"] = np.where(b_pre.notna(), "pre_index",
                                      np.where(b_fb.notna(), "episode_min", "none"))
    out["creat_peak"] = pid.map(peak)
    out["creat_ratio"] = out["creat_peak"] / out["creat_baseline"]

    ratio = out["creat_ratio"]
    delta = out["creat_peak"] - out["creat_baseline"]
    stage = pd.Series(np.nan, index=out.index, dtype=float)
    have = out["creat_peak"].notna() & out["creat_baseline"].notna()
    stage[have] = 0.0
    stage[have & ((ratio >= 1.5) | (delta >= STAGE1_DELTA))] = 1.0
    stage[have & (ratio >= 2.0)] = 2.0
    stage[have & ((ratio >= 3.0) | (out["creat_peak"] >= STAGE3_ABSOLUTE))] = 3.0
    if rrt_pids:
        stage[out["patient_id"].isin(rrt_pids)] = 3.0

    out["kdigo_stage"] = stage
    out["kdigo_known"] = stage.notna().astype(int)
    # One-hot for the design matrix, with unknown as its own level so that "we could not stage
    # this patient" is modelled rather than silently imputed to the mean.
    for s in (1, 2, 3):
        out[f"kdigo_{s}"] = (stage == s).astype(int)
    out["kdigo_unknown"] = stage.isna().astype(int)
    return out


def add_renal_recovery(labs: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Did kidney function recover after the AKI? An OUTCOME, never an adjustment variable.

    Failure to recover is among the strongest predictors of progression to CKD and end-stage
    disease, and it is the step the triple-whammy mechanism acts on: NSAIDs block afferent
    vasodilation, RAAS inhibitors block efferent vasoconstriction and diuretics deplete volume,
    so if the combination does harm, that harm shows as impaired recovery long before dialysis.
    ``y_nonrecovery`` is therefore a better-powered outcome sitting closer to the mechanism.

    It must **not** enter the adjustment set for the other outcomes. The primary exposure is
    measured before the AKI, so recovery happens *after* exposure and lies on the causal path

        drugs -> impaired recovery -> kidney failure

    which makes it a mediator. Adjusting for it would block the very pathway the study is
    looking for and bias the triple-whammy estimate toward null. (An earlier version of this
    module made the opposite claim and used it as a confounder; that was wrong. Confounding by
    indication through recovery only arises when exposure is measured after recovery, as in
    the ``continued`` design, and handling it there needs time-varying methods.) Stratifying on
    it is a mediation question, not ordinary effect modification.

    Patients with no creatinine in the window are left unassessed rather than assumed to have
    recovered. Note that this selects on follow-up testing, so the outcome describes the
    patients who were re-tested.

    Adds ``creat_recovery``, ``recovery_ratio``, ``recovery_status`` (complete/partial/none/
    unknown), ``recovered``, ``recovery_known``, and the outcome ``y_nonrecovery`` with
    ``atrisk_nonrecovery``.
    """
    out = cohort.copy()
    for c in ("creat_recovery", "recovery_ratio"):
        out[c] = np.nan
    out["recovery_status"] = "unknown"
    out["recovered"] = np.nan
    out["recovery_known"] = 0

    if labs.empty or "creat_baseline" not in out.columns:
        _log_recovery(out, note="no labs or no baseline creatinine — recovery not assessed")
        return out

    creat = labs[labs["analyte"] == "Creatinine"]
    creat = creat[(creat["value"] > 0.1) & (creat["value"] < 30)]

    m = creat.merge(out[["patient_id", "index_day"]], on="patient_id", how="inner")
    rel = m["day"] - m["index_day"]
    window = m[(rel >= RECOVERY_FROM) & (rel <= RECOVERY_TO)]
    # Median, not last: a single draw can catch a transient dehydration or a post-contrast
    # bump that does not represent where the patient settled.
    recov = window.groupby("patient_id")["value"].median()

    out["creat_recovery"] = out["patient_id"].map(recov)
    out["recovery_ratio"] = out["creat_recovery"] / out["creat_baseline"]

    known = out["recovery_ratio"].notna() & np.isfinite(out["recovery_ratio"])
    ratio = out["recovery_ratio"]
    status = pd.Series("unknown", index=out.index, dtype=object)
    status[known & (ratio < RECOVERY_RATIO)] = "complete"
    status[known & (ratio >= RECOVERY_RATIO) & (ratio < PARTIAL_RATIO)] = "partial"
    status[known & (ratio >= PARTIAL_RATIO)] = "none"
    out["recovery_status"] = status
    out["recovered"] = np.where(known, (ratio < RECOVERY_RATIO).astype(float), np.nan)
    out["recovery_known"] = known.astype(int)

    # As an outcome: non-recovery among patients we can actually assess. Patients with no
    # creatinine in the window are excluded from the at-risk set rather than assumed to have
    # recovered — absence of a test is not evidence of a normal result, and assuming otherwise
    # would bias toward recovery exactly in the least-engaged patients.
    out["y_nonrecovery"] = ((status == "none") | (status == "partial")).astype(int)
    out["atrisk_nonrecovery"] = known
    # One-hot for the design matrix, with unknown modelled rather than imputed.
    out["recovery_complete"] = (status == "complete").astype(int)
    out["recovery_partial"] = (status == "partial").astype(int)
    out["recovery_none"] = (status == "none").astype(int)
    out["recovery_unknown"] = (~known).astype(int)

    _log_recovery(out)
    return out


def _log_recovery(cohort: pd.DataFrame, note: str = "") -> None:
    import time
    stamp = time.strftime("%H:%M:%S")
    if note:
        print(f"[{stamp}]   recovery: {note}", flush=True)
        return
    n = len(cohort)
    known = int(cohort["recovery_known"].sum())
    counts = cohort["recovery_status"].value_counts()
    print(f"[{stamp}]   renal recovery assessed for {known:,}/{n:,} "
          f"({100 * known / max(n, 1):.1f}%); "
          + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    if known:
        atr = int(cohort["atrisk_nonrecovery"].sum())
        ev = int(cohort.loc[cohort["atrisk_nonrecovery"], "y_nonrecovery"].sum())
        print(f"[{stamp}]   nonrecovery: {atr:,} at risk, {ev:,} events "
              f"({100 * ev / max(atr, 1):.2f}%)", flush=True)
