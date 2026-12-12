"""Estimate drug-drug interaction effects on kidney failure and cardiovascular disease
in the AKI cohort.

For every ordered-unique pair of drug classes and every outcome, this fits the four-arm
causal model in ``ddi_estimator`` and writes one row per (pair, outcome) with the DDI ATE
score, its confidence interval, the component single-drug effects and overlap diagnostics.

    python scripts/aki_ddi/run_ddi_analysis.py
    python scripts/aki_ddi/run_ddi_analysis.py --pairs NSAID:RAAS NSAID:DIURETIC RAAS:DIURETIC
    python scripts/aki_ddi/run_ddi_analysis.py --outcomes kidney_failure
    python scripts/aki_ddi/run_ddi_analysis.py --outcomes nonrecovery_ipw nonrecovery_routine

The confounder set X deliberately **excludes the two drug classes being tested** but keeps
every other class, so a pair effect is not confounded by co-prescribing of the rest.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddi_estimator import estimate_pair, result_to_row  # noqa: E402
from phi_covariates import Phi  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

# Primary outcomes plus their competing-risk counterparts. A finding is only believable if it
# survives all three views of the same event (see build_aki_cohort.py).
DEFAULT_OUTCOMES = [
    "kidney_failure", "kidney_failure_cs", "kidney_failure_or_death",
    "mace", "mace_cs", "mace_or_death",
]

# Pairs with an established or hypothesised interaction in AKI. Reported first; --all_pairs
# adds the full combinatorial sweep for discovery.
PRIORITY_PAIRS = [
    ("NSAID", "RAAS"),          # classic hemodynamic AKI pair
    ("NSAID", "DIURETIC"),
    ("RAAS", "DIURETIC"),       # "triple whammy" components
    ("NSAID", "PPI"),
    ("RAAS", "SGLT2"),
    ("DIURETIC", "SGLT2"),
    ("GLYCOPEPTIDE", "NSAID"),  # vancomycin nephrotoxicity potentiation
    ("GLYCOPEPTIDE", "RAAS"),
    ("CALCINEURIN_INH", "NSAID"),
    ("CALCINEURIN_INH", "RAAS"),
    ("PLATINUM_CHEMO", "NSAID"),
    ("RAAS", "MRA"),            # hyperkalemia / renal decline
    ("RAAS", "BETA_BLOCKER"),
    ("STATIN", "RAAS"),
    ("METFORMIN", "RAAS"),
]

# Covariate blocks always included in X.
BASE_COVARS = ["age", "is_male", "n_baseline_dx_days"]

# Short adjustment set for small subsets, where the full ~90-column matrix breaks the
# propensity model. Chosen for what actually confounds progression after AKI rather than by
# a variable-selection routine: age and sex; the comorbidities that drive both prescribing and
# renal/CV outcomes; baseline kidney function; and index year for secular trends.
PARSIMONIOUS_COVARS = [
    "age", "is_male", "index_year",
    "cm_ckd", "cm_diabetes", "cm_hypertension", "cm_heart_failure", "cm_sepsis",
    "lab_Creatinine_max", "lab_eGFR_min", "lab_Albumin_mean",
    # Severity of the index episode: the strongest single confounder, since it drives both
    # progression and what gets prescribed afterwards.
    "kdigo_1", "kdigo_2", "kdigo_3", "kdigo_unknown",
]

# Severity columns added to the full design matrix when present. Renal recovery is
# deliberately absent: with exposure measured before the AKI, recovery is a mediator on the
# path drugs -> impaired recovery -> kidney failure, and adjusting for it would block the
# effect being estimated. It is an outcome (y_nonrecovery), not a covariate.
SEVERITY_COVARS = ["kdigo_1", "kdigo_2", "kdigo_3", "kdigo_unknown", "creat_ratio"]
# Since 2026-11-26 they are left out unless asked for (severity=True / --with_severity). They are
# measured in days 0-7, after the exposure, so like recovery they can lie on the path from the
# drugs to the outcome; the transformer never had them (tx_data.py), and AIPW now matches it.
ADJUST_FOR_SEVERITY = False

# Renal recovery is observed only in patients re-tested in days 90-365 (31% of the cohort).
# Patients on chronic medication get routine monitoring labs, while others are mostly
# re-tested when something is wrong — and if re-testing responds to how the kidney is doing,
# the measured subset is selected on the outcome itself. Plain "nonrecovery" is the
# complete-case analysis. The variants below are estimated over everyone in a population,
# carrying the unmeasured with inverse-probability-of-measurement weights (P(re-tested | drugs,
# covariates)):
#
#   nonrecovery_ipw      everyone with a baseline creatinine (where recovery is definable).
#                        Corrects selection that runs through baseline factors and exposure;
#                        it cannot correct re-testing driven by the outcome itself.
#   nonrecovery_routine  only patients tested >= ROUTINE_MIN_TESTS times in the baseline year.
#                        Their follow-up creatinine is largely scheduled rather than prompted,
#                        so measurement depends far less on how the kidney is doing. If the
#                        protective-looking associations shrink here, they were ascertainment
#                        artifacts; if they persist, they are confounding.
#
# name -> (outcome it is built from, eligibility of a cohort row)
ROUTINE_MIN_TESTS = 2
MEASURED_OUTCOMES = {
    "nonrecovery_ipw": ("nonrecovery", lambda d: d["creat_baseline"].notna()),
    # Patients with a kidney-failure code on or before the index day (already on dialysis or with
    # end-stage disease) cannot "recover": their creatinine tracks dialysis, not the kidney.
    # Excluded since 2026-11-27 (cohorts built before then lack the column and keep them).
    "nonrecovery_routine": ("nonrecovery", lambda d: d["creat_baseline"].notna()
                            & (d["creat_n_prior"] >= ROUTINE_MIN_TESTS)
                            & ~d.get("before_index_kidney_failure", pd.Series(False, index=d.index)).astype(bool)),
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Drugs prescribed for one condition barely overlap with non-users in the whole AKI cohort:
# comparing users with everyone else asks what the drug would do to patients who would never be
# given it, which the data cannot answer (50-77% of patients fell outside [0.01, 0.99]
# propensity). With --indicated, each such drug, and any pair containing it, is analysed only
# in the population it is prescribed to, where users and non-users are comparable candidates.
# SGLT2 inhibitors and GLP-1 RAs are further limited to index years from 2019, when guideline
# endorsement made them routine in diabetes; before that almost nobody received them, so index
# year alone would separate users from non-users. Calcineurin inhibitors have no workable
# population: the cohort has no transplant flag, and nearly every transplant recipient takes one.
#
# name -> (label, rows in the population)
POPULATIONS = {
    "diabetes": ("diabetes", lambda d: d["cm_diabetes"] == 1),
    "diabetes_2019": ("diabetes, index 2019+",
                      lambda d: (d["cm_diabetes"] == 1) & (d["index_year"] >= 2019)),
    "heart_failure": ("heart failure", lambda d: d["cm_heart_failure"] == 1),
    "cancer": ("cancer", lambda d: d["cm_cancer"] == 1),
}
INDICATED = {"SGLT2": "diabetes_2019", "GLP1_RA": "diabetes_2019", "METFORMIN": "diabetes",
             "MRA": "heart_failure", "PLATINUM_CHEMO": "cancer"}


def indicated_population(drugs) -> str | None:
    """Population a drug or pair is analysed in under --indicated: that of whichever drug has
    one, the narrower when both are diabetes, and None when there is none or they conflict."""
    pops = {INDICATED[g] for g in drugs if g in INDICATED}
    if pops == {"diabetes", "diabetes_2019"}:
        return "diabetes_2019"
    return pops.pop() if len(pops) == 1 else None


def in_population(df: pd.DataFrame, population: str) -> pd.DataFrame:
    return df[POPULATIONS[population][1](df).to_numpy()].reset_index(drop=True)


def attach_outcomes(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Join outcome columns kept beside the cohort (e.g. aki_ddi_negative_controls.parquet) on
    patient_id. A left join keeps the cohort's row order, which the transformer's sequences
    rely on; patients missing from the file are not at risk."""
    extra = pd.read_parquet(path)
    cols = [c for c in extra.columns if c != "patient_id" and c not in df.columns]
    out = df.merge(extra[["patient_id"] + cols], on="patient_id", how="left", validate="one_to_one")
    for c in cols:
        if c.startswith("atrisk_"):
            out[c] = out[c].fillna(False).astype(bool)
        elif c.startswith("y_"):
            out[c] = out[c].fillna(0).astype(int)
    _log(f"joined {len(cols)} outcome columns from {path.name}")
    return out


def outcome_mask(df: pd.DataFrame, outcome: str) -> np.ndarray | None:
    """Which cohort rows an outcome is analysed in, or None if the cohort lacks what it needs."""
    if outcome in MEASURED_OUTCOMES:
        base, eligible = MEASURED_OUTCOMES[outcome]
        try:
            return (eligible(df) & df[f"atrisk_{base}"].notna()).to_numpy()
        except KeyError as e:   # cohort built before the column existed
            _log(f"  {outcome}: cohort lacks {e} — rebuild it with build_aki_cohort.py")
            return None
    if f"y_{outcome}" not in df.columns:
        return None
    return df[f"atrisk_{outcome}"].astype(bool).to_numpy()


def outcome_rows(df: pd.DataFrame, outcome: str) -> pd.DataFrame | None:
    """The patients an outcome is analysed in, or None if the cohort lacks what it needs."""
    mask = outcome_mask(df, outcome)
    return None if mask is None else df[mask].reset_index(drop=True)


def outcome_arrays(sub: pd.DataFrame, outcome: str) -> tuple[np.ndarray, np.ndarray | None]:
    """(y, r) for rows from ``outcome_rows``: r marks whose outcome was measured, and is None
    when every row's outcome is observed."""
    if outcome in MEASURED_OUTCOMES:
        base = MEASURED_OUTCOMES[outcome][0]
        r = sub[f"atrisk_{base}"].astype(bool).to_numpy()
        return np.where(r, sub[f"y_{base}"].to_numpy(dtype=float), 0.0), r
    return sub[f"y_{outcome}"].to_numpy(dtype=float), None


def describe_outcome(outcome: str, y: np.ndarray, r: np.ndarray | None) -> str:
    if r is None:
        return f"outcome {outcome}: {len(y):,} at risk, {int(y.sum()):,} events ({100 * y.mean():.2f}%)"
    return (f"outcome {outcome}: {len(y):,} eligible, {int(r.sum()):,} measured "
            f"({100 * r.mean():.1f}%), {int(y.sum()):,} events among measured "
            f"({100 * y[r].mean():.2f}%)")


def overlap_closure(groups_spec: dict, targets) -> set[str]:
    """Every group that is not safe to condition on when ``targets`` are the treatments.

    Drug classes are not disjoint: composites such as RAAS are unions of ACEI and ARB, and
    DIURETIC is a union of LOOP_DIURETIC, THIAZIDE and K_SPARING. Leaving a component in the
    covariate set while its composite is the treatment means conditioning on a near-perfect
    proxy for the treatment itself — the propensity model becomes degenerate, overlap
    collapses, and the interaction estimate is badly wrong (in testing this both halved a
    planted effect and manufactured a p=1e-13 interaction where none existed).
    """
    out = set(targets)
    for g in targets:
        codes_g = set(groups_spec.get(g, {}).get("codes", []))
        for other, spec in groups_spec.items():
            if other in out:
                continue
            if g in spec.get("composed_of", []) or other in groups_spec.get(g, {}).get("composed_of", []):
                out.add(other)
            elif codes_g and set(spec.get("codes", [])) & codes_g:
                out.add(other)
    return out


def build_covariates(df: pd.DataFrame, groups: list[str], exclude,
                     parsimonious: bool = False,
                     outcome: str = "", dose: bool = False,
                     severity: bool | None = None) -> tuple[np.ndarray, list[str]]:
    """Design matrix: demographics, comorbidities, baseline labs, index year, and the
    exposure indicators for every drug class except the two under test.

    ``parsimonious`` keeps only a small, clinically-chosen adjustment set. The full matrix is
    ~90 columns, which is fine against 25,000 patients and catastrophic against a few hundred:
    the propensity model separates, propensities pin to the clip, inverse-propensity weights
    hit their ceiling, and AIPW returns probabilities outside [0,1]. The rule of thumb is
    roughly ten outcome events per covariate, so any subset analysis (dose-scale especially)
    needs the short list rather than everything available.

    ``dose`` adds the other classes' doses as severity markers: ``dose_z_<g>`` (a user's mean
    standardized dose; 0 for a non-user or a user without a recorded strength) and
    ``dose_unknown_<g>`` (a user without one). The classes under test are in ``exclude``, so
    their own doses never enter.

    ``severity`` adds the index episode's KDIGO stage and creatinine ratio (SEVERITY_COVARS);
    None means ADJUST_FOR_SEVERITY, which is False.
    """
    # Recovery columns are in no adjustment list (they are a mediator, see SEVERITY_COVARS),
    # so this is a backstop: should one ever be added, it is still never used to adjust the
    # outcome derived from it.
    drop = set()
    if "nonrecovery" in outcome:
        drop = {c for c in df.columns if c.startswith("recovery_")}

    if not (ADJUST_FOR_SEVERITY if severity is None else severity):
        drop |= set(SEVERITY_COVARS)

    if parsimonious:
        keep = [c for c in PARSIMONIOUS_COVARS if c in df.columns and c not in drop]
        x = df[keep].astype(float)
        x = x.fillna(x.median()).fillna(0.0).to_numpy()
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), list(keep)

    cols: list[str] = []
    blocks: list[np.ndarray] = []

    base = df[BASE_COVARS].astype(float)
    blocks.append(base.to_numpy())
    cols += BASE_COVARS

    cm_cols = [c for c in df.columns if c.startswith("cm_")]
    blocks.append(df[cm_cols].astype(float).to_numpy())
    cols += cm_cols

    lab_cols = [c for c in df.columns if c.startswith("lab_")]
    labs = df[lab_cols].astype(float)
    # Missing labs are informative (a patient with no creatinine drawn is different), so
    # impute to the median and carry an explicit missingness indicator alongside.
    miss = labs.isna().astype(float)
    miss.columns = [f"{c}_missing" for c in lab_cols]
    labs = labs.fillna(labs.median())
    labs = labs.fillna(0.0)
    blocks.append(labs.to_numpy())
    cols += lab_cols
    blocks.append(miss.to_numpy())
    cols += list(miss.columns)

    other = [g for g in groups if g not in exclude]
    exp_cols = [f"exp_{g}" for g in other]
    blocks.append(df[exp_cols].astype(float).to_numpy())
    cols += exp_cols

    if dose:
        for g in other:
            if f"dose_z_{g}" not in df.columns:
                continue
            z = df[f"dose_z_{g}"].astype(float)
            unknown = ((df[f"exp_{g}"] == 1) & z.isna()).astype(float)
            blocks.append(np.column_stack([z.fillna(0.0).to_numpy(), unknown.to_numpy()]))
            cols += [f"dose_z_{g}", f"dose_unknown_{g}"]

    year = df["index_year"].astype(float).to_numpy().reshape(-1, 1)
    blocks.append(year)
    cols.append("index_year")

    sev = [c for c in SEVERITY_COVARS if c in df.columns and c not in drop]
    if sev:
        s = df[sev].astype(float)
        s = s.fillna(s.median()).fillna(0.0)
        blocks.append(s.to_numpy())
        cols += sev

    x = np.hstack(blocks)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    # Same default as run_single_drug.py: the groups file built for this dataset, beside the
    # cohort. (It used to default to the copy in the code checkout, so the 07 Phi pair runs,
    # which pass no --groups, could read different drug definitions than everything else.)
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "paper_outputs/tables/aki_ddi_ate.csv")
    ap.add_argument("--outcomes", nargs="*", default=DEFAULT_OUTCOMES)
    ap.add_argument("--extra_outcomes", type=Path, default=None,
                    help="Parquet of further outcomes to join on patient_id (build_negative_controls.py)")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="Explicit pairs as A:B; defaults to the priority list")
    ap.add_argument("--all_pairs", action="store_true", help="Sweep every drug-class combination")
    ap.add_argument("--indicated", action="store_true",
                    help="Analyse each pair containing a single-indication drug (INDICATED) only in "
                         "that drug's population; defaults the pairs to the priority pairs with one")
    ap.add_argument("--min_cell", type=int, default=25, help="Minimum patients in each of the four arms")
    ap.add_argument("--min_exposure_prev", type=float, default=0.005,
                    help="Skip drug classes exposed in fewer than this fraction of the cohort")
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--trim", type=float, default=0.01,
                    help="Drop patients whose probability of any arm is below this, then "
                         "estimate in the remaining overlap population")
    ap.add_argument("--phi", type=Path, default=None,
                    help="phi.npz from encode_phi.py: adjust for the transformer representation "
                         "instead of the engineered covariates")
    ap.add_argument("--phi_heldout", action="store_true",
                    help="with --phi, estimate only on patients the representation was not trained on")
    ap.add_argument("--parsimonious", action="store_true",
                    help="Use the short clinical adjustment set instead of the full matrix "
                         "(automatic for dose-scale subsets, which cannot carry ~90 covariates)")
    ap.add_argument("--dose_scale", action="store_true",
                    help="Interaction on the dose scale: restrict to dual users with a "
                         "parseable strength on both drugs and split each at the median "
                         "standardized dose. Far less confounded than the binary contrast, "
                         "but runs on the ~10-25%% of patients whose fills record a strength")
    ap.add_argument("--min_dose_events", type=int, default=40,
                    help="Minimum outcome events in the dose subset before it is estimated")
    ap.add_argument("--max_frac_trimmed", type=float, default=0.40,
                    help="Refuse to estimate a pair if more than this fraction must be trimmed")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="Bootstrap replicates for the DDI interval. 0 uses the fast "
                         "influence-function interval, which is mildly anti-conservative; "
                         "use 200+ for any pair reported as a finding.")
    ap.add_argument("--with_severity", action="store_true",
                    help="Also adjust for the index AKI's KDIGO stage and creatinine ratio (days 0-7); "
                         "off by default since 2026-11-26, as they come after the exposure")
    args = ap.parse_args()
    if args.with_severity:
        global ADJUST_FOR_SEVERITY
        ADJUST_FOR_SEVERITY = True
    phi = Phi(args.phi) if args.phi else None

    df = pd.read_parquet(args.cohort)
    if args.extra_outcomes:
        df = attach_outcomes(df, args.extra_outcomes)
    groups_spec = json.loads(args.groups.read_text())
    _log(f"cohort: {len(df):,} AKI patients | adjustment: "
         + (f"transformer Phi ({args.phi})" + (", held-out only" if args.phi_heldout else "")
            if phi is not None else "engineered covariates"))

    all_groups = sorted(g for g in groups_spec if f"exp_{g}" in df.columns)
    prev = {g: df[f"exp_{g}"].mean() for g in all_groups}
    usable = [g for g in all_groups if prev[g] >= args.min_exposure_prev]
    _log(f"{len(usable)}/{len(all_groups)} drug classes above {args.min_exposure_prev:.1%} prevalence")

    # Composite groups overlap their own components (RAAS contains ACEI/ARB), so never pair
    # a composite with a class it is built from — the arms would not be disjoint.
    composed = {g: set(spec.get("composed_of", [])) for g, spec in groups_spec.items()}

    def overlapping(ga: str, gb: str) -> bool:
        if ga not in groups_spec or gb not in groups_spec:
            return False
        return gb in composed.get(ga, ()) or ga in composed.get(gb, ()) or bool(
            set(groups_spec[ga]["codes"]) & set(groups_spec[gb]["codes"])
        )

    if args.pairs:
        pairs = []
        for p in args.pairs:
            if ":" not in p:
                raise SystemExit(f"--pairs expects A:B, got {p!r}")
            ga, gb = p.split(":", 1)
            unknown = [g for g in (ga, gb) if g not in groups_spec]
            if unknown:
                raise SystemExit(f"unknown drug class(es) {unknown} — "
                                 f"available: {', '.join(sorted(groups_spec))}")
            pairs.append((ga, gb))
    elif args.all_pairs:
        pairs = list(combinations(usable, 2))
    elif args.indicated:
        pairs = [p for p in PRIORITY_PAIRS if p[0] in usable and p[1] in usable
                 and indicated_population(p) is not None]
    else:
        pairs = [p for p in PRIORITY_PAIRS if p[0] in usable and p[1] in usable]
        if not pairs:
            _log("WARNING: no priority pair has enough exposure prevalence; falling back to all pairs")
            pairs = list(combinations(usable, 2))

    pairs = [(a, b) for a, b in pairs if not overlapping(a, b)]
    _log(f"{len(pairs)} pairs x {len(args.outcomes)} outcomes to estimate")

    rows = []
    for outcome in args.outcomes:
        sub = outcome_rows(df, outcome)
        if sub is None or sub.empty:
            _log(f"  skipping outcome {outcome}: " + ("not in this cohort" if sub is None else "no eligible patients"))
            continue
        if phi is not None and args.phi_heldout:
            sub = sub[phi.heldout_mask(sub)].reset_index(drop=True)
        y_all, r_all = outcome_arrays(sub, outcome)
        _log(describe_outcome(outcome, y_all, r_all))

        for ga, gb in pairs:
            if f"exp_{ga}" not in sub.columns or f"exp_{gb}" not in sub.columns:
                continue
            population, base, y_base, r_base = "all", sub, y_all, r_all
            if args.indicated:
                population = indicated_population((ga, gb))
                if population is None:
                    _log(f"  {ga} + {gb}: skipped — no single indicated population")
                    continue
                base = in_population(sub, population)
                y_base, r_base = outcome_arrays(base, outcome)
                _log(f"  {ga} + {gb}: {POPULATIONS[population][0]} population, {len(base):,} patients")

            if args.dose_scale:
                # Dose-scale contrast: restrict to patients taking BOTH drugs with a parseable
                # strength on both, then split each drug at the median standardized dose among
                # those dual users. Everyone in the analysis is a user of both, so "who gets
                # the drug" confounding is largely differenced out and what varies is how much
                # — the same within-user dose-gradient logic that made the losartan
                # dose-response survive adjustment when its binary ATE did not.
                need = [f"dose_z_{ga}", f"dose_z_{gb}"]
                if any(c not in base.columns for c in need):
                    _log(f"  {ga} + {gb}: skipped — no dose features in cohort")
                    continue
                keep = (base[f"exp_{ga}"] == 1) & (base[f"exp_{gb}"] == 1) \
                    & base[f"dose_z_{ga}"].notna() & base[f"dose_z_{gb}"].notna()
                dsub = base[keep].reset_index(drop=True)
                y_vec, r_vec = outcome_arrays(dsub, outcome)
                n_ev = int(y_vec.sum())
                if len(dsub) < 4 * args.min_cell or n_ev < args.min_dose_events:
                    _log(f"  {ga} + {gb}: skipped — dose subset too small "
                         f"(n={len(dsub):,}, events={n_ev}; need >={args.min_dose_events} events)")
                    continue
                a_vec = (dsub[f"dose_z_{ga}"] > dsub[f"dose_z_{ga}"].median()).astype(int).to_numpy()
                b_vec = (dsub[f"dose_z_{gb}"] > dsub[f"dose_z_{gb}"].median()).astype(int).to_numpy()
                _log(f"  {ga} + {gb}: dose subset n={len(dsub):,}, events={n_ev} "
                     f"({100 * n_ev / len(dsub):.1f}%)")
            else:
                dsub, y_vec, r_vec = base, y_base, r_base
                a_vec = base[f"exp_{ga}"].to_numpy()
                b_vec = base[f"exp_{gb}"].to_numpy()

            # Small subsets cannot carry the full matrix; ~10 events per covariate is the
            # limit before the propensity model separates.
            n_ev_sub = int(y_vec.sum())
            parsimonious = args.parsimonious or (args.dose_scale and n_ev_sub < 10 * 90)
            excl = overlap_closure(groups_spec, (ga, gb))
            if phi is not None:
                x, cnames = phi.design(dsub, all_groups, excl)
            else:
                x, cnames = build_covariates(dsub, all_groups, exclude=excl,
                                             parsimonious=parsimonious, outcome=outcome)
            if parsimonious and args.dose_scale:
                _log(f"      using parsimonious adjustment set ({len(cnames)} covariates "
                     f"for {n_ev_sub} events)")
            res = estimate_pair(
                y_vec,
                a_vec,
                b_vec,
                x,
                group_a=ga, group_b=gb, outcome=outcome,
                clip=args.clip, n_splits=args.n_splits, seed=args.seed,
                min_cell=args.min_cell, n_bootstrap=args.bootstrap,
                trim=args.trim, max_frac_trimmed=args.max_frac_trimmed,
                r=r_vec,
            )
            rows.append({**result_to_row(res), "population": population})
            if np.isnan(res.ddi_ate):
                _log(f"  {ga} + {gb}: skipped — {res.note}")
            else:
                extra = f"  [{res.note}]" if res.note else ""
                _log(f"  {ga} + {gb}: DDI ATE = {res.ddi_ate:+.5f} "
                     f"[{res.ddi_ate_lo:+.5f}, {res.ddi_ate_hi:+.5f}] p={res.ddi_ate_p:.3g} "
                     f"(n11={res.n_11}){extra}")

    out = pd.DataFrame(rows)
    if not out.empty:
        out["adjustment"] = (("phi_heldout" if args.phi_heldout else "phi")
                             if phi is not None else "engineered")
        # Benjamini-Hochberg within each outcome: a pair sweep tests many interactions at
        # once, and raw p-values would surface spurious ones.
        out["ddi_ate_q"] = np.nan
        for outcome, grp in out.groupby("outcome"):
            p = grp["ddi_ate_p"].dropna().sort_values()
            if p.empty:
                continue
            m = len(p)
            q = (p.to_numpy() * m / np.arange(1, m + 1))
            q = np.minimum.accumulate(q[::-1])[::-1].clip(0, 1)
            out.loc[p.index, "ddi_ate_q"] = q
        out = out.sort_values(["outcome", "ddi_ate_p"], na_position="last")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    _log(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
