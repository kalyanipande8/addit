"""Dose features from the raw ``strength`` string on medication_ingredient rows.

TriNetX records strength as free text on the dispensed product — "20 MG", "15 MG/ML",
"0.103 MEQ/ML", or the literal "Unknown". Three facts about this field drive every decision
here, all measured on the extracted cohort rather than assumed:

1. **It is mostly missing.** Only ~17% of rows carry a real strength, and at patient level
   11.8% (NSAID) to 26.9% (statin) of exposed patients have even one parseable fill. Any dose
   analysis therefore runs on a subset, and that subset is defined by which data source the
   record came from — not by the patient — so it must be reported as a restricted analysis,
   never silently substituted for the main one.
2. **Raw mg is not comparable across ingredients.** 5 mg of amlodipine and 500 mg of metformin
   are both ordinary doses. Strength is therefore standardized *within ingredient* (z-score of
   log mg) before being combined into a class-level dose, so "+1 SD" means the same thing for
   every drug — the same scale the losartan dose-response in the BIBM paper used.
3. **Per-volume strengths are a different quantity.** "15 MG/ML" is a concentration, not an
   amount per dose; without volume administered it cannot be turned into a dose. Those rows
   are parsed but flagged, and the default dose feature uses solid/oral amounts only.

What this module deliberately does *not* claim to produce is mg/day. Daily dose needs
frequency and days-supply, and ``medication_ingredient.csv`` carries neither (only
``medication_drug.csv`` has ``days_supply``, on drug-level rather than ingredient-level
codes). ``n_fills`` is provided alongside as an exposure-intensity measure with 100% coverage.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# "20 MG", "0.5 MG", "100 MCG", "1 G" -> amount + unit.  A trailing "/ML" (or any per-volume
# denominator) marks a concentration and is captured separately.
_STRENGTH = re.compile(
    r"^\s*(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>MG|MCG|UG|G|UNT|MEQ)\s*(?P<per>/\s*(?:ML|L|HR|MG))?\s*$",
    re.IGNORECASE,
)

# Only mass units convert to a common scale. UNT (units, e.g. insulin) and MEQ (milliequivalents)
# are real measurements but not milligrams, so they are kept out of the mg feature.
_TO_MG = {"MG": 1.0, "MCG": 1e-3, "UG": 1e-3, "G": 1000.0}

MISSING = {"", "unknown", "nan", "none"}


def parse_strength(value: str) -> tuple[float | None, bool]:
    """Return ``(mg, is_concentration)`` for one raw strength string.

    ``mg`` is None when the value is missing, unparseable, or in a non-mass unit.
    ``is_concentration`` is True for per-volume strengths such as "15 MG/ML", whose number is
    an amount per unit volume rather than an amount per dose.
    """
    if value is None:
        return None, False
    s = str(value).strip()
    if s.lower() in MISSING:
        return None, False
    m = _STRENGTH.match(s)
    if not m:
        return None, False
    unit = m.group("unit").upper()
    if unit not in _TO_MG:
        return None, False
    amount = float(m.group("amount")) * _TO_MG[unit]
    if not np.isfinite(amount) or amount <= 0:
        return None, False
    return amount, m.group("per") is not None


def assign_groups(df: pd.DataFrame, code_to_groups: dict[str, list[str]]) -> pd.DataFrame:
    """Attach a ``group`` column, duplicating rows whose code belongs to several groups.

    The obvious spelling — ``df["code"].map(code_to_groups).explode("group")`` — breaks once
    ``code`` is categorical, because mapping a categorical builds a new categorical and the
    mapping's values are lists, which are unhashable. It is also slower: ``explode`` on a
    frame of hundreds of millions of rows materialises the whole thing again.

    Joining against a small (code, group) table does the same one-to-many expansion through
    the merge itself, works regardless of dtype, and lets ``code`` be dropped immediately
    afterwards — which matters when the caller is holding ~580M medication rows.
    """
    pairs = pd.DataFrame(
        [(code, g) for code, groups in code_to_groups.items() for g in groups],
        columns=["code", "group"],
    )
    out = df.merge(pairs, on="code", how="inner")
    out["group"] = out["group"].astype("category")
    return out


def add_strength_columns(meds: pd.DataFrame) -> pd.DataFrame:
    """Attach ``strength_mg`` and ``is_concentration`` to a medication frame.

    Parsing is done once over the distinct strings (a few thousand) rather than per row
    (millions), which is what makes this cheap enough to run inline.
    """
    if "strength" not in meds.columns:
        return meds.assign(strength_mg=np.nan, is_concentration=False)

    uniq = meds["strength"].astype(str).unique()
    parsed = {s: parse_strength(s) for s in uniq}
    mg = {s: v[0] for s, v in parsed.items()}
    conc = {s: v[1] for s, v in parsed.items()}
    out = meds.copy()
    out["strength_mg"] = out["strength"].astype(str).map(mg).astype(float)
    out["is_concentration"] = out["strength"].astype(str).map(conc).fillna(False)
    return out


def standardize_within_ingredient(df: pd.DataFrame, min_per_ingredient: int = 30) -> pd.Series:
    """z-score of log strength within each ingredient code.

    Log first: dose distributions are multiplicative (10/20/40 mg, not 10/20/30), so a z-score
    on the raw scale would be dominated by the top of the range. Ingredients with fewer than
    ``min_per_ingredient`` observed patients get NaN rather than a z-score computed from a
    handful of values.
    """
    z = pd.Series(np.nan, index=df.index, dtype=float)
    ok = df["strength_mg"].notna() & (df["strength_mg"] > 0)
    if not ok.any():
        return z
    logmg = np.log(df.loc[ok, "strength_mg"])
    grp = df.loc[ok, "code"]
    stats = logmg.groupby(grp).agg(["mean", "std", "size"])
    usable = stats[(stats["size"] >= min_per_ingredient) & (stats["std"] > 0)]
    mean = grp.map(usable["mean"])
    std = grp.map(usable["std"])
    z.loc[ok] = ((logmg - mean) / std).values
    return z


def build_dose_features(
    meds: pd.DataFrame,
    windows: pd.DataFrame,
    code_to_groups: dict[str, list[str]],
    groups: list[str],
    oral_only: bool = True,
    min_per_ingredient: int = 30,
) -> pd.DataFrame:
    """Per-patient dose features for each drug class inside an exposure window.

    ``windows`` must carry ``patient_id``, ``win_start`` and ``win_end`` (day numbers).
    Returns one row per patient with, for each class ``g``:

      ``nfills_{g}``    distinct fill-days — full coverage, an intensity/persistence measure
      ``dose_z_{g}``    mean standardized dose across that patient's parseable fills
      ``hasdose_{g}``   whether any fill had a usable strength (the analysis subset flag)

    ``oral_only`` restricts to oral products, which is what makes the exposure "chronic
    outpatient therapy": injectable rows are inpatient administrations. It matters enormously
    for some classes — glycopeptides are 10.9% oral and aminoglycosides 2.0%, which is exactly
    why those classes had no positivity overlap as chronic exposures.
    """
    m = meds.merge(windows, on="patient_id", how="inner")
    m = m[(m["day"] >= m["win_start"]) & (m["day"] < m["win_end"])]
    if oral_only and "route" in m.columns:
        m = m[m["route"].astype(str).str.strip().str.lower() == "oral product"]
    if m.empty:
        return pd.DataFrame({"patient_id": windows["patient_id"]})

    m = add_strength_columns(m)
    # Concentrations are not per-dose amounts; keep them out of the mg feature.
    m.loc[m["is_concentration"], "strength_mg"] = np.nan
    m["dose_z"] = standardize_within_ingredient(m, min_per_ingredient)

    m = assign_groups(m, code_to_groups)

    fills = m.groupby(["patient_id", "group"])["day"].nunique().unstack(fill_value=0)
    dose = m.groupby(["patient_id", "group"])["dose_z"].mean().unstack()

    out = pd.DataFrame({"patient_id": windows["patient_id"].values})
    for g in groups:
        n = out["patient_id"].map(fills[g]) if g in fills.columns else np.nan
        z = out["patient_id"].map(dose[g]) if g in dose.columns else np.nan
        out[f"nfills_{g}"] = pd.Series(n).fillna(0).astype(int)
        out[f"dose_z_{g}"] = pd.Series(z, dtype=float)
        out[f"hasdose_{g}"] = out[f"dose_z_{g}"].notna().astype(int)
    return out


# ---------------------------------------------------------------------------------------------
# Clinical dose categories
# ---------------------------------------------------------------------------------------------
# Statin intensity (2013/2018 ACC/AHA cholesterol guidelines) by RxNorm ingredient and tablet
# strength. Statins are taken once a day, so a tablet's strength is its daily dose; that is what
# makes this one class's categories recoverable without frequency or days-supply. Each entry is
# (lowest mg, category), checked from the top. Simvastatin 80 mg and lovastatin 80 mg stay
# moderate (their LDL lowering is below the 50% that defines high intensity); twice-daily
# fluvastatin 40 mg cannot be told from once-daily, so 20-40 mg is low and only 80 mg (XL) is
# moderate. Cerivastatin (withdrawn 2001) has no category.
STATIN_INTENSITY = {
    "83367": [(40, "high"), (10, "moderate"), (0, "low")],      # atorvastatin 40-80 / 10-20
    "301542": [(20, "high"), (5, "moderate"), (0, "low")],      # rosuvastatin 20-40 / 5-10
    "36567": [(20, "moderate"), (0, "low")],                    # simvastatin 20-80 / 10
    "42463": [(40, "moderate"), (0, "low")],                    # pravastatin 40-80 / 10-20
    "6472": [(40, "moderate"), (0, "low")],                     # lovastatin 40-80 / 10-20
    "41127": [(80, "moderate"), (0, "low")],                    # fluvastatin XL 80 / 20-40
    "861634": [(2, "moderate"), (0, "low")],                    # pitavastatin 2-4 / 1
}
INTENSITY_CODES = {"low": 0, "moderate": 1, "high": 2}


def statin_category(code: str, mg: float) -> str | None:
    rules = STATIN_INTENSITY.get(str(code))
    if rules is None or mg is None or not np.isfinite(mg) or mg <= 0:
        return None
    return next(cat for lo, cat in rules if mg >= lo)


def statin_intensity(meds: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Each patient's statin intensity at index: the category of the most recent oral statin fill
    with a tablet strength inside the window (the highest category if that day has several).

    ``meds`` carries patient_id, code, day, strength and route; ``windows`` patient_id,
    win_start and win_end (day numbers, end exclusive, as build_dose_features uses them). Returns
    patient_id and ``intensity_STATIN`` (0 low, 1 moderate, 2 high), only for patients with one.
    """
    m = meds[meds["code"].astype(str).isin(STATIN_INTENSITY)].merge(windows, on="patient_id", how="inner")
    m = m[(m["day"] >= m["win_start"]) & (m["day"] < m["win_end"])]
    if "route" in m.columns:
        m = m[m["route"].astype(str).str.strip().str.lower() == "oral product"]
    m = add_strength_columns(m)
    m = m[m["strength_mg"].notna() & ~m["is_concentration"].astype(bool)]
    if m.empty:
        return pd.DataFrame({"patient_id": pd.Series([], dtype=str), "intensity_STATIN": pd.Series([], dtype=float)})
    cat = [statin_category(c, mg) for c, mg in zip(m["code"].astype(str), m["strength_mg"])]
    m = m.assign(intensity=pd.Series(cat, index=m.index).map(INTENSITY_CODES))
    m = m[m["intensity"].notna()]
    last = m.groupby("patient_id")["day"].transform("max")
    out = m[m["day"] == last].groupby("patient_id")["intensity"].max().rename("intensity_STATIN")
    return out.astype(float).reset_index()
