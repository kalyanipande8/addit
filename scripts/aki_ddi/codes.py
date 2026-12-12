"""Diagnosis / procedure code sets for the AKI drug-drug-interaction study.

Exposure = AKI patients; outcomes = kidney failure (KRT/ESRD) and major adverse
cardiovascular events. Codes are matched by prefix against the ICD-9-CM / ICD-10-CM /
CPT ``code`` column of the TriNetX extract, so ``N17`` matches N17.0 ... N17.9.
"""
from __future__ import annotations

# --- cohort entry: acute kidney injury -------------------------------------------------
AKI_PREFIXES = (
    "N17",       # ICD-10 acute kidney failure (N17.0 ATN, N17.1 cortical necrosis, N17.9 unspec)
    "584",       # ICD-9  acute kidney failure (584.5-584.9)
)

# --- outcome 1: kidney failure (ESRD / chronic kidney replacement therapy) -------------
# Split by source file: purely numeric ICD-9 prefixes such as "585" would also match
# unrelated CPT codes, so diagnosis codes are only ever matched against diagnosis.csv and
# CPT codes only against procedure.csv.
KIDNEY_FAILURE_DX_PREFIXES = (
    # ICD-10
    "N18.6", "N186",   # end stage renal disease
    "Z99.2", "Z992",   # dependence on renal dialysis
    "Z49",             # encounter for care involving renal dialysis
    "I12.0", "I120",   # hypertensive CKD with stage-5 CKD / ESRD
    "I13.11", "I1311",
    "I13.2", "I132",
    "I95.3", "I953",   # hemodialysis hypotension
    "T82.4",           # complication of vascular dialysis catheter
    "Y84.1",           # kidney dialysis as cause of abnormal reaction
    # ICD-9
    "585.6", "5856",
    "V45.11", "V4511",
    "V56",             # encounter for dialysis / dialysis catheter care (ICD-9 only, below)
)
# ICD-9 V-codes whose letters and digits are also an ICD-10 code (V56.x is a transport accident in
# ICD-10): matched only when the code is at most 5 characters long, as an ICD-9 code is; ICD-10
# V56 codes have 7 (V560XXA).
ICD9_ONLY_PREFIXES = ("V56",)
KIDNEY_FAILURE_PX_PREFIXES = (
    # CPT / HCPCS — dialysis delivery and permanent access creation
    "90935", "90937", "90940", "90945", "90947", "90960", "90961", "90962",
    "90965", "90966", "90970", "90989", "90993", "90997", "90999",
    "36800", "36810", "36815", "36818", "36819", "36820", "36821", "36825",
    "36830", "36831", "36832", "36833",
    # Inpatient dialysis coded only in ICD-10-PCS (5A1D: haemodialysis/CRRT; 3E1M39Z:
    # peritoneal dialysis) or ICD-9-CM procedures (39.95 haemodialysis, 54.98 peritoneal
    # dialysis); added 2026-11-27.
    "5A1D", "3E1M39Z", "39.95", "3995", "54.98", "5498",
)
KIDNEY_FAILURE_PREFIXES = KIDNEY_FAILURE_DX_PREFIXES + KIDNEY_FAILURE_PX_PREFIXES

# --- outcome 2: major adverse cardiovascular events ------------------------------------
# Reported as a composite plus its components, since DDI effects can differ by component.
CVD_COMPONENT_PREFIXES = {
    "MI": (
        "I21", "I22", "I23",          # acute / subsequent MI and complications
        "410",                         # ICD-9 acute MI
    ),
    "STROKE": (
        "I63", "I64", "I61", "I60",   # ischemic, unspecified, intracerebral, subarachnoid
        "434", "436", "431", "430",
    ),
    "HEART_FAILURE": (
        "I50",
        "428",
    ),
    "UNSTABLE_ANGINA": (
        "I20.0", "I200",
        "411.1", "4111",
    ),
    "CARDIAC_ARREST": (
        "I46",
        "427.5", "4275",
    ),
}
CVD_PREFIXES = tuple(p for prefixes in CVD_COMPONENT_PREFIXES.values() for p in prefixes)

# Primary cardiovascular outcome: **acute** events only. Heart failure is deliberately left
# out of the composite. I50 is a chronic condition that gets re-coded at essentially every
# encounter, so a "new" HF code after the blanking window is usually just continued coding of
# known disease rather than an incident event: 31.7% of this cohort has HF before day 90, and
# including it makes 21% of all patients look like they had an event, with HF contributing
# 5,512 of 7,094 composite events. Heart failure is reported as its own outcome instead.
CVD_ACUTE_COMPONENTS = ("MI", "STROKE", "UNSTABLE_ANGINA", "CARDIAC_ARREST")
MACE_PREFIXES = tuple(p for k in CVD_ACUTE_COMPONENTS for p in CVD_COMPONENT_PREFIXES[k])

# --- baseline comorbidities used as confounders ----------------------------------------
COMORBIDITY_PREFIXES = {
    "ckd":           ("N18", "585"),
    "diabetes":      ("E10", "E11", "E13", "250"),
    "hypertension":  ("I10", "I11", "I12", "I13", "I15", "401", "402", "403", "404", "405"),
    "heart_failure": ("I50", "428"),
    "ihd":           ("I20", "I21", "I22", "I23", "I24", "I25", "410", "411", "412", "413", "414"),
    "afib":          ("I48", "427.3", "4273"),
    # ICD-9 cirrhosis only (571.2 alcoholic, 571.5 without alcohol, 571.6 biliary), matching
    # K70.3 and K74; plain "571" also took fatty liver and hepatitis (fixed 2026-11-27).
    "cirrhosis":     ("K70.3", "K703", "K74", "571.2", "5712", "571.5", "5715", "571.6", "5716"),
    "sepsis":        ("A40", "A41", "R65.2", "R652", "038", "995.91", "995.92"),
    "cancer":        ("C", "140", "141", "142", "143", "144", "145", "146", "147", "148", "149",
                      "150", "151", "152", "153", "154", "155", "156", "157", "158", "159",
                      "160", "161", "162", "163", "164", "165", "170", "171", "172", "174",
                      "175", "176", "179", "180", "181", "182", "183", "184", "185", "186",
                      "187", "188", "189", "190", "191", "192", "193", "194", "195",
                      # secondary and unspecified sites, lymphoid and haematopoietic, malignant
                      # neuroendocrine (added 2026-11-27 to match ICD-10 C77-C96)
                      "196", "197", "198", "199", "200", "201", "202", "203", "204", "205",
                      "206", "207", "208", "209.0", "2090", "209.1", "2091", "209.2", "2092",
                      "209.3", "2093"),
    # J43 emphysema, ICD-9 491.2 obstructive chronic bronchitis and 492 emphysema added 2026-11-27.
    "copd":          ("J43", "J44", "491.2", "4912", "492", "496"),
    "obesity":       ("E66", "278.0", "2780"),
    "shock":         ("R57", "785.5", "7855"),
    "anemia":        ("D50", "D51", "D52", "D53", "D62", "D63", "D64", "280", "281", "285"),
}

# Codes a comorbidity's prefixes would take but should not: non-melanoma skin cancer (C44; its
# ICD-9 173 was never listed) is not "cancer" for the nephrotoxic-chemotherapy population or as a
# confounder (decided 2026-11-27).
COMORBIDITY_EXCLUDE = {"cancer": ("C44",)}

# LOINC codes for the baseline lab panel (renal function + electrolytes).
LAB_CODES = {
    "2160-0": "Creatinine",
    "38483-4": "Creatinine",
    "3094-0": "BUN",
    "2823-3": "Potassium",
    "2951-2": "Sodium",
    "1751-7": "Albumin",
    "718-7": "Hemoglobin",
    "33914-3": "eGFR",
    "48642-3": "eGFR",
    "48643-1": "eGFR",
    "50044-7": "eGFR",
    "98979-8": "eGFR",
}

# Negative-control outcomes: conditions none of the studied drug classes plausibly causes or
# prevents, but which get recorded more often in patients who see clinicians more. An apparent
# drug "effect" on them therefore measures residual confounding by health-seeking and
# monitoring — the bias suspected behind the protective-looking NSAID, statin and PPI estimates
# and the harmful-looking CCB and beta-blocker ones. These three are standard negative controls
# in large-scale observational studies; ICD-9 counterparts cover pre-2015 history. They are
# deliberately NOT in ALL_EVENT_PREFIXES: the main extraction is unchanged, and they are pulled
# by their own job (extract_raw_subsets.py --only negative_controls).
NEGATIVE_CONTROL_PREFIXES = {
    "nc_seborrheic_keratosis": ("L82", "702.1"),
    "nc_ingrown_nail": ("L60.0", "703.0"),
    "nc_lipoma": ("D17", "214"),
}

# Common negative controls, chosen on 2026-11-25 before any estimate on them existed. The three
# above occur in about 1% of patients, renal non-recovery in about a quarter, so they cannot
# tell whether the bias left after adjustment is a fixed number of percentage points or a fixed
# share of the baseline risk. These are commoner conditions chosen on the same grounds: no
# studied class is known to cause or prevent them, and they are recorded when a clinician
# happens to look (eye, ear and foot care). NC_ANY, their union with the three above, is the
# commonest of all. Left out on purpose: actinic keratosis and benign skin neoplasms (thiazide
# photosensitivity, skin-cancer checks in thiazide users), hearing loss (loop diuretics), gout
# and osteoporosis (diuretics, PPIs), vitamin B12 and D deficiency (PPIs; the kidney-disease
# work-up), osteoarthritis and back pain (NSAID indications), colon polyps (NSAIDs), dry eye
# and glaucoma (diuretics, beta-blockers), and vaccination or screening encounters, which recur
# and so have no first occurrence. Labelled exactly as the three above (first code in days
# 90-820, anyone coded earlier excluded), by their own job (--only negative_controls_common)
# into their own file, so nothing the primary analysis reads changes.
NEGATIVE_CONTROL_COMMON_PREFIXES = {
    "nc_cataract": ("H25", "H26.9", "366.1", "366.9"),   # age-related / unspecified cataract
    "nc_cerumen": ("H61.2", "380.4"),                     # impacted cerumen
    "nc_refraction": ("H52", "367"),                      # refraction and accommodation, presbyopia
    "nc_foot_tinea": ("B35.1", "B35.3", "110.1", "110.4"),  # tinea of the nail and foot
    "nc_corns_callus": ("L84", "700"),                    # corns and callosities
}
NC_ANY = "nc_any"

# All diagnosis/procedure prefixes we need to keep from the raw scan.
ALL_EVENT_PREFIXES = tuple(sorted(set(
    AKI_PREFIXES + KIDNEY_FAILURE_PREFIXES + CVD_PREFIXES
    + tuple(p for ps in COMORBIDITY_PREFIXES.values() for p in ps)
)))


def normalize(code: str) -> str:
    """Strip the dot so that 'N17.0' and 'N170' both match the prefix 'N17'."""
    return str(code).replace(".", "").strip().upper()


def _normalized_prefixes(prefixes) -> tuple[str, ...]:
    return tuple(sorted({normalize(p) for p in prefixes}))


AKI_NORM = _normalized_prefixes(AKI_PREFIXES)
KIDNEY_FAILURE_DX_NORM = _normalized_prefixes(KIDNEY_FAILURE_DX_PREFIXES)
KIDNEY_FAILURE_PX_NORM = _normalized_prefixes(KIDNEY_FAILURE_PX_PREFIXES)
KIDNEY_FAILURE_NORM = _normalized_prefixes(KIDNEY_FAILURE_PREFIXES)
CVD_NORM = _normalized_prefixes(CVD_PREFIXES)
MACE_NORM = _normalized_prefixes(MACE_PREFIXES)
CVD_COMPONENT_NORM = {k: _normalized_prefixes(v) for k, v in CVD_COMPONENT_PREFIXES.items()}
COMORBIDITY_NORM = {k: _normalized_prefixes(v) for k, v in COMORBIDITY_PREFIXES.items()}
COMORBIDITY_EXCLUDE_NORM = {k: _normalized_prefixes(v) for k, v in COMORBIDITY_EXCLUDE.items()}
ICD9_ONLY_NORM = _normalized_prefixes(ICD9_ONLY_PREFIXES)
NEGATIVE_CONTROL_NORM = {k: _normalized_prefixes(v) for k, v in NEGATIVE_CONTROL_PREFIXES.items()}
NEGATIVE_CONTROL_ALL_NORM = tuple(sorted({p for v in NEGATIVE_CONTROL_NORM.values() for p in v}))
NEGATIVE_CONTROL_COMMON_NORM = {k: _normalized_prefixes(v) for k, v in NEGATIVE_CONTROL_COMMON_PREFIXES.items()}
NEGATIVE_CONTROL_COMMON_NORM[NC_ANY] = tuple(sorted(
    {p for d in (NEGATIVE_CONTROL_NORM, NEGATIVE_CONTROL_COMMON_NORM) for v in d.values() for p in v}))
ALL_EVENT_NORM = _normalized_prefixes(ALL_EVENT_PREFIXES)


def matches(code_series, prefixes) -> "pd.Series":  # noqa: F821
    """Vectorized prefix match on an already-normalized code Series."""
    return code_series.str.startswith(tuple(prefixes))
