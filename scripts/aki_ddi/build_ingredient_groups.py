"""Build RxNorm-ingredient drug-class groups for the AKI DDI study.

The TriNetX ``standardized_terminology.csv`` carries an ATC hierarchy ``path`` for every
RxNorm ingredient (e.g. ``0/M/M01/M01A/M01AE/5640`` for ibuprofen). Defining exposure
groups by ATC class is far more robust than the brand/NDC lists used by the earlier
``relevant_drug_codes.json``, which is why that analysis ended up with n_pair in the
single digits.

Output: ``aki_ddi_ingredient_groups.json`` mapping group -> {"atc": [...], "codes": [...],
"ingredients": {code: name}}.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_RAW = Path(os.environ.get("AKI_DDI_RAW", ROOT / "dataset_te/dataset_treatment_effect"))
DEFAULT_TERMINOLOGY = _RAW / "standardized_terminology.csv"
# Groups are derived from the codes actually present in a given dataset, so this must be
# rebuilt per dataset rather than carried over — the ATC paths are stable but which
# ingredients appear is not.
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

# ATC class prefixes per exposure group. A prefix matches an ingredient when it appears as a
# full segment of the ingredient's ATC path, so "C03C" matches ".../C03/C03C/4603" but not
# some unrelated code that merely starts with those letters.
GROUP_ATC = {
    # --- the classic nephrotoxic / hemodynamic AKI triad ---
    # Aspirin is not an NSAID exposure here: in this population it is low-dose antiplatelet
    # therapy. (The "N02BA01" listed until 2026-11-26 never matched, because paths end in the
    # RxNorm code, not the 7-character ATC code, so aspirin was always out.)
    "NSAID":            ["M01A", "M02AA"],              # non-steroidal anti-inflammatories
    "ACEI":             ["C09A", "C09B"],               # ACE inhibitors (+ combinations)
    "ARB":              ["C09C", "C09D"],               # angiotensin-receptor blockers
    "LOOP_DIURETIC":    ["C03C", "C03EB"],
    # Thiazides and the thiazide-like diuretics (C03BA: chlorthalidone, indapamide, metolazone),
    # which are prescribed and act as thiazides. C03BA was missing until 2026-11-26.
    "THIAZIDE":         ["C03A", "C03BA", "C03EA"],
    "K_SPARING":        ["C03D"],
    # --- renal / cardiometabolic agents of interest ---
    "SGLT2":            ["A10BK"],
    "GLP1_RA":          ["A10BJ"],
    "METFORMIN":        ["A10BA"],
    "STATIN":           ["C10AA"],
    "BETA_BLOCKER":     ["C07"],
    "CCB":              ["C08"],
    "MRA":              ["C03DA"],                      # spironolactone / eplerenone
    # --- drug-induced nephrotoxicity ---
    "AMINOGLYCOSIDE":   ["J01G"],
    "GLYCOPEPTIDE":     ["J01XA"],                      # vancomycin
    "PPI":              ["A02BC"],
    "CALCINEURIN_INH":  ["L04AD"],                      # tacrolimus / cyclosporine
    "PLATINUM_CHEMO":   ["L01XA"],
    "ANTIVIRAL_NEPHRO": ["J05AB"],                      # acyclovir / valacyclovir / tenofovir-adj
}

# Ingredients pulled in by a combination-product ATC path but which, on their own, are not the
# exposure we mean (e.g. the potassium in a furosemide/K combination is also plain KCl supplement).
# THIAZIDE's potassium (from the thiazide/K combinations) made 15.6% of "thiazide users" potassium
# users only, and glucosamine and chondroitin (ATC M01AX) are supplements, not NSAIDs; both were
# excluded on 2026-11-26.
GROUP_NAME_EXCLUDE = {
    "LOOP_DIURETIC": ["potassium"],
    "THIAZIDE": ["potassium"],
    "NSAID": ["glucosamine", "chondroitin sulfates", "chondroitin"],
}

# Ingredients that belong to a group on clinical grounds but whose ATC path is missing or
# sits outside the class above. Matched case-insensitively on the exact ingredient name.
GROUP_NAME_EXTRAS = {
    "NSAID": ["ketorolac", "indomethacin", "diclofenac", "celecoxib", "meloxicam", "naproxen"],
    "THIAZIDE": ["chlorthalidone", "indapamide", "metolazone"],
    # Current RxNorm files tenofovir products under the salt forms (ATC J05AF), so the plain name
    # alone missed them (added 2026-11-27).
    "ANTIVIRAL_NEPHRO": ["acyclovir", "valacyclovir", "tenofovir", "tenofovir disoproxil",
                         "tenofovir alafenamide", "cidofovir", "foscarnet"],
    # Tirzepatide (GIP/GLP-1 agonist, ATC A10BX16, marketed 2022), added 2026-11-27.
    "GLP1_RA": ["tirzepatide"],
    "GLYCOPEPTIDE": ["vancomycin"],
    "CALCINEURIN_INH": ["tacrolimus", "cyclosporine"],
    # "Nephrotoxic chemotherapy" in the paper: the platinum agents plus ifosfamide. Methotrexate
    # was removed on 2026-11-27: most of its use is low-dose therapy for rheumatoid arthritis and
    # psoriasis, not nephrotoxic chemotherapy.
    "PLATINUM_CHEMO": ["cisplatin", "carboplatin", "oxaliplatin", "ifosfamide"],
}

# Ingredients that are not the exposure but give it away because they are given with it:
# hidden from the transformer's sequences whenever the class is a target (``hide_codes``), never
# counted as exposure (added 2026-11-27, after a review found the leak).
GROUP_HIDE = {
    "PLATINUM_CHEMO": ["mesna", "leucovorin", "levoleucovorin", "amifostine", "aprepitant",
                       "fosaprepitant", "palonosetron"],
    "ANTIVIRAL_NEPHRO": ["emtricitabine"],
    "NSAID": ["misoprostol"],
    "LOOP_DIURETIC": ["potassium", "potassium chloride"],
    "THIAZIDE": ["potassium", "potassium chloride"],
}

# Composite groups assembled from the primitive ones above. RAAS blockade is the standard
# single exposure in the AKI literature (ACEi and ARBs share the hemodynamic mechanism), and
# DIURETIC pools loop, thiazide and potassium-sparing diuretics (the last including the MRAs) for
# the "triple whammy" analysis.
COMPOSITE_GROUPS = {
    "RAAS": ["ACEI", "ARB"],
    "DIURETIC": ["LOOP_DIURETIC", "THIAZIDE", "K_SPARING"],
    "NEPHROTOXIC_ABX": ["AMINOGLYCOSIDE", "GLYCOPEPTIDE"],
}


def _path_segments(path: str) -> set[str]:
    return {seg for seg in str(path).split("/") if seg}


def build(terminology_path: Path) -> dict:
    term = pd.read_csv(terminology_path, dtype=str, usecols=["code_system", "code", "code_description", "path"])
    rx = term[term["code_system"] == "RxNorm"].dropna(subset=["code"])
    print(f"Loaded {len(rx)} RxNorm ingredient rows ({rx['code'].nunique()} unique codes)")

    # code -> name (first non-null description wins; they are consistent across ATC paths)
    code_name = rx.dropna(subset=["code_description"]).groupby("code")["code_description"].first().to_dict()

    # code -> union of ATC segments across all of its paths
    code_segments: dict[str, set[str]] = defaultdict(set)
    for code, path in zip(rx["code"], rx["path"].fillna("")):
        code_segments[code] |= _path_segments(path)

    name_to_codes: dict[str, set[str]] = defaultdict(set)
    for code, name in code_name.items():
        name_to_codes[str(name).strip().lower()].add(code)

    groups: dict[str, dict] = {}
    for group, atc_prefixes in GROUP_ATC.items():
        codes: set[str] = set()
        for code, segs in code_segments.items():
            if segs & set(atc_prefixes):
                codes.add(code)
        for extra in GROUP_NAME_EXTRAS.get(group, []):
            codes |= name_to_codes.get(extra.lower(), set())
        for drop in GROUP_NAME_EXCLUDE.get(group, []):
            codes -= name_to_codes.get(drop.lower(), set())
        hide: set[str] = set()
        for name in GROUP_HIDE.get(group, []):
            hide |= name_to_codes.get(name.lower(), set())
        hide -= codes
        groups[group] = {
            "atc": atc_prefixes,
            "codes": sorted(codes),
            "ingredients": {c: code_name.get(c, "") for c in sorted(codes)},
            "hide_codes": sorted(hide),
            "hide_ingredients": {c: code_name.get(c, "") for c in sorted(hide)},
        }

    for group, members in COMPOSITE_GROUPS.items():
        codes = set()
        hide = set()
        atc = []
        for m in members:
            codes |= set(groups[m]["codes"])
            hide |= set(groups[m]["hide_codes"])
            atc += groups[m]["atc"]
        hide -= codes
        groups[group] = {
            "atc": atc,
            "composed_of": members,
            "codes": sorted(codes),
            "ingredients": {c: code_name.get(c, "") for c in sorted(codes)},
            "hide_codes": sorted(hide),
            "hide_ingredients": {c: code_name.get(c, "") for c in sorted(hide)},
        }

    for group in sorted(groups):
        names = sorted({n for n in groups[group]["ingredients"].values() if n})
        print(f"  {group:24s} {len(groups[group]['codes']):4d} codes  e.g. {', '.join(names[:6])}")
    return groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--terminology", type=Path, default=DEFAULT_TERMINOLOGY)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    args = ap.parse_args()

    groups = build(args.terminology)
    args.out.write_text(json.dumps(groups, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
