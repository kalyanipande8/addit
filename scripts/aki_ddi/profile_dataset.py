"""Check a raw TriNetX dataset against what the pipeline assumes, before running anything.

    python scripts/aki_ddi/profile_dataset.py

Reads only the head of each file plus a sampled block from the middle, so it finishes in
seconds against a terabyte of CSV. Everything it checks is something that fails *silently*
rather than loudly:

  * **Column names.** The extractor asks for `patient_id`, `code`, `date`, `start_date`,
    `lab_result_num_val`, `year_of_birth`. A renamed column yields an empty cache, not an
    error, because the scan simply matches nothing.
  * **Date format.** Dates are parsed as `YYYYMMDD`. Any other layout becomes `NaT`, every
    row is dropped as undateable, and a three-hour scan reports "0 rows kept".
  * **Code formatting.** Diagnosis matching normalises by stripping dots, so `N17.9` and
    `N179` both match. If this dataset uses some third convention, AKI never matches and the
    cohort comes out empty.
  * **Date coverage.** The index window's upper bound exists so every patient has the full
    820-day outcome window inside the data. That bound is only correct for a dataset whose
    coverage actually extends far enough.
  * **AKI prevalence.** Tells us whether this really is an AKI-enriched cohort, which decides
    whether the sample is large enough to answer the three-drug question.

Prints a PASS/FAIL per check so problems surface here rather than after hours of compute.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codes as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = Path(os.environ.get("AKI_DDI_RAW", ROOT / "dataset_te/dataset_treatment_effect"))

# file -> columns the pipeline actually reads
REQUIRED = {
    "patient.csv": ["patient_id", "sex", "year_of_birth"],
    "diagnosis.csv": ["patient_id", "code", "date"],
    "procedure.csv": ["patient_id", "code", "date"],
    "medication_ingredient.csv": ["patient_id", "code", "start_date"],
    "lab_result.csv": ["patient_id", "code", "date", "lab_result_num_val"],
}

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def head(path: Path, n: int = 5000) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, nrows=n, on_bad_lines="skip")


def sample_middle(path: Path, n_bytes: int = 8_000_000) -> pd.DataFrame:
    """Read a block from the middle of a large file, so we don't only see the earliest rows.

    The first rows of an EHR export are often one patient or one year, which would make date
    coverage and code mixes look far narrower than they are.
    """
    size = path.stat().st_size
    if size < n_bytes * 3:
        return head(path)
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8", "replace")
        f.seek(size // 2)
        f.readline()                      # discard the partial line we landed in
        block = f.read(n_bytes).decode("utf-8", "replace")
    block = block[: block.rfind("\n") + 1]
    import io
    return pd.read_csv(io.StringIO(header + block), dtype=str, on_bad_lines="skip")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", type=Path, default=DEFAULT_RAW)
    args = ap.parse_args()
    raw = args.raw_dir

    print(f"dataset: {raw}\n")

    # ---------- what the provider says it is ----------
    print("=" * 70)
    print("PROVENANCE")
    print("=" * 70)
    for f in ("readme.txt", "dataset_details.csv", "cohort_details.csv", "manifest.csv"):
        p = raw / f
        if p.exists():
            print(f"\n--- {f} ---")
            print(p.read_text(errors="replace")[:1200].strip())

    # ---------- files and schemas ----------
    print("\n" + "=" * 70)
    print("FILES AND COLUMNS")
    print("=" * 70)
    for fname, needed in REQUIRED.items():
        p = raw / fname
        if not p.exists():
            check(f"{fname} present", False, "missing")
            continue
        df = head(p, 200)
        missing = [c for c in needed if c not in df.columns]
        check(f"{fname} columns", not missing,
              f"missing {missing}" if missing else f"{len(df.columns)} cols, has all required")
        if missing:
            print(f"         actual columns: {list(df.columns)}")

    # ---------- date format ----------
    print("\n" + "=" * 70)
    print("DATE FORMAT AND COVERAGE  (parsed as YYYYMMDD)")
    print("=" * 70)
    for fname, col in [("diagnosis.csv", "date"), ("medication_ingredient.csv", "start_date"),
                       ("lab_result.csv", "date"), ("procedure.csv", "date")]:
        p = raw / fname
        if not p.exists():
            continue
        df = sample_middle(p)
        if col not in df.columns:
            check(f"{fname} date", False, f"no column {col!r}")
            continue
        raw_vals = df[col].dropna().astype(str)
        parsed = pd.to_datetime(raw_vals, format="%Y%m%d", errors="coerce")
        frac = parsed.notna().mean() if len(parsed) else 0.0
        detail = (f"{100 * frac:.1f}% parse; "
                  f"{parsed.min().date() if frac else '?'} .. {parsed.max().date() if frac else '?'}"
                  f"  e.g. {raw_vals.iloc[0] if len(raw_vals) else 'n/a'}")
        check(f"{fname} dates", frac > 0.95, detail)

    # ---------- diagnosis code formatting + AKI prevalence ----------
    print("\n" + "=" * 70)
    print("DIAGNOSIS CODES AND AKI PREVALENCE")
    print("=" * 70)
    p = raw / "diagnosis.csv"
    if p.exists():
        df = sample_middle(p, 40_000_000)
        codes_raw = df["code"].dropna().astype(str)
        norm = codes_raw.str.upper().str.replace(".", "", regex=False).str.strip()
        has_dots = codes_raw.str.contains(r"\.", regex=True).mean()
        print(f"  sampled {len(df):,} diagnosis rows")
        print(f"  dotted format: {100 * has_dots:.0f}%  e.g. {codes_raw.iloc[0]!r}")
        aki = norm.str.startswith(C.AKI_NORM)
        kf = norm.str.startswith(C.KIDNEY_FAILURE_DX_NORM)
        check("AKI codes present", aki.any(),
              f"{aki.sum():,} of {len(norm):,} sampled rows ({100 * aki.mean():.2f}%)")
        print(f"  kidney-failure codes: {kf.sum():,} ({100 * kf.mean():.2f}%)")
        if aki.any():
            print("  AKI codes seen: "
                  + ", ".join(sorted(codes_raw[aki].unique())[:12]))
        print(f"  distinct patients in sample: {df['patient_id'].nunique():,}")

    # ---------- medication strength / route ----------
    print("\n" + "=" * 70)
    print("MEDICATION FIELDS")
    print("=" * 70)
    p = raw / "medication_ingredient.csv"
    if p.exists():
        df = sample_middle(p, 20_000_000)
        print(f"  sampled {len(df):,} rows; columns: {list(df.columns)}")
        for col in ("strength", "route"):
            if col in df.columns:
                known = df[col].fillna("").str.strip().str.lower().ne("unknown") & \
                        df[col].fillna("").str.strip().ne("")
                print(f"  {col}: {100 * known.mean():.1f}% populated; "
                      f"top = {df[col].value_counts().head(3).to_dict()}")

    # ---------- labs ----------
    print("\n" + "=" * 70)
    print("LAB CODES  (pipeline needs creatinine for KDIGO staging)")
    print("=" * 70)
    p = raw / "lab_result.csv"
    if p.exists():
        df = sample_middle(p, 20_000_000)
        if "code" in df.columns:
            hit = df["code"].isin(C.LAB_CODES)
            check("wanted LOINCs present", hit.any(),
                  f"{hit.sum():,} of {len(df):,} sampled ({100 * hit.mean():.2f}%)")
            if hit.any():
                found = df.loc[hit, "code"].map(C.LAB_CODES).value_counts()
                print(f"  analytes found: {found.to_dict()}")
            missing_analytes = set(C.LAB_CODES.values()) - set(
                df.loc[hit, "code"].map(C.LAB_CODES).unique())
            if missing_analytes:
                print(f"  NOT seen in this sample: {sorted(missing_analytes)}")

    # ---------- patient table ----------
    print("\n" + "=" * 70)
    print("PATIENT TABLE")
    print("=" * 70)
    p = raw / "patient.csv"
    if p.exists():
        df = pd.read_csv(p, dtype=str, nrows=200_000, on_bad_lines="skip")
        print(f"  columns: {list(df.columns)}")
        print(f"  sampled {len(df):,} patients")
        for col in ("sex", "year_of_birth", "death_date", "deceased"):
            if col in df.columns:
                nn = df[col].notna().mean()
                print(f"  {col}: {100 * nn:.1f}% populated, "
                      f"e.g. {df[col].dropna().iloc[0] if nn else 'n/a'}")
        death_cols = [c for c in df.columns if "death" in c.lower() or "decea" in c.lower()]
        check("death information present", bool(death_cols),
              f"{death_cols}" if death_cols else "none found — competing-risk analysis needs this")

    # ---------- verdict ----------
    print("\n" + "=" * 70)
    failed = [n for n, ok, _ in results if not ok]
    if failed:
        print(f"{len(failed)} CHECK(S) FAILED — fix before running the extraction:")
        for n in failed:
            print(f"  - {n}")
    else:
        print("ALL CHECKS PASSED — the dataset matches what the pipeline assumes.")
    print("=" * 70)


if __name__ == "__main__":
    main()
