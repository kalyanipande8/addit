"""Extract full code histories for the cohort, as input to the bibm_new transformer.

    python scripts/aki_ddi/extract_sequences.py                 # all three modalities
    python scripts/aki_ddi/extract_sequences.py --only seq_med  # one at a time
    python scripts/aki_ddi/extract_sequences.py --status

The causal pipeline's cache keeps only the diagnosis codes it needs (AKI, kidney failure, CVD,
comorbidities). The transformer instead reads a patient's whole record, so this is a second
pass over the raw files that keeps EVERY diagnosis, procedure and medication-ingredient code
for cohort patients — but only codes dated on or before that patient's index (AKI) day.

Why stop at the index day: the transformer's representation becomes the causal adjustment
set, and exposure is chronic use in the year before the AKI. A code recorded after day 0 can
be a consequence of the drugs (a side effect, a dialysis procedure, recovery-related care), so
letting it into the representation would adjust away part of the effect being estimated. The
same rule now governs the engineered covariates in build_aki_cohort.py.

Rows are stored compactly — patient as an int32 index into the cohort's row order, date as
int16 days relative to the index day (<= 0) — and exact duplicates (same code, same day) are
dropped. Requires the cohort parquet to exist, because the index days come from it.
Resumable, like extract_raw_subsets.py: re-running continues from the last saved offset.

``seq_med_dose`` (opt-in, --only seq_med_dose) is the medication history again, with each
token's recorded strength for build_sequences.py --dose: one row per patient, code and day in
each chunk, exactly the rows ``seq_med`` keeps, with ``log_mg`` (mean log mg of that day's
records of the code with a mass strength; concentrations and other units are no dose) and the
first ``route``. Because the rows are the same, the dose-weighted sequences carry the same
tokens as the unweighted ones and differ only in the weights.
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
from dose_features import parse_strength  # noqa: E402
from extract_raw_subsets import DEFAULT_CACHE, DEFAULT_RAW, ResumableScan, _log, _to_day  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

# job -> (raw file, date column, cache subdirectory)
JOBS = {
    "seq_dx": ("diagnosis.csv", "date", "seq_dx"),
    "seq_px": ("procedure.csv", "date", "seq_px"),
    "seq_med": ("medication_ingredient.csv", "start_date", "seq_med"),
    "seq_med_dose": ("medication_ingredient.csv", "start_date", "seq_med_dose"),
}
DEFAULT_JOBS = ["seq_dx", "seq_px", "seq_med"]
INT16_MIN = -32768


def cohort_fingerprint(patient_ids) -> str:
    """Hash of the cohort's patient order. Rows are stored by position in that order, so a
    rebuilt cohort that reorders patients would silently attach every sequence to the wrong
    person; build_sequences.py refuses to proceed unless the fingerprints match."""
    import hashlib
    h = hashlib.sha256()
    for p in patient_ids:
        h.update(str(p).encode())
        h.update(b"\0")
    return h.hexdigest()


def load_index(cohort_path: Path) -> tuple[pd.Index, np.ndarray]:
    """The cohort's patient order and each patient's index day, aligned by position."""
    c = pd.read_parquet(cohort_path, columns=["patient_id", "index_day"])
    return pd.Index(c["patient_id"].astype(str)), c["index_day"].to_numpy(dtype=np.int64)


def extract(job: str, raw_dir: Path, cache: Path, pid_index: pd.Index, index_day: np.ndarray,
            force: bool) -> None:
    fname, date_col, sub = JOBS[job]
    path = raw_dir / fname
    if not path.exists():
        _log(f"  WARNING: {path} missing, skipping")
        return
    scan = ResumableScan(path, cache / sub, force)
    fp_file = cache / sub / "cohort_fingerprint.txt"
    fp = cohort_fingerprint(pid_index)
    if fp_file.exists() and fp_file.read_text().strip() != fp:
        raise SystemExit(f"{cache / sub} was extracted against a different cohort order — "
                         "rerun with --force")
    fp_file.write_text(fp + "\n")
    if scan.complete:
        _log(f"  {sub}: already complete, skipping (use --force to redo)")
        return

    dose = job == "seq_med_dose"
    if dose and not {"strength", "route"} <= set(pd.read_csv(path, nrows=0).columns):
        raise SystemExit(f"{path} has no strength and route columns; seq_med_dose needs both")
    log_mg: dict[str, float] = {}             # parsed once per distinct strength text

    def handle(chunk: pd.DataFrame) -> None:
        if "code" not in chunk.columns or date_col not in chunk.columns:
            return
        pidx = pid_index.get_indexer(chunk["patient_id"].astype(str))
        inc = pidx >= 0
        if not inc.any():
            return
        day = _to_day(chunk.loc[inc, date_col]).to_numpy(dtype="float64", na_value=np.nan)
        pidx = pidx[inc]
        ok = ~np.isnan(day)
        rel = day[ok] - index_day[pidx[ok]]
        hist = rel <= 0                      # on or before the AKI only
        if not hist.any():
            return
        code = chunk.loc[inc, "code"].fillna("").astype(str).str.strip().to_numpy()[ok][hist]
        out = pd.DataFrame({
            "pidx": pidx[ok][hist].astype(np.int32),
            "code": code,
            "rel": np.maximum(rel[hist], INT16_MIN).astype(np.int16),
        })
        if not dose:
            out = out[out["code"] != ""].drop_duplicates()
            scan.add(out)
            return
        strength = chunk.loc[inc, "strength"].fillna("").astype(str).to_numpy()[ok][hist]
        for t in set(strength) - log_mg.keys():
            mg, conc = parse_strength(t)
            log_mg[t] = float(np.log(mg)) if mg and not conc else np.nan
        out["log_mg"] = np.array([log_mg[t] for t in strength], dtype=np.float32)
        out["route"] = chunk.loc[inc, "route"].fillna("").astype(str).str.strip().str[:40].to_numpy()[ok][hist]
        out = out[out["code"] != ""]
        # one row per (patient, code, day), in first-appearance order: the rows seq_med keeps
        out = (out.groupby(["pidx", "code", "rel"], sort=False)
               .agg(log_mg=("log_mg", "mean"), route=("route", "first")).reset_index())
        scan.add(out)

    _log(f"  scanning {fname} ({scan.size / 1e9:.1f} GB): all codes, cohort patients, day <= index")
    scan.run(handle)


def show_status(cache: Path, raw_dir: Path) -> None:
    print(f"{'job':10s} {'state':12s} {'progress':>10s} {'rows kept':>16s}")
    print("-" * 52)
    for job, (fname, _, sub) in JOBS.items():
        d = cache / sub
        if not d.exists():
            print(f"{job:10s} {'not started':12s} {'-':>10s} {'-':>16s}")
        elif (d / "_DONE").exists():
            print(f"{job:10s} {'DONE':12s} {'100%':>10s} {int((d / '_DONE').read_text()):>16,d}")
        else:
            st = json.loads((d / "progress.json").read_text()) if (d / "progress.json").exists() else {}
            size = (raw_dir / fname).stat().st_size if (raw_dir / fname).exists() else 0
            pct = f"{100 * st.get('offset', 0) / size:.1f}%" if size else "?"
            print(f"{job:10s} {'in progress':12s} {pct:>10s} {st.get('kept', 0):>16,d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--only", nargs="*", choices=list(JOBS), default=DEFAULT_JOBS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    if args.status:
        show_status(args.cache, args.raw_dir)
        return
    if not args.cohort.exists():
        raise SystemExit(f"{args.cohort} not found — build the cohort first (02_cohort.slurm)")

    pid_index, index_day = load_index(args.cohort)
    _log(f"cohort: {len(pid_index):,} patients from {args.cohort}")
    for job in args.only:
        t0 = time.time()
        _log(f"JOB {job}")
        extract(job, args.raw_dir, args.cache, pid_index, index_day, args.force)
        _log(f"JOB {job} finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
