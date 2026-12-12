"""Stream the raw TriNetX extract once and cache the slices the AKI DDI study needs.

The raw files live on the Google Drive mount, which reads at well under 1 MB/s, so scanning
all four large files takes hours and every downstream step is built against the small local
parquet caches produced here rather than re-reading the source.

Because a single job can run for hours, each one is **resumable at byte granularity**: the
file is read in fixed byte blocks (not via pandas' own iterator, whose read-ahead makes the
file position unknowable), and after every flushed part the byte offset is recorded in
``progress.json``. Re-running picks up from that offset instead of starting over.

    python scripts/aki_ddi/extract_raw_subsets.py                  # all jobs, cheapest first
    python scripts/aki_ddi/extract_raw_subsets.py --only diagnosis medications
    python scripts/aki_ddi/extract_raw_subsets.py --status         # what is done so far
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codes as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Environment variables let the same code run on the laptop and on the cluster without edits.
# On Clinwulf $HOME is only 50 GB, so AKI_DDI_CACHE must point at /vast/scratch or
# /vast/projects — see cluster/env.sh.
DEFAULT_RAW = Path(os.environ.get("AKI_DDI_RAW", ROOT / "dataset_te/dataset_treatment_effect"))
# Cache lives outside the Drive folder: these are large intermediates and must not sync.
DEFAULT_CACHE = Path(os.environ.get("AKI_DDI_CACHE", Path.home() / "aki_ddi_local"))

BLOCK_BYTES = 32 * 1024 * 1024   # bytes pulled from Drive per read
ROWS_PER_PART = 4_000_000        # flush a part once this many rows are buffered ...
SECONDS_PER_PART = 180           # ... or this long since the last flush, whichever comes first.
# The time-based trigger is what matters on the Drive mount: keep rates vary per file, so a
# row-count-only rule can go an hour between checkpoints on a slow, low-yield scan.


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _to_day(series: pd.Series) -> pd.Series:
    """YYYYMMDD strings -> days since epoch as int32 (compact and directly comparable)."""
    dt = pd.to_datetime(series, format="%Y%m%d", errors="coerce")
    return (dt - pd.Timestamp("1970-01-01")).dt.days.astype("Int32")


class ResumableScan:
    """Byte-offset-resumable line-block reader over one CSV on the slow mount."""

    def __init__(self, path: Path, out_dir: Path, force: bool):
        self.path = path
        self.out_dir = out_dir
        self.state_file = out_dir / "progress.json"
        self.done_file = out_dir / "_DONE"
        out_dir.mkdir(parents=True, exist_ok=True)

        if force:
            for f in out_dir.glob("part_*.parquet"):
                f.unlink()
            self.state_file.unlink(missing_ok=True)
            self.done_file.unlink(missing_ok=True)

        state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.offset = int(state.get("offset", 0))
        self.part = int(state.get("part", 0))
        self.kept = int(state.get("kept", 0))
        self.header = state.get("header")
        self.size = path.stat().st_size
        self._buf: list[pd.DataFrame] = []
        self._buf_rows = 0

    @property
    def complete(self) -> bool:
        return self.done_file.exists()

    def add(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        self._buf.append(df)
        self._buf_rows += len(df)
        self.kept += len(df)

    def _flush(self, offset: int) -> None:
        if self._buf:
            out = self.out_dir / f"part_{self.part:05d}.parquet"
            pd.concat(self._buf, ignore_index=True).to_parquet(out, index=False, compression="zstd")
            self._buf, self._buf_rows = [], 0
            self.part += 1
        self.state_file.write_text(json.dumps(
            {"offset": offset, "part": self.part, "kept": self.kept, "header": self.header}))

    def run(self, handle) -> None:
        """Read the file in blocks from the saved offset, calling ``handle(DataFrame)``."""
        t0 = time.time()
        last_flush = t0
        start_offset = self.offset
        with open(self.path, "rb") as f:
            if self.offset == 0:
                self.header = f.readline().decode("utf-8", "replace").rstrip("\n")
                self.offset = f.tell()
            else:
                _log(f"    resuming at byte {self.offset:,} of {self.size:,} "
                     f"({100 * self.offset / self.size:.1f}%)")
            f.seek(self.offset)

            remainder = b""
            while True:
                block = f.read(BLOCK_BYTES)
                if not block:
                    break
                data = remainder + block
                # Keep only whole lines; carry the trailing partial line to the next block.
                cut = data.rfind(b"\n")
                if cut == -1:
                    remainder = data
                    continue
                lines, remainder = data[:cut + 1], data[cut + 1:]
                text = self.header + "\n" + lines.decode("utf-8", "replace")
                try:
                    chunk = pd.read_csv(io.StringIO(text), dtype=str, on_bad_lines="skip",
                                        low_memory=False)
                except Exception as exc:  # a truncated block should never kill an hours-long job
                    _log(f"    WARNING: skipped an unparseable block ({exc})")
                    chunk = None
                if chunk is not None and not chunk.empty:
                    handle(chunk)

                consumed = f.tell() - len(remainder)
                if self._buf_rows >= ROWS_PER_PART or (time.time() - last_flush) >= SECONDS_PER_PART:
                    self._flush(consumed)
                    last_flush = time.time()
                    read_mb = (consumed - start_offset) / 1e6
                    rate = read_mb / max(time.time() - t0, 1e-9)
                    eta = (self.size - consumed) / 1e6 / max(rate, 1e-9) / 60
                    _log(f"    {100 * consumed / self.size:5.1f}%  kept {self.kept:,}  "
                         f"{rate:.2f} MB/s  ETA {eta:.0f} min")

            if remainder.strip():
                text = self.header + "\n" + remainder.decode("utf-8", "replace")
                try:
                    chunk = pd.read_csv(io.StringIO(text), dtype=str, on_bad_lines="skip")
                    if not chunk.empty:
                        handle(chunk)
                except Exception:
                    pass

        self._flush(self.size)
        self.done_file.write_text(f"{self.kept}\n")
        _log(f"  done: {self.kept:,} rows cached in {(time.time() - t0) / 60:.1f} min")


def _scan_codes(raw_dir: Path, cache: Path, force: bool, fname: str, out_name: str,
                date_col: str, source: str, prefixes=None, required: bool = False) -> None:
    """Keep diagnosis/procedure rows for codes that define entry, an outcome or a comorbidity
    (or, with ``prefixes``, for that code list instead)."""
    keep_prefixes = C.ALL_EVENT_NORM if prefixes is None else tuple(prefixes)
    path = raw_dir / fname
    if not path.exists():
        if required:
            raise SystemExit(f"{path} missing — unzip the raw extract first")
        _log(f"  WARNING: {path} missing, skipping")
        return
    scan = ResumableScan(path, cache / out_name, force)
    if scan.complete:
        _log(f"  {out_name}: already complete, skipping (use --force to redo)")
        return

    def handle(chunk: pd.DataFrame) -> None:
        if "code" not in chunk.columns or date_col not in chunk.columns:
            return
        code = chunk["code"].fillna("").str.replace(".", "", regex=False).str.strip().str.upper()
        keep = code.str.startswith(keep_prefixes)
        if not keep.any():
            return
        scan.add(pd.DataFrame({
            "patient_id": chunk.loc[keep, "patient_id"].values,
            "code": code[keep].values,
            "day": _to_day(chunk.loc[keep, date_col]).values,
            "source": source,
        }).dropna(subset=["day"]))

    _log(f"  scanning {fname} ({scan.size / 1e9:.1f} GB) for event codes ...")
    scan.run(handle)


def extract_diagnosis(raw_dir, cache, force):
    _scan_codes(raw_dir, cache, force, "diagnosis.csv", "events_dx", "date", "dx")


def extract_negative_controls(raw_dir, cache, force):
    """Diagnosis rows for the negative-control outcomes only (codes.NEGATIVE_CONTROL_PREFIXES)."""
    _scan_codes(raw_dir, cache, force, "diagnosis.csv", "events_nc", "date", "dx",
                prefixes=C.NEGATIVE_CONTROL_ALL_NORM, required=True)


def extract_negative_controls_common(raw_dir, cache, force):
    """Diagnosis rows for the common negative controls (codes.NEGATIVE_CONTROL_COMMON_PREFIXES)
    and, for their union, the three original ones, into a cache of their own."""
    _scan_codes(raw_dir, cache, force, "diagnosis.csv", "events_nc_common", "date", "dx",
                prefixes=C.NEGATIVE_CONTROL_COMMON_NORM[C.NC_ANY], required=True)


def extract_procedure(raw_dir, cache, force):
    _scan_codes(raw_dir, cache, force, "procedure.csv", "events_px", "date", "px")


def extract_medications(raw_dir: Path, cache: Path, force: bool, groups: dict) -> None:
    """medication_ingredient rows restricted to the RxNorm ingredient codes in our exposure
    groups. 70M raw rows collapse to a few million.

    ``strength`` and ``route`` are carried through for the dose-scale analysis. Strength is a
    free-text product strength ("10 MG", "0.2 MG/ML", or the literal "Unknown"); it is stored
    raw here and parsed downstream, so the parsing rules can change without a 20-minute
    re-scan. Route matters because the same ingredient means different things by route — an
    injectable given in hospital is not chronic outpatient therapy.
    """
    wanted = set()
    for g in groups.values():
        wanted |= set(g["codes"])

    path = raw_dir / "medication_ingredient.csv"
    scan = ResumableScan(path, cache / "medications", force)
    if scan.complete:
        _log("  medications: already complete, skipping (use --force to redo)")
        return

    def handle(chunk: pd.DataFrame) -> None:
        if "code" not in chunk.columns or "start_date" not in chunk.columns:
            return
        code = chunk["code"].fillna("").str.strip()
        keep = code.isin(wanted)
        if not keep.any():
            return
        out = {
            "patient_id": chunk.loc[keep, "patient_id"].values,
            "code": code[keep].values,
            "day": _to_day(chunk.loc[keep, "start_date"]).values,
        }
        for col in ("strength", "route"):
            if col in chunk.columns:
                out[col] = chunk.loc[keep, col].fillna("").astype(str).str.strip().values
        scan.add(pd.DataFrame(out).dropna(subset=["day"]))

    _log(f"  keeping {len(wanted)} RxNorm ingredient codes across {len(groups)} groups")
    _log(f"  scanning medication_ingredient.csv ({scan.size / 1e9:.1f} GB) ...")
    scan.run(handle)


def extract_labs(raw_dir: Path, cache: Path, force: bool) -> None:
    """Baseline renal/electrolyte panel: 453M raw rows collapse to a handful of LOINCs."""
    path = raw_dir / "lab_result.csv"
    scan = ResumableScan(path, cache / "labs", force)
    if scan.complete:
        _log("  labs: already complete, skipping (use --force to redo)")
        return

    def handle(chunk: pd.DataFrame) -> None:
        if "code" not in chunk.columns:
            return
        keep = chunk["code"].isin(C.LAB_CODES)
        if not keep.any():
            return
        scan.add(pd.DataFrame({
            "patient_id": chunk.loc[keep, "patient_id"].values,
            "analyte": chunk.loc[keep, "code"].map(C.LAB_CODES).values,
            "value": pd.to_numeric(chunk.loc[keep, "lab_result_num_val"], errors="coerce").values,
            "day": _to_day(chunk.loc[keep, "date"]).values,
        }).dropna(subset=["day", "value"]))

    _log(f"  scanning lab_result.csv ({scan.size / 1e9:.1f} GB) ...")
    scan.run(handle)


def extract_patients(raw_dir: Path, cache: Path, force: bool) -> None:
    out_dir = cache / "patients"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "_DONE").exists() and not force:
        _log("  patients: already complete, skipping")
        return
    pat = pd.read_csv(raw_dir / "patient.csv", dtype=str,
                      usecols=["patient_id", "sex", "race", "ethnicity", "year_of_birth",
                               "month_year_death"])
    pat["year_of_birth"] = pd.to_numeric(pat["year_of_birth"], errors="coerce")
    # month_year_death is YYYYMM; treat the first of the month as the death date.
    death = pd.to_datetime(pat["month_year_death"].fillna("") + "01", format="%Y%m%d", errors="coerce")
    pat["death_day"] = (death - pd.Timestamp("1970-01-01")).dt.days.astype("Int32")
    pat.drop(columns=["month_year_death"]).to_parquet(out_dir / "part_00000.parquet", index=False)
    (out_dir / "_DONE").write_text(f"{len(pat)}\n")
    _log(f"  patients: {len(pat):,} rows cached ({pat['death_day'].notna().sum():,} with a death date)")


# Ordered so that the files the analysis cannot run without come first: a partial run should
# still leave you able to build a cohort. Labs and procedures only enrich it.
JOBS = ("patients", "diagnosis", "medications", "procedure", "labs", "negative_controls",
        "negative_controls_common")
# The negative controls are opt-in: the default run extracts exactly what the cohort needs.
DEFAULT_JOBS = tuple(j for j in JOBS if not j.startswith("negative_controls"))


def show_status(cache: Path, raw_dir: Path) -> None:
    print(f"{'job':14s} {'state':12s} {'progress':>10s} {'rows kept':>14s}")
    print("-" * 54)
    for job, sub in [("patients", "patients"), ("diagnosis", "events_dx"),
                     ("medications", "medications"), ("procedure", "events_px"), ("labs", "labs")]:
        d = cache / sub
        if not d.exists():
            print(f"{job:14s} {'not started':12s} {'-':>10s} {'-':>14s}")
            continue
        if (d / "_DONE").exists():
            print(f"{job:14s} {'DONE':12s} {'100%':>10s} {int((d / '_DONE').read_text()):>14,d}")
            continue
        state = json.loads((d / "progress.json").read_text()) if (d / "progress.json").exists() else {}
        src = {"events_dx": "diagnosis.csv", "events_px": "procedure.csv",
               "medications": "medication_ingredient.csv", "labs": "lab_result.csv"}.get(sub)
        size = (raw_dir / src).stat().st_size if src and (raw_dir / src).exists() else 0
        pct = f"{100 * state.get('offset', 0) / size:.1f}%" if size else "?"
        print(f"{job:14s} {'in progress':12s} {pct:>10s} {state.get('kept', 0):>14,d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw_dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--groups", type=Path,
                    default=Path(os.environ.get("AKI_DDI_OUT", ROOT)) / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--only", nargs="*", choices=JOBS, default=list(DEFAULT_JOBS))
    ap.add_argument("--force", action="store_true", help="Redo jobs that already finished")
    ap.add_argument("--status", action="store_true", help="Print progress and exit")
    args = ap.parse_args()

    args.cache.mkdir(parents=True, exist_ok=True)
    if args.status:
        show_status(args.cache, args.raw_dir)
        return

    _log(f"raw={args.raw_dir}")
    _log(f"cache={args.cache}")
    groups = json.loads(args.groups.read_text()) if args.groups.exists() else {}

    for job in args.only:
        t0 = time.time()
        _log(f"JOB {job}")
        if job == "patients":
            extract_patients(args.raw_dir, args.cache, args.force)
        elif job == "diagnosis":
            extract_diagnosis(args.raw_dir, args.cache, args.force)
        elif job == "procedure":
            extract_procedure(args.raw_dir, args.cache, args.force)
        elif job == "medications":
            if not groups:
                raise SystemExit(f"{args.groups} not found — run build_ingredient_groups.py first")
            extract_medications(args.raw_dir, args.cache, args.force, groups)
        elif job == "labs":
            extract_labs(args.raw_dir, args.cache, args.force)
        elif job == "negative_controls":
            extract_negative_controls(args.raw_dir, args.cache, args.force)
        elif job == "negative_controls_common":
            extract_negative_controls_common(args.raw_dir, args.cache, args.force)
        _log(f"JOB {job} finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
