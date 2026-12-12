"""Turn extracted code histories into the transformer's per-patient token sequences.

    python scripts/aki_ddi/build_sequences.py

For each modality, keeps each patient's most recent codes up to a cap, in date order, and
writes them as flat arrays plus per-patient offsets — patient i's tokens are
``codes[offsets[i]:offsets[i+1]]``. That is the only format that stays practical at 1.85M
patients: lists in a CSV (the bibm_new format) would be tens of GB of text to re-parse on
every load.

Caps default to 256 diagnosis + 128 procedure + 128 medication tokens = 512 per patient, the
"most-recent 512 tokens" used in the BIBM paper. They also keep each modality inside the
model's 1,000-slot positional table, which this cohort would otherwise overflow — AKI patients
here average ~700 diagnosis rows each.

Codes are given integer ids here; the training vocabulary (min frequency, computed on the
training split only) is built from those ids later, so this step never sees the split.
Patients appear in the cohort parquet's row order, which every downstream file keys on.

``--dose --check_against <sequences>`` builds a second set whose medication tokens carry a dose
weight (``dose_w`` in med.npz, for run_transformer_causal.py --dose_tokens), from
extract_sequences.py's seq_med_dose cache: 2 * sigmoid(z), z the token's log mg standardized
within its ingredient and route (groups with at least MIN_DOSED dosed records), so a typical
dose weighs 1, a high one up to 2 and a low one down to 0; a token without a mass strength
weighs 1. The tokens themselves must be exactly those of the unweighted set, which is checked
before anything is written; diagnosis and procedure arrays are copied from it unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_raw_subsets import DEFAULT_CACHE, _log  # noqa: E402
from extract_sequences import cohort_fingerprint  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))

MODALITIES = {"dx": "seq_dx", "px": "seq_px", "med": "seq_med"}
# Stored history per patient: 0 = everything (the default since 2026-11-27). The model's cap is
# applied later, after a target's codes are masked (tx_data.MODEL_CAPS); capping here first let
# the number of visible tokens give the treatment away. A positive cap keeps the last N tokens.
DEFAULT_CAPS = {"dx": 0, "px": 0, "med": 0}
MIN_DOSED = 30   # dosed records an ingredient-route group needs before its doses are standardized


def dose_weights(code: np.ndarray, route: np.ndarray, log_mg: np.ndarray) -> np.ndarray:
    """2 * sigmoid of log mg standardized within (ingredient, route); 1 where there is no dose."""
    n_routes = int(route.max()) + 1 if len(route) else 1
    key = code.astype(np.int64) * n_routes + route
    size = int(key.max()) + 1 if len(key) else 1
    ok = np.isfinite(log_mg)
    k, v = key[ok], log_mg[ok].astype(np.float64)
    cnt = np.bincount(k, minlength=size)
    s1 = np.bincount(k, weights=v, minlength=size)
    s2 = np.bincount(k, weights=v * v, minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
        sd = np.sqrt(np.maximum(s2 - cnt * mean ** 2, 0) / (cnt - 1))
    usable = (cnt >= MIN_DOSED) & (sd > 1e-6)
    w = np.ones(len(code), dtype=np.float32)
    use = ok & usable[key]
    z = (log_mg[use] - mean[key[use]]) / sd[key[use]]
    w[use] = (2.0 / (1.0 + np.exp(-z))).astype(np.float32)
    return w


def build_one(cache_dir: Path, n_patients: int, cap: int, dose: bool = False) -> dict:
    parts = sorted(cache_dir.glob("part_*.parquet"))
    if not (cache_dir / "_DONE").exists():
        raise SystemExit(f"{cache_dir} is incomplete — run extract_sequences.py first")

    # Give every distinct code a global integer id as the parts stream in, so the big arrays
    # are all fixed-width integers rather than Python strings.
    vocab: dict[str, int] = {}
    routes: dict[str, int] = {}
    pidx_l, code_l, rel_l, mg_l, route_l = [], [], [], [], []
    for p in parts:
        df = pd.read_parquet(p)
        new = [c for c in pd.unique(df["code"]) if c not in vocab]
        for c in new:
            vocab[c] = len(vocab)
        pidx_l.append(df["pidx"].to_numpy(np.int32))
        code_l.append(df["code"].map(vocab).to_numpy(np.int32))
        rel_l.append(df["rel"].to_numpy(np.int16))
        if dose:
            for r in pd.unique(df["route"]):
                routes.setdefault(r, len(routes))
            mg_l.append(df["log_mg"].to_numpy(np.float32))
            route_l.append(df["route"].map(routes).to_numpy(np.int32))
    pidx = np.concatenate(pidx_l) if pidx_l else np.zeros(0, np.int32)
    code = np.concatenate(code_l) if code_l else np.zeros(0, np.int32)
    rel = np.concatenate(rel_l) if rel_l else np.zeros(0, np.int16)
    w = None
    if dose:
        w = dose_weights(code, np.concatenate(route_l) if route_l else np.zeros(0, np.int32),
                         np.concatenate(mg_l) if mg_l else np.zeros(0, np.float32))
    del pidx_l, code_l, rel_l, mg_l, route_l
    n_rows = len(pidx)

    # Order by patient, then date; keep each patient's LAST `cap` tokens (the most recent).
    order = np.lexsort((rel, pidx))
    pidx, code, rel = pidx[order], code[order], rel[order]
    if w is not None:
        w = w[order]
    del order
    counts = np.bincount(pidx, minlength=n_patients)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    pos = np.arange(n_rows, dtype=np.int64) - starts[pidx]
    keep = pos >= (counts[pidx] - cap) if cap > 0 else np.ones(n_rows, dtype=bool)
    code, rel = code[keep], rel[keep]
    if w is not None:
        w = w[keep]
    kept = np.minimum(counts, cap) if cap > 0 else counts
    offsets = np.concatenate(([0], np.cumsum(kept))).astype(np.int64)

    inv = np.empty(len(vocab), dtype=object)
    for c, i in vocab.items():
        inv[i] = c
    return {"offsets": offsets, "codes": code, "rel": rel, "vocab": inv, "dose_w": w,
            "n_rows_in": n_rows, "n_rows_kept": int(keep.sum()),
            "patients_with_any": int((counts > 0).sum()),
            "patients_truncated": int((counts > cap).sum()) if cap > 0 else 0,
            "median_len": float(np.median(kept))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR / "sequences")
    ap.add_argument("--cap_dx", type=int, default=DEFAULT_CAPS["dx"])
    ap.add_argument("--cap_px", type=int, default=DEFAULT_CAPS["px"])
    ap.add_argument("--cap_med", type=int, default=DEFAULT_CAPS["med"])
    ap.add_argument("--dose", action="store_true",
                    help="dose-weighted medication tokens from the seq_med_dose cache (needs --check_against)")
    ap.add_argument("--check_against", type=Path, default=None,
                    help="the unweighted sequences: --dose must reproduce their medication tokens exactly")
    args = ap.parse_args()
    caps = {"dx": args.cap_dx, "px": args.cap_px, "med": args.cap_med}
    if args.dose:
        build_dose(args, caps["med"])
        return

    pids = pd.read_parquet(args.cohort, columns=["patient_id"])["patient_id"].astype(str).to_numpy()
    n = len(pids)
    fp = cohort_fingerprint(pids)
    for sub in MODALITIES.values():
        f = args.cache / sub / "cohort_fingerprint.txt"
        if f.exists() and f.read_text().strip() != fp:
            raise SystemExit(f"{args.cache / sub} was extracted against a different cohort order "
                             "than the current cohort file — rerun extract_sequences.py with --force")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "patient_id.npy", pids.astype(object), allow_pickle=True)
    _log(f"cohort: {n:,} patients")

    meta = {"n_patients": n, "caps": caps, "cohort": str(args.cohort), "modalities": {}}
    for mod, sub in MODALITIES.items():
        t0 = time.time()
        r = build_one(args.cache / sub, n, caps[mod])
        np.savez(args.out_dir / f"{mod}.npz", offsets=r["offsets"], codes=r["codes"],
                 rel=r["rel"], vocab=r["vocab"])
        stats = {k: r[k] for k in ("n_rows_in", "n_rows_kept", "patients_with_any",
                                   "patients_truncated", "median_len")}
        stats["vocab_size"] = int(len(r["vocab"]))
        meta["modalities"][mod] = stats
        _log(f"  {mod:4s} {stats['n_rows_in']:>13,} rows -> {stats['n_rows_kept']:>13,} kept | "
             f"{stats['vocab_size']:,} codes | {stats['patients_with_any']:,} patients with any | "
             f"{stats['patients_truncated']:,} truncated at {caps[mod]} | "
             f"median length {stats['median_len']:.0f}  ({(time.time() - t0) / 60:.1f} min)")
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"wrote {args.out_dir}")


def build_dose(args, cap: int) -> None:
    """The dose-weighted set: medication tokens rebuilt with weights and checked against the
    unweighted set, which supplies the patient order and the diagnosis and procedure arrays."""
    ref = args.check_against
    if ref is None or not (ref / "med.npz").exists():
        raise SystemExit("--dose needs --check_against <the unweighted sequences directory>")
    if ref.resolve() == args.out_dir.resolve():
        raise SystemExit("--dose writes a separate directory; give an --out_dir other than --check_against")
    pids = pd.read_parquet(args.cohort, columns=["patient_id"])["patient_id"].astype(str).to_numpy()
    ref_pids = np.load(ref / "patient_id.npy", allow_pickle=True).astype(str)
    if len(pids) != len(ref_pids) or not (pids == ref_pids).all():
        raise SystemExit(f"{ref} was built for another cohort order")
    f = args.cache / "seq_med_dose" / "cohort_fingerprint.txt"
    if not f.exists() or f.read_text().strip() != cohort_fingerprint(pids):
        raise SystemExit(f"{args.cache / 'seq_med_dose'} is missing or was extracted against another cohort")
    t0 = time.time()
    r = build_one(args.cache / "seq_med_dose", len(pids), cap, dose=True)
    old = np.load(ref / "med.npz", allow_pickle=True)
    same = {k: np.array_equal(r[k], old[k]) for k in ("offsets", "codes", "rel")}
    same["vocab"] = list(r["vocab"]) == list(old["vocab"])
    if not all(same.values()):
        raise SystemExit(f"the dose-weighted medication tokens differ from {ref / 'med.npz'}: {same} — "
                         "were they extracted from another raw file or cohort?")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "med.npz", offsets=r["offsets"], codes=r["codes"], rel=r["rel"], vocab=r["vocab"],
             dose_w=r["dose_w"])
    for name in ("patient_id.npy", "dx.npz", "px.npz"):
        shutil.copy2(ref / name, args.out_dir / name)
    w = r["dose_w"]
    stats = {"tokens": int(len(w)), "with_a_dose": int((w != 1).sum()),
             "weight_quantiles": [round(float(q), 3) for q in np.quantile(w[w != 1], [0, .1, .5, .9, 1])]
             if (w != 1).any() else []}
    meta = json.loads((ref / "meta.json").read_text()) if (ref / "meta.json").exists() else {}
    meta["dose"] = {"weight": "2*sigmoid(z), z = log mg standardized within ingredient and route",
                    "min_dosed": MIN_DOSED, "checked_against": str(ref), **stats}
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"med with dose weights: {stats['tokens']:,} tokens identical to {ref.name}, "
         f"{stats['with_a_dose']:,} with a dose, weight quantiles {stats['weight_quantiles']} "
         f"({(time.time() - t0) / 60:.1f} min) -> {args.out_dir}")


if __name__ == "__main__":
    main()
