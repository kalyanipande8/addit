"""End-to-end test of the transformer path: sequences -> train -> encode Phi -> causal.

    python scripts/aki_ddi/test_transformer_pipeline.py

Runs on the synthetic cohort from test_pipeline_end_to_end.py (run that first), which has a
planted NSAID x RAAS interaction of +0.05 on kidney failure, confounded by a severity score the
data only reveal through diagnosis codes and baseline labs. The check is the one that matters
for the causal half: with the transformer's treatment-masked representation Phi as the ONLY
clinical adjustment, the pairwise estimator must still recover the planted interaction, and a
pair with no planted interaction must stay null.

CPU is fine here; the synthetic cohort is 40,000 patients with short histories.
"""
from __future__ import annotations

import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E2E = Path("/tmp/aki_ddi_e2e")
WORK = Path("/tmp/aki_tx_test")
PY = sys.executable
PLANTED = 0.05


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {cmd[1]}")
    return r.stdout


def make_seq_cache(cohort: pd.DataFrame, src_dir: Path = E2E, work: Path = WORK) -> None:
    """Stand-in for extract_sequences.py: the synthetic data has no raw CSVs, only caches."""
    pid = pd.Index(cohort["patient_id"].astype(str))
    idx_day = cohort["index_day"].to_numpy()
    for src, dst in [("events_dx", "seq_dx"), ("events_px", "seq_px"), ("medications", "seq_med")]:
        d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(src_dir / src / "part_*.parquet")))])
        out_dir = work / "cache" / dst
        out_dir.mkdir(parents=True, exist_ok=True)
        if d.empty:
            out = pd.DataFrame({"pidx": pd.array([], dtype="int32"), "code": pd.Series([], dtype=str),
                                "rel": pd.array([], dtype="int16")})
        else:
            p = pid.get_indexer(d["patient_id"].astype(str))
            d = d[p >= 0]
            p = p[p >= 0]
            rel = d["day"].to_numpy(dtype=np.int64) - idx_day[p]
            keep = rel <= 0
            out = pd.DataFrame({"pidx": p[keep].astype(np.int32), "code": d["code"].astype(str).to_numpy()[keep],
                                "rel": rel[keep].astype(np.int16)}).drop_duplicates()
        out.to_parquet(out_dir / "part_00000.parquet", index=False)
        (out_dir / "_DONE").write_text(f"{len(out)}\n")


def main() -> None:
    if not (E2E / "cohort.parquet").exists():
        raise SystemExit("run test_pipeline_end_to_end.py first — it builds the synthetic cohort")
    WORK.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_parquet(E2E / "cohort.parquet")
    make_seq_cache(cohort)

    run([PY, HERE / "build_sequences.py", "--cache", WORK / "cache", "--cohort", E2E / "cohort.parquet",
         "--out_dir", WORK / "sequences"])
    print(run([PY, HERE / "train_transformer.py", "--cohort", E2E / "cohort.parquet",
               "--seq_dir", WORK / "sequences", "--out", WORK / "transformer", "--epochs", "3",
               "--workers", "0", "--min_freq", "1"]).strip().splitlines()[-2])
    run([PY, HERE / "encode_phi.py", "--out", WORK / "transformer", "--workers", "0"])
    phi = WORK / "transformer" / "kidney_failure" / "phi.npz"
    run([PY, HERE / "run_ddi_analysis.py", "--cohort", E2E / "cohort.parquet", "--phi", phi,
         "--out", WORK / "ate_phi.csv", "--pairs", "NSAID:RAAS", "NSAID:DIURETIC",
         "--outcomes", "kidney_failure"])

    r = pd.read_csv(WORK / "ate_phi.csv").set_index("pair")
    print(f"\n{'pair':18s} {'expected':>9s} {'estimate':>9s} {'95% CI':>20s}")
    ok = True
    for pair, expect in [("NSAID + RAAS", PLANTED), ("NSAID + DIURETIC", 0.0)]:
        row = r.loc[pair]
        hit = row["ddi_ate_lo"] <= expect <= row["ddi_ate_hi"]
        ok &= bool(hit)
        print(f"{pair:18s} {expect:+9.3f} {row['ddi_ate']:+9.4f} "
              f"[{row['ddi_ate_lo']:+.4f}, {row['ddi_ate_hi']:+.4f}]  {'OK' if hit else 'MISS'}")
    print()
    print("PASS — with Phi as the adjustment set, the planted interaction is recovered and the null pair stays null."
          if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
