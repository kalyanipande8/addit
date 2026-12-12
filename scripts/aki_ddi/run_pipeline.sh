#!/bin/bash
# Full AKI drug-drug-interaction pipeline.
#
# Safe to re-run: the raw extraction resumes from its saved byte offset and skips finished
# jobs, so an interrupted run costs at most the last few minutes of scanning.
#
#   scripts/aki_ddi/run_pipeline.sh              # run everything
#   WAIT_FOR_PID=1234 scripts/aki_ddi/run_pipeline.sh   # wait for a running extraction first
set -euo pipefail

cd "$(dirname "$0")/../.."
PY="${PY:-/opt/anaconda3/bin/python3}"

# If an extraction is already in flight, let it finish rather than competing for the mount.
if [[ -n "${WAIT_FOR_PID:-}" ]]; then
  echo "[pipeline] waiting for extraction pid $WAIT_FOR_PID ..."
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do sleep 30; done
  echo "[pipeline] extraction pid $WAIT_FOR_PID exited"
fi

echo "[pipeline] 1/4 drug classes"
"$PY" scripts/aki_ddi/build_ingredient_groups.py

echo "[pipeline] 2/4 raw extraction (resumes; skips finished jobs)"
"$PY" -u scripts/aki_ddi/extract_raw_subsets.py
"$PY" scripts/aki_ddi/extract_raw_subsets.py --status

echo "[pipeline] 3/4 cohort"
"$PY" -u scripts/aki_ddi/build_aki_cohort.py

echo "[pipeline] 4/4 DDI effects"
"$PY" -u scripts/aki_ddi/run_ddi_analysis.py \
  --out paper_outputs/tables/aki_ddi_ate.csv
"$PY" -u scripts/aki_ddi/run_ddi_analysis.py --all_pairs \
  --out paper_outputs/tables/aki_ddi_ate_all_pairs.csv

echo "[pipeline] done — see paper_outputs/tables/aki_ddi_ate.csv"
