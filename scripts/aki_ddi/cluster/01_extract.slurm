#!/usr/bin/env bash
#SBATCH --job-name=aki-extract
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-extract-%j.out
#SBATCH --error=logs/aki-extract-%j.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# Step 1: scan the raw TriNetX CSVs and cache the subset this study needs as parquet.
#
#   sbatch scripts/aki_ddi/cluster/01_extract.slurm
#
# This is the long one. On the 518k-patient laptop extract the five jobs took ~90 minutes
# total against a Google Drive mount; against 3.18M patients on local /vast disk, expect
# several hours — dominated by diagnosis.csv and medication_ingredient.csv, which are the two
# biggest files. 24h of wall time is deliberately generous.
#
# Memory: the scan streams in 32 MB blocks and flushes parquet parts on a row/time trigger, so
# peak RSS stays near the size of one buffered part rather than the file. 32 GB is ample; the
# laptop ran it in 8.
#
# The scan is RESUMABLE. Every part flush records the byte offset, so if this job hits the
# time limit or is pre-empted, simply sbatch it again and each sub-job picks up where it
# stopped. Nothing is recomputed.
set -euo pipefail

cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} started=$(date)"
python scripts/aki_ddi/extract_raw_subsets.py --status || true

python -u scripts/aki_ddi/extract_raw_subsets.py

echo
python scripts/aki_ddi/extract_raw_subsets.py --status
echo "finished=$(date)"
echo "next: sbatch scripts/aki_ddi/cluster/02_cohort.slurm"
