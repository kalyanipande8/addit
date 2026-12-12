#!/usr/bin/env bash
#SBATCH --job-name=aki-seq
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-seq-%A_%a.out
#SBATCH --error=logs/aki-seq-%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --array=0-2
#
# Transformer step 1: extract full code histories (every diagnosis, procedure and medication
# ingredient on or before each patient's AKI), one array task per raw file. Needs the cohort
# parquet, since the index days come from it. Resumable: resubmit to continue.
#
#   bash scripts/aki_ddi/cluster/submit.sh 04_sequences_array.slurm
#
# Same scale as the original extraction — medication_ingredient.csv (466 GB) sets the pace.
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

JOBS=(seq_dx seq_px seq_med)
JOB="${JOBS[$SLURM_ARRAY_TASK_ID]}"
echo "host=$(hostname) job=${JOB} started=$(date)"
python -u scripts/aki_ddi/extract_sequences.py --only "$JOB"
echo "job=${JOB} finished=$(date)"
