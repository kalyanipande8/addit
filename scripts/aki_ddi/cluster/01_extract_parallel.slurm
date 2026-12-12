#!/usr/bin/env bash
#SBATCH --job-name=aki-extract
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-extract-%A_%a.out
#SBATCH --error=logs/aki-extract-%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --array=0-4
#
# Step 1, parallel form: one array task per raw file.
#
#   sbatch scripts/aki_ddi/cluster/01_extract_parallel.slurm
#
# The five scans are independent — each reads a different CSV and writes a different cache
# subdirectory — so running them as an array turns a sequential pass over ~1 TB into five
# concurrent passes. On the AKI Research Network the input is dominated by two files
# (medication_ingredient.csv at 500 GB and lab_result.csv at 384 GB), so wall time is set by
# the slowest task rather than the total, roughly a 2-3x saving over 01_extract.slurm.
#
# Each task is deliberately small (2 CPUs, 24 GB): the scan is a single-threaded streaming
# parse whose memory is bounded by one buffered parquet part, not by file size. Asking for
# less per task means the array schedules sooner on a busy cluster.
#
# Resumable: every parquet flush records a byte offset, so a task that hits the wall clock can
# simply be resubmitted and will continue where it stopped. Re-running a finished task is a
# no-op.
#
# Use 01_extract.slurm instead if you would rather have one job to watch, or if the cluster is
# so busy that five pending tasks queue worse than one.
set -euo pipefail

cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

JOBS=(patients diagnosis medications procedure labs)
JOB="${JOBS[$SLURM_ARRAY_TASK_ID]}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} job=${JOB} started=$(date)"
python -u scripts/aki_ddi/extract_raw_subsets.py --only "${JOB}"
echo "job=${JOB} finished=$(date)"
