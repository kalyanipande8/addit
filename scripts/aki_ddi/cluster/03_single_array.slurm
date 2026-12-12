#!/usr/bin/env bash
#SBATCH --job-name=aki-single
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-single-%A_%a.out
#SBATCH --error=logs/aki-single-%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --array=0-3
#
# Single-drug effects: one array task per outcome, every drug class within it.
#
#   bash scripts/aki_ddi/cluster/submit.sh 03_single_array.slurm
#   # once all four finish:
#   python scripts/aki_ddi/merge_results.py
#
# Outcomes follow the study plan: renal non-recovery (days 90-365) as the short-term outcome,
# kidney failure as the long-term one in its three competing-risk views. Splitting by outcome
# leaves the Benjamini-Hochberg correction unchanged, since it is applied across drugs within
# an outcome.
set -euo pipefail

cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

OUTCOMES=(nonrecovery kidney_failure kidney_failure_cs kidney_failure_or_death)
OUTCOME="${OUTCOMES[$SLURM_ARRAY_TASK_ID]}"

TABLES="${AKI_DDI_OUT}/paper_outputs/tables/by_outcome"
mkdir -p "$TABLES"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} outcome=${OUTCOME} started=$(date)"
python -u scripts/aki_ddi/run_single_drug.py \
    --cohort "${AKI_DDI_OUT}/aki_ddi_cohort.parquet" \
    --groups "${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json" \
    --outcomes "$OUTCOME" \
    --out "${TABLES}/aki_single_ate__${OUTCOME}.csv"
echo "outcome=${OUTCOME} finished=$(date)"
