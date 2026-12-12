#!/usr/bin/env bash
#SBATCH --job-name=aki-doseinputs
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-doseinputs-%A_%a.out
#SBATCH --error=logs/aki-doseinputs-%A_%a.out
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --array=0-1
#
# Inputs of the two dose analyses (CPU):
#   0  dose_categories.py: statin intensity at index beside the cohort
#      (aki_ddi_dose_categories.parquet), for the STATIN@intensity target (DOSE_TASKS=9)
#   1  extract_sequences.py --only seq_med_dose, then build_sequences.py --dose: the medication
#      tokens again, with dose weights, in $AKI_DDI_OUT/sequences_dose, checked to carry exactly
#      the tokens of $AKI_DDI_OUT/sequences (a resumable rescan of medication_ingredient.csv)
#
#   sbatch scripts/aki_ddi/cluster/18_dose_inputs.slurm
#   # when task 0 is done:  DOSE_TASKS=9 bash scripts/aki_ddi/cluster/17_dose_response.sh
#   # when task 1 is done:  bash scripts/aki_ddi/cluster/19_dose_aware.sh
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research" >&2; exit 1; }
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} started=$(date)"
case "$SLURM_ARRAY_TASK_ID" in
  0) python -u scripts/aki_ddi/dose_categories.py ;;
  1) python -u scripts/aki_ddi/extract_sequences.py --only seq_med_dose
     python -u scripts/aki_ddi/build_sequences.py --dose --check_against "$AKI_DDI_OUT/sequences" \
         --out_dir "$AKI_DDI_OUT/sequences_dose" ;;
esac
echo "finished=$(date)"
