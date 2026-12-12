#!/usr/bin/env bash
#SBATCH --job-name=aki-samepop
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-samepop-%A_%a.out
#SBATCH --error=logs/aki-samepop-%A_%a.out
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --array=0-31%16
#
# AIPW and the transformer estimator on the same patients (compare_same_population.py), one
# target per task, in the same order as 10_transformer_causal_array.slurm. Needs that job's
# saved heads, so run it first with --save_heads:
#
#   sbatch --export=ALL,TX_EXTRA_ARGS="--save_heads" scripts/aki_ddi/cluster/10_transformer_causal_array.slurm
#   # (add "--outcome_groups kidney_failure recovery negative_controls --extra_outcomes
#   #  $AKI_DDI_OUT/aki_ddi_negative_controls.parquet" to TX_EXTRA_ARGS for the negative controls)
#   # when all 32 finish:
#   python scripts/aki_ddi/run_transformer_causal.py --collect && python scripts/aki_ddi/merge_results.py
#   sbatch scripts/aki_ddi/cluster/13_same_population_array.slurm
#   # when all 32 finish:
#   python scripts/aki_ddi/compare_same_population.py --collect
#   python scripts/aki_ddi/compare_methods.py
#
# SAMEPOP_EXTRA_ARGS passes options through, e.g. the seed ensemble (14_seed_ensemble.sh):
#   --export=ALL,SAMEPOP_EXTRA_ARGS="--heads_dir $AKI_DDI_CACHE/tx_heads_ensemble --tag ens"
# TX_TARGET_SET=dose runs the 8 dose-response targets instead, TX_TARGET_SET=pair_dose the 8 dose x
# drug targets (17_dose_response.sh step 3, with DOSE_SET=pair_dose for the latter):
#   sbatch --array=0-7 --export=ALL,TX_TARGET_SET=dose,SAMEPOP_EXTRA_ARGS="--heads_dir \
#       $AKI_DDI_CACHE/tx_heads_ensemble --tag ens" scripts/aki_ddi/cluster/13_same_population_array.slurm
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research — export AKI_DDI_DATASET=aki_research and resubmit" >&2; exit 1; }
source scripts/aki_ddi/cluster/tx_targets.sh
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} target=${TARGET} started=$(date)"
# Columns beside the cohort (negative-control outcomes, dose categories) come in through
# extra_files (tx_targets.sh); the negative controls are needed when job 10 saved their heads.
python -u scripts/aki_ddi/compare_same_population.py --target "$TARGET" \
    --groups "${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json" \
    $(extra_files) ${SAMEPOP_EXTRA_ARGS:-}
echo "finished=$(date)"
