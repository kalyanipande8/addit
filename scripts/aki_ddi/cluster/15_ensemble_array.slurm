#!/usr/bin/env bash
#SBATCH --job-name=aki-ensemble
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-ensemble-%A_%a.out
#SBATCH --error=logs/aki-ensemble-%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --array=0-31%16
#
# Seed ensemble of the transformer estimator (ensemble_seeds.py), one target per task, in the
# order of tx_targets.sh. Submitted by 14_seed_ensemble.sh after every seed's job 10 succeeds.
#
# ENS_EXTRA_ARGS passes options through. The drug pairs (tasks 21-31) are reported on their
# overlap population without the trimmed-share limit, with the same option for AIPW in job 13:
#   E=$(sbatch --parsable --array=21-31 --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="--max_frac_trimmed 1" \
#       scripts/aki_ddi/cluster/15_ensemble_array.slurm)
#   sbatch --dependency=afterok:$E --array=21-31 --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="--heads_dir \
#       $AKI_DDI_CACHE/tx_heads_ensemble --tag ens --max_frac_trimmed 1" scripts/aki_ddi/cluster/13_same_population_array.slurm
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research" >&2; exit 1; }
source scripts/aki_ddi/cluster/tx_targets.sh
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} target=${TARGET} started=$(date)"
python -u scripts/aki_ddi/ensemble_seeds.py --target "$TARGET" $(extra_files) \
    ${ENS_EXTRA_ARGS:-}
echo "finished=$(date)"
