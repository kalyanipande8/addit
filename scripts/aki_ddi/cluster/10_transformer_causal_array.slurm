#!/usr/bin/env bash
#SBATCH --job-name=aki-txcausal
#SBATCH --account=tma-group
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:1
#SBATCH --output=logs/aki-txcausal-%A_%a.out
#SBATCH --error=logs/aki-txcausal-%A_%a.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --array=0-31%8
#
# MAIN ESTIMATOR — the Dragonnet-style transformer (tx_causal.py), one target per task: for
# each target, a kidney-failure model (three competing-risk views) and a renal-recovery model
# (routinely tested patients), each cross-fitted over two folds, then the token-editing
# ablation on the Part 1 model. Single-indication drugs, and pairs containing one, run in their
# indicated populations. At most 8 tasks hold a GPU at once.
#
#   sbatch scripts/aki_ddi/cluster/10_transformer_causal_array.slurm
#   # with the heads saved for the same-population comparison (13_same_population_array.slurm):
#   sbatch --export=ALL,TX_EXTRA_ARGS="--save_heads" scripts/aki_ddi/cluster/10_transformer_causal_array.slurm
#   # when all 32 finish:
#   python scripts/aki_ddi/run_transformer_causal.py --collect
#   python scripts/aki_ddi/merge_results.py
#   python scripts/aki_ddi/summarize_results.py --adjust transformer
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research — export AKI_DDI_DATASET=aki_research and resubmit" >&2; exit 1; }

source scripts/aki_ddi/cluster/tx_targets.sh
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"
GROUPS_JSON="${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json"
PART1="${AKI_DDI_OUT}/transformer/kidney_failure/model.pt"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} target=${TARGET} started=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -u scripts/aki_ddi/gpu_check.py
# TX_EXTRA_ARGS passes options through, e.g. a diagnostic run on a few targets:
#   sbatch --array=11,13,21 --export=ALL,TX_EXTRA_ARGS="--outcome_groups kidney_failure \
#       --calibrate_propensity --out_dir $AKI_DDI_OUT/paper_outputs/tables/by_target_calib" ...
# (unquoted on purpose so it splits into separate arguments)
python -u scripts/aki_ddi/run_transformer_causal.py --target "$TARGET" --groups "$GROUPS_JSON" --workers 6 ${TX_EXTRA_ARGS:-}
if [ -f "$PART1" ] && [ -z "${TX_EXTRA_ARGS:-}" ]; then
    python -u scripts/aki_ddi/run_transformer_causal.py --target "$TARGET" --groups "$GROUPS_JSON" \
        --token_edit "$PART1" --workers 6
fi
echo "finished=$(date)"
