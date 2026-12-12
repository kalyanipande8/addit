#!/usr/bin/env bash
#SBATCH --job-name=aki-txval
#SBATCH --account=tma-group
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --output=logs/aki-txval-%A_%a.out
#SBATCH --error=logs/aki-txval-%A_%a.out
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-39
#
# Repeated-seed validation of the transformer causal estimator (validate_transformer_seeds.py):
# 20 synthetic cohorts in each of two scenarios -- tasks 0-19 with severity observed (is the
# estimator correct?), 20-39 with severity only through noisy proxies (is it robust?). Synthetic
# data only; nothing here reads the real cohort.
#
#   sbatch scripts/aki_ddi/cluster/11_validate_transformer_seeds.slurm
#   # when all 40 finish:
#   python scripts/aki_ddi/validate_transformer_seeds.py --summarize "$AKI_PROJ/out/validation/transformer_seeds"
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

T=$SLURM_ARRAY_TASK_ID
SEED=$(( T % 20 ))
SCENARIO=$([ "$T" -lt 20 ] && echo observed || echo proxy)
WORK="${AKI_PROJ}/out/validation/transformer_seeds"
mkdir -p "$WORK"
echo "host=$(hostname) task=${T} scenario=${SCENARIO} seed=${SEED} started=$(date)"
python -u scripts/aki_ddi/gpu_check.py
python -u scripts/aki_ddi/validate_transformer_seeds.py --seed "$SEED" --scenario "$SCENARIO" --work "$WORK"
rm -rf "${WORK:?}/${SCENARIO}_seed_${SEED}"     # keep the result csv, drop the synthetic cohort
echo "finished=$(date)"
