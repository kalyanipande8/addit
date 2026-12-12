#!/usr/bin/env bash
#SBATCH --job-name=aki-predbench
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-predbench-%j.out
#SBATCH --error=logs/aki-predbench-%j.out
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#
# Prediction benchmark (prediction_benchmark.py): the Part 1 transformer against logistic
# regression, a linear SVM and gradient boosting on kidney failure, same split and test set,
# with bootstrap intervals (AUROC, PR-AUC, AUROC difference from the transformer) and
# calibration before and after Platt scaling on the validation set
# (prediction_benchmark_<outcome>.csv, prediction_calibration_<outcome>.csv).
# Needs 06_train_transformer.slurm's model outputs (split.npy, phi.npz).
#
#   sbatch scripts/aki_ddi/cluster/16_prediction_benchmark.slurm
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research" >&2; exit 1; }
echo "host=$(hostname) started=$(date)"
python -u scripts/aki_ddi/prediction_benchmark.py --outcome "${TX_OUTCOME:-kidney_failure}"
echo "finished=$(date)"
