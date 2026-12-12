#!/usr/bin/env bash
#SBATCH --job-name=aki-train
#SBATCH --account=tma-group
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:1
#SBATCH --output=logs/aki-train-%j.out
#SBATCH --error=logs/aki-train-%j.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#
# Transformer step 3 (PART 1 — prediction): train the bibm_new model to predict kidney
# failure, then (step 4) encode the treatment-masked representation Phi for every patient.
# Both run here so Phi is always produced by the model that was just trained.
#
#   bash scripts/aki_ddi/cluster/submit.sh 06_train_transformer.slurm
#
# GPU required. If '--gres=gpu:1' is rejected, check this cluster's syntax with
#   sinfo -p gpu_long -o "%P %G"
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
OUTCOME="${TX_OUTCOME:-kidney_failure}"
echo "host=$(hostname) outcome=${OUTCOME} started=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
# Stops here, in seconds, if the installed torch has no kernels for this GPU (see setup_torch.sh).
python -u scripts/aki_ddi/gpu_check.py
python -u scripts/aki_ddi/train_transformer.py --outcome "$OUTCOME" --workers 6
python -u scripts/aki_ddi/encode_phi.py --outcome "$OUTCOME" --workers 6
echo "finished=$(date)"
echo "next: bash scripts/aki_ddi/cluster/submit.sh 07_causal_phi_array.slurm"
