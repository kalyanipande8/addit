#!/usr/bin/env bash
#SBATCH --job-name=aki-buildseq
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-buildseq-%j.out
#SBATCH --error=logs/aki-buildseq-%j.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#
# Transformer step 2: per patient, keep the most recent 256 diagnosis + 128 procedure + 128
# medication tokens and write flat arrays. Loads each modality's full history into memory to
# sort it — the medication modality may run to ~2 billion rows, hence 256 GB. If it OOMs, raise
# --mem (nodes carry 772 GB).
#
#   bash scripts/aki_ddi/cluster/submit.sh 05_build_sequences.slurm
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
echo "host=$(hostname) started=$(date)"
python -u scripts/aki_ddi/build_sequences.py
echo "finished=$(date)"
