#!/usr/bin/env bash
#SBATCH --job-name=aki-pretrain
#SBATCH --account=tma-group
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:1
#SBATCH --output=logs/aki-pretrain-%j.out
#SBATCH --error=logs/aki-pretrain-%j.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#
# The transformer encoder, pretrained once on every cohort patient's history
# (pretrain_transformer.py: masked codes, no outcomes) until its held-out loss stops improving.
# Each job trains until shortly before its time limit, then submits the next one, which resumes
# from the checkpoint; the chain ends when done.json exists, or at the first error.
#
#   bash scripts/aki_ddi/cluster/submit.sh 21_pretrain_transformer.slurm
#   # or: sbatch scripts/aki_ddi/cluster/21_pretrain_transformer.slurm
#   # options pass through, e.g. a larger encoder (a fresh run):
#   sbatch --export=ALL,PRETRAIN_ARGS="--hidden 256 --heads 8 --layers 4 --restart" scripts/aki_ddi/cluster/21_pretrain_transformer.slurm
#   # the dose-weighted encoder, on sequences_dose (18_dose_inputs.slurm task 1), in its own directory:
#   sbatch --export=ALL,PRETRAIN_VARIANT=dose scripts/aki_ddi/cluster/21_pretrain_transformer.slurm
#
# Progress: $AKI_DDI_OUT/transformer/pretrained/history.csv (pretrained_dose/ for the dose variant).
# Then 22_pretrained.sh runs the main analysis from it, or DOSE_AWARE_VARIANT=pretrained
# 19_dose_aware.sh the dose-aware one from the dose variant. The resubmitted jobs inherit
# PRETRAIN_VARIANT through --export=ALL.
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research — export AKI_DDI_DATASET=aki_research and resubmit" >&2; exit 1; }
case "${PRETRAIN_VARIANT:-}" in
    "") OUT="$AKI_DDI_OUT/transformer/pretrained"; VARIANT_ARGS="" ;;
    dose)
        OUT="$AKI_DDI_OUT/transformer/pretrained_dose"
        SEQ="$AKI_DDI_OUT/sequences_dose"
        [ -f "$SEQ/med.npz" ] || { echo "no $SEQ — run 18_dose_inputs.slurm (task 1) first" >&2; exit 1; }
        VARIANT_ARGS="--dose --seq_dir $SEQ" ;;
    *) echo "PRETRAIN_VARIANT must be unset or dose, not '$PRETRAIN_VARIANT'" >&2; exit 1 ;;
esac
echo "host=$(hostname) started=$(date) out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -u scripts/aki_ddi/gpu_check.py
# 450 of the job's 480 minutes, leaving time to write the checkpoint and resubmit.
# PRETRAIN_ARGS is unquoted on purpose so it splits into separate arguments; --restart is only
# for the first job of a fresh run, so the resubmitted ones drop it.
python -u scripts/aki_ddi/pretrain_transformer.py --out "$OUT" $VARIANT_ARGS --workers 7 --time_budget_min 450 ${PRETRAIN_ARGS:-}
if [ -f "$OUT/done.json" ]; then
    echo "pretraining finished:"; cat "$OUT/done.json"
else
    NEXT="${PRETRAIN_ARGS:-}"
    J=$(sbatch --parsable --export=ALL,PRETRAIN_ARGS="${NEXT//--restart/}" scripts/aki_ddi/cluster/21_pretrain_transformer.slurm)
    echo "not finished yet: resubmitted as job $J"
fi
echo "finished=$(date)"
