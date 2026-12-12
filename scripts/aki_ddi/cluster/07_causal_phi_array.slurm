#!/usr/bin/env bash
#SBATCH --job-name=aki-phi
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-phi-%A_%a.out
#SBATCH --error=logs/aki-phi-%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --array=0-3
#
# PART 2 — causal: single-drug and drug-pair effects with the transformer's treatment-masked
# representation Phi as the adjustment set, one array task per outcome. Results are written
# with a _phi suffix, beside the engineered-covariate results, so the two can be compared.
#
#   bash scripts/aki_ddi/cluster/submit.sh 07_causal_phi_array.slurm
#   # once all four finish:
#   python scripts/aki_ddi/merge_results.py
#
# Phi comes from the kidney-failure model and is used for every outcome, as in bibm_new: it is
# a summary of the clinical history, not of any one outcome.
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

OUTCOMES=(nonrecovery kidney_failure kidney_failure_cs kidney_failure_or_death)
OUTCOME="${OUTCOMES[$SLURM_ARRAY_TASK_ID]}"
PHI="${AKI_DDI_OUT}/transformer/${TX_OUTCOME:-kidney_failure}/phi.npz"
TABLES="${AKI_DDI_OUT}/paper_outputs/tables/by_outcome"
mkdir -p "$TABLES"
[ -f "$PHI" ] || { echo "missing $PHI — run 06_train_transformer.slurm first" >&2; exit 1; }

echo "host=$(hostname) outcome=${OUTCOME} phi=${PHI} started=$(date)"
python -u scripts/aki_ddi/run_single_drug.py --phi "$PHI" --outcomes "$OUTCOME" \
    --out "${TABLES}/aki_single_ate_phi__${OUTCOME}.csv"
python -u scripts/aki_ddi/run_ddi_analysis.py --phi "$PHI" --outcomes "$OUTCOME" \
    --out "${TABLES}/aki_ddi_ate_phi__${OUTCOME}.csv"
echo "outcome=${OUTCOME} finished=$(date)"
