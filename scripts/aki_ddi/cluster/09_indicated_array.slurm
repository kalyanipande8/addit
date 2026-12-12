#!/usr/bin/env bash
#SBATCH --job-name=aki-indic
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-indic-%A_%a.out
#SBATCH --error=logs/aki-indic-%A_%a.out
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --array=0-3
#
# Single-indication drugs in their own populations (--indicated; see INDICATED and POPULATIONS
# in run_ddi_analysis.py): SGLT2 inhibitors and GLP-1 RAs in diabetes from 2019, metformin in
# diabetes, MRAs in heart failure, platinum in cancer, plus the priority pairs containing them.
# In the whole cohort these failed positivity (50-77% of patients outside [0.01, 0.99]).
#
#   task   what          adjustment
#   0      single drugs  engineered
#   1      pairs         engineered
#   2      single drugs  Phi
#   3      pairs         Phi
#
# Outcomes: renal non-recovery in routinely tested patients (the primary short-term view) and
# kidney failure in all three competing-risk views.
#
#   sbatch scripts/aki_ddi/cluster/09_indicated_array.slurm
#   # once all four finish:
#   python scripts/aki_ddi/merge_results.py
#   python scripts/aki_ddi/summarize_results.py --adjust engineered_indicated
#   python scripts/aki_ddi/summarize_results.py --adjust phi_indicated
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

T=$SLURM_ARRAY_TASK_ID
KIND=$(( T % 2 ))                # 0 single drugs, 1 pairs
USE_PHI=$(( T / 2 ))             # 0 engineered, 1 Phi
OUTCOMES=(nonrecovery_routine kidney_failure kidney_failure_cs kidney_failure_or_death)

GROUPS_JSON="${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json"
TABLES="${AKI_DDI_OUT}/paper_outputs/tables/by_outcome"
mkdir -p "$TABLES"
ARGS=(--indicated --groups "$GROUPS_JSON" --outcomes "${OUTCOMES[@]}")
SUFFIX=""
if [ "$USE_PHI" -eq 1 ]; then
    PHI="${AKI_DDI_OUT}/transformer/${TX_OUTCOME:-kidney_failure}/phi.npz"
    [ -f "$PHI" ] || { echo "missing $PHI — run 06_train_transformer.slurm first" >&2; exit 1; }
    ARGS+=(--phi "$PHI")
    SUFFIX="_phi"
fi

echo "host=$(hostname) task=${T} kind=$([ $KIND -eq 0 ] && echo single || echo pairs) adjustment=${SUFFIX:-engineered} started=$(date)"
if [ "$KIND" -eq 0 ]; then
    python -u scripts/aki_ddi/run_single_drug.py "${ARGS[@]}" \
        --out "${TABLES}/aki_single_ate${SUFFIX}_indicated__main.csv"
else
    python -u scripts/aki_ddi/run_ddi_analysis.py "${ARGS[@]}" \
        --out "${TABLES}/aki_ddi_ate${SUFFIX}_indicated__main.csv"
fi
echo "finished=$(date)"
