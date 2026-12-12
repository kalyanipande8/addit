#!/usr/bin/env bash
#SBATCH --job-name=aki-recov
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-recov-%A_%a.out
#SBATCH --error=logs/aki-recov-%A_%a.out
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --array=0-7
#
# Renal non-recovery beyond the re-tested 31%: single drugs and pairs, engineered and Phi
# adjustment, in two populations (see MEASURED_OUTCOMES in run_ddi_analysis.py):
#
#   nonrecovery_ipw      everyone with a baseline creatinine, weighted for who was re-tested
#   nonrecovery_routine  patients tested >= 2 times in the baseline year, whose follow-up
#                        creatinine is scheduled rather than prompted by how they are doing
#
# Needs a cohort built with creat_n_prior (02_cohort.slurm after this commit) and, for the Phi
# tasks, phi.npz from 06_train_transformer.slurm. The complete-case "nonrecovery" results
# already exist from 03/07 and merge alongside these.
#
#   task   what          adjustment   outcome
#   0/1    single drugs  engineered   ipw / routine
#   2/3    pairs         engineered   ipw / routine
#   4/5    single drugs  Phi          ipw / routine
#   6/7    pairs         Phi          ipw / routine
#
# Pairs are the six with common support in the earlier runs; the other nine failed positivity
# and cost 25-45 min each just to be rejected. Weighted runs fit a third (measurement) model
# on roughly twice the patients of the complete-case runs, which took up to 8 h, hence 3 days.
#
#   C=$(sbatch --parsable scripts/aki_ddi/cluster/02_cohort.slurm)
#   sbatch --dependency=afterok:$C scripts/aki_ddi/cluster/08_recovery_measured_array.slurm
#   # once all eight finish:
#   python scripts/aki_ddi/merge_results.py && python scripts/aki_ddi/summarize_results.py --outcome nonrecovery
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

T=$SLURM_ARRAY_TASK_ID
OUTCOMES=(nonrecovery_ipw nonrecovery_routine)
OUTCOME="${OUTCOMES[$((T % 2))]}"
KIND=$(( (T / 2) % 2 ))          # 0 single drugs, 1 pairs
USE_PHI=$(( T / 4 ))             # 0 engineered, 1 Phi
PAIRS=(NSAID:RAAS NSAID:DIURETIC RAAS:DIURETIC NSAID:PPI RAAS:BETA_BLOCKER STATIN:RAAS)

GROUPS_JSON="${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json"
TABLES="${AKI_DDI_OUT}/paper_outputs/tables/by_outcome"
mkdir -p "$TABLES"
ADJ=(--groups "$GROUPS_JSON")
SUFFIX=""
if [ "$USE_PHI" -eq 1 ]; then
    PHI="${AKI_DDI_OUT}/transformer/${TX_OUTCOME:-kidney_failure}/phi.npz"
    [ -f "$PHI" ] || { echo "missing $PHI — run 06_train_transformer.slurm first" >&2; exit 1; }
    ADJ+=(--phi "$PHI")
    SUFFIX="_phi"
fi

echo "host=$(hostname) task=${T} outcome=${OUTCOME} kind=$([ $KIND -eq 0 ] && echo single || echo pairs) adjustment=${SUFFIX:-engineered} started=$(date)"
if [ "$KIND" -eq 0 ]; then
    python -u scripts/aki_ddi/run_single_drug.py "${ADJ[@]}" --outcomes "$OUTCOME" \
        --out "${TABLES}/aki_single_ate${SUFFIX}__${OUTCOME}.csv"
else
    python -u scripts/aki_ddi/run_ddi_analysis.py "${ADJ[@]}" --outcomes "$OUTCOME" \
        --pairs "${PAIRS[@]}" --out "${TABLES}/aki_ddi_ate${SUFFIX}__${OUTCOME}.csv"
fi
echo "finished=$(date)"
