#!/usr/bin/env bash
#SBATCH --job-name=aki-analysis
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-analysis-%A_%a.out
#SBATCH --error=logs/aki-analysis-%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --array=0-6
#
# Step 3, parallel form: one array task per outcome, each running the full pair sweep plus
# the three-drug analysis for that outcome.
#
#   sbatch scripts/aki_ddi/cluster/03_analysis_array.slurm
#   # then, once all seven finish:
#   python scripts/aki_ddi/merge_results.py
#
# Why split by outcome rather than by pair: the Benjamini-Hochberg correction is computed
# across pairs *within* an outcome (run_ddi_analysis.py groups by outcome before adjusting),
# so an outcome is the smallest unit that can be analysed independently without changing the
# q-values. Splitting by pair instead would require re-adjusting afterwards.
#
# Why this replaces 03_analysis.slurm at this scale: on the 28k-patient laptop cohort the
# whole sweep took ~25 minutes. The AKI Research Network cohort is roughly 70x larger, and
# every estimate cross-fits twice over ~2M rows, so a single sequential job would not finish
# inside any reasonable wall clock. Six concurrent tasks bring it back to hours.
#
# 03_analysis.slurm remains the right choice for small cohorts, where job overhead would
# dominate.
set -euo pipefail

cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

# nonrecovery = renal non-recovery over days 90-365, the outcome closest to the mechanism.
OUTCOMES=(kidney_failure kidney_failure_cs kidney_failure_or_death mace mace_cs mace_or_death nonrecovery)
OUTCOME="${OUTCOMES[$SLURM_ARRAY_TASK_ID]}"

# Not "GROUPS": bash reserves that name (the user's group IDs) and ignores assignments to it,
# so --groups would receive a numeric group ID instead of this path.
GROUPS_JSON="${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json"
COHORT="${AKI_DDI_OUT}/aki_ddi_cohort.parquet"
TABLES="${AKI_DDI_OUT}/paper_outputs/tables/by_outcome"
mkdir -p "$TABLES"

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} outcome=${OUTCOME} started=$(date)"

echo "=== pairwise DDI: ${OUTCOME} ==="
python -u scripts/aki_ddi/run_ddi_analysis.py \
    --cohort "$COHORT" --groups "$GROUPS_JSON" \
    --outcomes "$OUTCOME" \
    --out "${TABLES}/aki_ddi_ate__${OUTCOME}.csv"

echo
echo "=== triple whammy: ${OUTCOME} ==="
python -u scripts/aki_ddi/run_triple_analysis.py \
    --cohort "$COHORT" --groups "$GROUPS_JSON" \
    --outcomes "$OUTCOME" \
    --out "${TABLES}/aki_triple_ate__${OUTCOME}.csv"

echo "outcome=${OUTCOME} finished=$(date)"
