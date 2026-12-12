#!/usr/bin/env bash
#SBATCH --job-name=aki-analysis
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-analysis-%j.out
#SBATCH --error=logs/aki-analysis-%j.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#
# Step 3: the causal analyses — pairwise DDI, then the three-drug triple whammy.
#
#   sbatch scripts/aki_ddi/cluster/03_analysis.slurm
#
# This is the step the bigger dataset exists for. On 28,122 patients the triple-whammy
# three-way contrast had a minimum detectable effect of ~140% of baseline risk, which could
# not see an effect of the ~31% magnitude the literature reports for AKI incidence. Standard
# errors fall with sqrt(n), so a cohort several times larger is what makes that question
# answerable; nothing about the estimator changes.
#
# Cost scales with patients x pairs x outcomes, and each estimate cross-fits twice (once to
# find the overlap region, once to estimate inside it). The laptop did 15 pairs x 6 outcomes
# in ~25 minutes at 28k patients while contending with other jobs; 12h is generous headroom
# at 6-30x the cohort size.
set -euo pipefail

cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

# Not "GROUPS": bash reserves that name (the user's group IDs) and ignores assignments to it,
# so --groups would receive a numeric group ID instead of this path.
GROUPS_JSON="${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json"
COHORT="${AKI_DDI_OUT}/aki_ddi_cohort.parquet"
TABLES="${AKI_DDI_OUT}/paper_outputs/tables"
mkdir -p "$TABLES"

echo "host=$(hostname) started=$(date)"

echo "=== pairwise DDI ==="
python -u scripts/aki_ddi/run_ddi_analysis.py \
    --cohort "$COHORT" --groups "$GROUPS_JSON" \
    --out "${TABLES}/aki_ddi_ate.csv"

echo
echo "=== triple whammy (NSAID + RAAS + diuretic) ==="
python -u scripts/aki_ddi/run_triple_analysis.py \
    --cohort "$COHORT" --groups "$GROUPS_JSON" \
    --out "${TABLES}/aki_triple_ate.csv"

echo
python scripts/aki_ddi/summarize_results.py --csv "${TABLES}/aki_ddi_ate.csv" || true

echo "finished=$(date)"
