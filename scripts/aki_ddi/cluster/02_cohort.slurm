#!/usr/bin/env bash
#SBATCH --job-name=aki-cohort
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-cohort-%j.out
#SBATCH --error=logs/aki-cohort-%j.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#
# Step 2: assemble the AKI cohort — index dates, outcomes, covariates, KDIGO staging,
# exposures and dose features.
#
#   sbatch scripts/aki_ddi/cluster/02_cohort.slurm
#
# Memory is the thing to watch here, not time. Unlike the streaming extract, this step loads
# the diagnosis, medication and lab caches into memory at once and merges against them.
#
# 256 GB is sized from measurement. On the AKI Research Network (1.85M patients) the caches
# rest at 49 GB once low-cardinality columns are dictionary-encoded, but the job peaked at
# 180 GB MaxRSS — the merges, not the loaded data, set the peak. 256 GB leaves ~40% headroom
# and schedules far more readily than the 600 GB first requested. A larger dataset will need
# more; if this OOMs, raise --mem rather than changing code (nodes carry 772 GB).
set -euo pipefail

cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh

echo "host=$(hostname) mem=${SLURM_MEM_PER_NODE:-?}M started=$(date)"

# Groups were already built in step 0 (the medication scan filters on them), so this step
# just consumes that file.
# --systemic_only since 2026-11-26: eye drops, creams and inhalers are not exposure.
python -u scripts/aki_ddi/build_aki_cohort.py --systemic_only \
    --groups "${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json" \
    --out "${AKI_DDI_OUT}/aki_ddi_cohort.parquet"

echo "finished=$(date)"
echo "next: sbatch scripts/aki_ddi/cluster/03_analysis_array.slurm   (NOT 03_analysis.slurm at this scale)"
