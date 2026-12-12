#!/usr/bin/env bash
#SBATCH --job-name=aki-negctl
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-negctl-%j.out
#SBATCH --error=logs/aki-negctl-%j.out
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#
# Negative-control outcomes (codes.NEGATIVE_CONTROL_PREFIXES): seborrheic keratosis, ingrown
# nail, lipoma -- conditions no studied drug should change. Scans the AKI extract's
# diagnosis.csv for them (resumable), labels them beside the cohort without rewriting it
# (build_negative_controls.py), then estimates every single drug's "effect" on them with the
# engineered and Phi adjustment sets. Anything clearly non-zero is leftover confounding.
#
#   sbatch scripts/aki_ddi/cluster/12_negative_controls.slurm
#   # then:
#   python scripts/aki_ddi/merge_results.py
#   python scripts/aki_ddi/summarize_results.py --outcome negative_controls --kind single
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research — export AKI_DDI_DATASET=aki_research and resubmit" >&2; exit 1; }

NC="${AKI_DDI_OUT}/aki_ddi_negative_controls.parquet"
GROUPS_JSON="${AKI_DDI_OUT}/aki_ddi_ingredient_groups.json"
TABLES="${AKI_DDI_OUT}/paper_outputs/tables/by_outcome"
PHI="${AKI_DDI_OUT}/transformer/${TX_OUTCOME:-kidney_failure}/phi.npz"
OUTS=(nc_seborrheic_keratosis nc_ingrown_nail nc_lipoma)
mkdir -p "$TABLES"

echo "host=$(hostname) started=$(date)"
python -u scripts/aki_ddi/extract_raw_subsets.py --only negative_controls
python -u scripts/aki_ddi/build_negative_controls.py --out "$NC"
python -u scripts/aki_ddi/run_single_drug.py --groups "$GROUPS_JSON" --extra_outcomes "$NC" \
    --outcomes "${OUTS[@]}" --out "${TABLES}/aki_single_ate__negative_controls.csv"
if [ -f "$PHI" ]; then
    python -u scripts/aki_ddi/run_single_drug.py --groups "$GROUPS_JSON" --extra_outcomes "$NC" \
        --phi "$PHI" --outcomes "${OUTS[@]}" --out "${TABLES}/aki_single_ate_phi__negative_controls.csv"
fi
echo "finished=$(date)"
