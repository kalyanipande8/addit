#!/usr/bin/env bash
#SBATCH --job-name=aki-ncbuild
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-ncbuild-%j.out
#SBATCH --error=logs/aki-ncbuild-%j.out
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#
# The common negative controls (codes.NEGATIVE_CONTROL_COMMON_PREFIXES: cataract, impacted
# cerumen, refraction disorders, tinea of the nail or foot, corns and callosities, and nc_any,
# a first code from any negative-control list). Scans diagnosis.csv for their codes
# (resumable: a resubmitted job continues where it stopped) and labels them beside the cohort,
# in aki_ddi_negative_controls_common.parquet. The log ends with each outcome's at-risk count
# and incidence. 25_common_negative_controls.sh submits this and runs the estimates after it.
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research — export AKI_DDI_DATASET=aki_research and resubmit" >&2; exit 1; }

NCC="${AKI_DDI_OUT}/aki_ddi_negative_controls_common.parquet"
echo "host=$(hostname) started=$(date)"
python -u scripts/aki_ddi/extract_raw_subsets.py --only negative_controls_common
# Written to a temporary name and moved into place, so no job ever joins a half-written file
python -u scripts/aki_ddi/build_negative_controls.py --set common --out "${NCC}.tmp"
mv "${NCC}.tmp" "$NCC"
echo "finished=$(date)"
