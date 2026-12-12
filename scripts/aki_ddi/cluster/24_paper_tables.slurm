#!/usr/bin/env bash
#SBATCH --job-name=aki-papertab
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-papertab-%j.out
#SBATCH --error=logs/aki-papertab-%j.out
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#
# Aggregate tables for the paper (paper_tables.py), all into tables_pretrained:
#   table1.csv                     the cohort at baseline and its outcomes
#   pair_overlap.csv / _balance    whom each drug-pair estimate of the primary analysis applies
#                                  to (arms before/after trimming, kept vs trimmed patients) and
#                                  covariate balance after weighting (tx_heads_pre_ensemble)
#   pair_overlap_hf.csv / _balance the same for the heart-failure run (tx_heads_hf_pre_ensemble)
# CPU only; it reads the saved ensemble heads, so run it only after the ensembles of 22_pretrained.sh
# and 23_heart_failure.sh have finished (--expect_pairs refuses partial heads).
#
#   sbatch scripts/aki_ddi/cluster/24_paper_tables.slurm
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research" >&2; exit 1; }
TP="$AKI_DDI_OUT/paper_outputs/tables_pretrained"
echo "host=$(hostname) started=$(date)"
python -u scripts/aki_ddi/paper_tables.py --tables "$TP" --expect_pairs 11
[ -d "$AKI_DDI_CACHE/tx_heads_hf_pre_ensemble" ] || { echo "no heart-failure ensemble heads yet" >&2; exit 1; }
python -u scripts/aki_ddi/paper_tables.py --tables "$TP" --skip table1 --tag hf --expect_pairs 10 \
    --heads_dir "$AKI_DDI_CACHE/tx_heads_hf_pre_ensemble"
echo "finished=$(date)"
