#!/usr/bin/env bash
# Seed ensemble of the transformer estimator, submitted end to end (run on the login node):
#
#   bash scripts/aki_ddi/cluster/14_seed_ensemble.sh           # seeds 43-46; seed 42 is the main run
#   SEEDS="43 44" PER_SEED=8 bash scripts/aki_ddi/cluster/14_seed_ensemble.sh
#
#  1. job 10 once per extra seed (GPU; each seed's 32 targets, PER_SEED at a time), saving its
#     cross-fitted heads to $AKI_DDI_CACHE/tx_heads_seed<S> and its tables to by_target_seed<S>
#  2. 15_ensemble_array.slurm once every seed has succeeded (CPU): heads averaged per patient,
#     ensemble estimates whose intervals include the seed-to-seed spread
#  3. 13_same_population_array.slurm on the ensemble (CPU): transformer vs AIPW on the same
#     patients, with both methods' outcome and propensity models scored (nuisance_metrics.py)
#
# Then, when step 3 has finished:
#   python scripts/aki_ddi/ensemble_seeds.py --collect && python scripts/aki_ddi/merge_results.py
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens
#   python scripts/aki_ddi/compare_methods.py && python scripts/aki_ddi/effect_scores.py
#   python scripts/aki_ddi/te_performance.py
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
[ -d "$AKI_DDI_CACHE/tx_heads" ] || { echo "no $AKI_DDI_CACHE/tx_heads — run job 10 with --save_heads for seed 42 first" >&2; exit 1; }
source scripts/aki_ddi/cluster/tx_targets.sh   # extra_files
NC="$AKI_DDI_OUT/aki_ddi_negative_controls.parquet"
GROUP_ARGS="--outcome_groups kidney_failure recovery"
[ -f "$NC" ] && GROUP_ARGS="$GROUP_ARGS negative_controls"
GROUP_ARGS="$GROUP_ARGS $(extra_files)"
TABLES="$AKI_DDI_OUT/paper_outputs/tables"
ids=()
for S in ${SEEDS:-43 44 45 46}; do
    J=$(sbatch --parsable --array=0-31%"${PER_SEED:-4}" \
        --export=ALL,TX_EXTRA_ARGS="--seed $S --save_heads --heads_dir $AKI_DDI_CACHE/tx_heads_seed$S --out_dir $TABLES/by_target_seed$S $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
E=$(sbatch --parsable --dependency="$DEP" scripts/aki_ddi/cluster/15_ensemble_array.slurm)
echo "ensemble (after all seeds): job $E"
P=$(sbatch --parsable --dependency="afterok:$E" \
    --export=ALL,SAMEPOP_EXTRA_ARGS="--heads_dir $AKI_DDI_CACHE/tx_heads_ensemble --tag ens" \
    scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "same-population comparison on the ensemble (after the ensemble): job $P"
