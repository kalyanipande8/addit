#!/usr/bin/env bash
# The main analysis again, every transformer starting from the encoder pretrained on the whole
# cohort (21_pretrain_transformer.slurm), submitted end to end (login node) into its own tables
# directory so the main results are untouched:
#
#   bash scripts/aki_ddi/cluster/22_pretrained.sh           # seeds 42-46, all 32 targets
#
# Same targets, outcomes, folds, seeds and trimming as the main analysis (pairs on their overlap
# population); only the transformer's start and training differ (pretrained_args in
# tx_targets.sh). AIPW is refitted on the same patients as in the main analysis.
#  1. job 10 once per seed (GPU): heads in $AKI_DDI_CACHE/tx_heads_pre[_seed<S>]
#  2. job 15 once every seed has succeeded (CPU): the ensemble, singles and pairs apart
#  3. job 13 once the ensemble has succeeded (CPU): AIPW on the same patients
#
# Then, when step 3 has finished (TP = $AKI_DDI_OUT/paper_outputs/tables_pretrained):
#   python scripts/aki_ddi/ensemble_seeds.py --collect --tables $TP
#   python scripts/aki_ddi/merge_results.py --tables $TP
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens --tables $TP
#   python scripts/aki_ddi/compare_methods.py --tables $TP
#   python scripts/aki_ddi/compare_variants.py --variant $TP --label pretrained   # the decision
# The decision rule is the dose-aware analysis's, fixed before the run: the pretrained analysis
# becomes primary only if the transformer's mean absolute negative-control effect, over single
# drugs and pairs, is the smaller.
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
export TX_TARGET_SET=main
source scripts/aki_ddi/cluster/tx_targets.sh
PRE=$(pretrained_args)
TP="$AKI_DDI_OUT/paper_outputs/tables_pretrained"
mkdir -p "$TP"
NC="$AKI_DDI_OUT/aki_ddi_negative_controls.parquet"
GROUP_ARGS="--outcome_groups kidney_failure recovery"
[ -f "$NC" ] && GROUP_ARGS="$GROUP_ARGS negative_controls"
# The five common negative controls and their union (2026-11-25), once built (25_common_nc_build.slurm):
# every pair then has all eight for the bias calibration (analysis_plan §9).
[ -f "$AKI_DDI_OUT/aki_ddi_negative_controls_common.parquet" ] && GROUP_ARGS="$GROUP_ARGS negative_controls_common"
GROUP_ARGS="$GROUP_ARGS $(extra_files)"
echo "fine-tuning: $PRE"
ids=()
dirs=()
for S in ${SEEDS:-42 43 44 45 46}; do
    if [ "$S" = 42 ]; then
        HEADS="$AKI_DDI_CACHE/tx_heads_pre"; OUT="$TP/by_target"
    else
        HEADS="$AKI_DDI_CACHE/tx_heads_pre_seed$S"; OUT="$TP/by_target_seed$S"
    fi
    dirs+=("$HEADS")
    J=$(sbatch --parsable --array=0-31%"${PER_SEED:-4}" \
        --export=ALL,TX_TARGET_SET=main,TX_EXTRA_ARGS="$PRE --tables $TP --seed $S --save_heads --heads_dir $HEADS --out_dir $OUT $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
ENS="--tables $TP --heads_dirs ${dirs[*]} --ens_dir $AKI_DDI_CACHE/tx_heads_pre_ensemble"
E1=$(sbatch --parsable --dependency="$DEP" --array=0-20 --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS" \
     scripts/aki_ddi/cluster/15_ensemble_array.slurm)
E2=$(sbatch --parsable --dependency="$DEP" --array=21-31 \
     --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS --max_frac_trimmed 1" scripts/aki_ddi/cluster/15_ensemble_array.slurm)
echo "ensemble (after all seeds): singles job $E1, pairs job $E2"
SP="--heads_dir $AKI_DDI_CACHE/tx_heads_pre_ensemble --tag ens --tables $TP"
A1=$(sbatch --parsable --dependency="afterok:$E1" --array=0-20 --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP" \
     scripts/aki_ddi/cluster/13_same_population_array.slurm)
A2=$(sbatch --parsable --dependency="afterok:$E2" --array=21-31 \
     --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP --max_frac_trimmed 1" scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "AIPW on the same patients (after the ensemble): singles job $A1, pairs job $A2"
