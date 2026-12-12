#!/usr/bin/env bash
# The dose-aware analysis, submitted end to end (login node), in its own tables directory so the
# main results are untouched:
#
#   bash scripts/aki_ddi/cluster/19_dose_aware.sh           # seeds 42-46, all 32 targets
#   DOSE_AWARE_VARIANT=pretrained bash scripts/aki_ddi/cluster/19_dose_aware.sh
#       # the same, every model fine-tuned from the dose-weighted pretrained encoder
#       # (PRETRAIN_VARIANT=dose 21_pretrain_transformer.slurm) into tables_dose_pretrained and the
#       # tx_heads_dose_pre... directories. Its decision is against the primary (pretrained) analysis:
#       #   python scripts/aki_ddi/compare_variants.py --main $AKI_DDI_OUT/paper_outputs/tables_pretrained \
#       #       --variant $TD --label dose-aware-pretrained
#
# The transformer weights medication tokens by recorded dose (--dose_tokens, sequences_dose from
# 18_dose_inputs.slurm task 1) and AIPW adjusts for the other classes' doses
# (--dose_covariates); the target's own dose reaches neither. Everything else is the main
# analysis: same targets, folds, seeds, trimming (pairs on their overlap population).
#  1. job 10 once per seed (GPU): heads in $AKI_DDI_CACHE/tx_heads_dose[_seed<S>]
#  2. job 15 once every seed has succeeded (CPU): the ensemble, singles and pairs apart
#  3. job 13 once the ensemble has succeeded (CPU): AIPW with dose covariates, same patients
#
# Then, when step 3 has finished (TD = $AKI_DDI_OUT/paper_outputs/tables_dose):
#   python scripts/aki_ddi/ensemble_seeds.py --collect --tables $TD
#   python scripts/aki_ddi/merge_results.py --tables $TD
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens --tables $TD
#   python scripts/aki_ddi/compare_methods.py --tables $TD
#   python scripts/aki_ddi/compare_variants.py        # negative-control bias, main vs dose-aware
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
export TX_TARGET_SET=main
source scripts/aki_ddi/cluster/tx_targets.sh
SEQ="$AKI_DDI_OUT/sequences_dose"
[ -f "$SEQ/med.npz" ] || { echo "no $SEQ — run 18_dose_inputs.slurm (task 1) first" >&2; exit 1; }
case "${DOSE_AWARE_VARIANT:-}" in
    "") SUFFIX=""; TD="$AKI_DDI_OUT/paper_outputs/tables_dose"; PRE="" ;;
    pretrained)
        SUFFIX="_pre"; TD="$AKI_DDI_OUT/paper_outputs/tables_dose_pretrained"
        PRE="$(pretrained_args "$AKI_DDI_OUT/transformer/pretrained_dose") "
        echo "fine-tuning from the dose-weighted pretrained encoder into $TD: $PRE" ;;
    *) echo "DOSE_AWARE_VARIANT must be unset or pretrained, not '$DOSE_AWARE_VARIANT'" >&2; exit 1 ;;
esac
mkdir -p "$TD"
NC="$AKI_DDI_OUT/aki_ddi_negative_controls.parquet"
GROUP_ARGS="--outcome_groups kidney_failure recovery"
[ -f "$NC" ] && GROUP_ARGS="$GROUP_ARGS negative_controls"
GROUP_ARGS="$GROUP_ARGS $(extra_files)"
ids=()
dirs=()
for S in ${SEEDS:-42 43 44 45 46}; do
    if [ "$S" = 42 ]; then
        HEADS="$AKI_DDI_CACHE/tx_heads_dose$SUFFIX"; OUT="$TD/by_target"
    else
        HEADS="$AKI_DDI_CACHE/tx_heads_dose${SUFFIX}_seed$S"; OUT="$TD/by_target_seed$S"
    fi
    dirs+=("$HEADS")
    J=$(sbatch --parsable --array=0-31%"${PER_SEED:-4}" \
        --export=ALL,TX_TARGET_SET=main,TX_EXTRA_ARGS="$PRE--dose_tokens --seq_dir $SEQ --tables $TD --seed $S --save_heads --heads_dir $HEADS --out_dir $OUT $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
ENS="--tables $TD --heads_dirs ${dirs[*]} --ens_dir $AKI_DDI_CACHE/tx_heads_dose${SUFFIX}_ensemble"
E1=$(sbatch --parsable --dependency="$DEP" --array=0-20 --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS" \
     scripts/aki_ddi/cluster/15_ensemble_array.slurm)
E2=$(sbatch --parsable --dependency="$DEP" --array=21-31 \
     --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS --max_frac_trimmed 1" scripts/aki_ddi/cluster/15_ensemble_array.slurm)
echo "ensemble (after all seeds): singles job $E1, pairs job $E2"
SP="--heads_dir $AKI_DDI_CACHE/tx_heads_dose${SUFFIX}_ensemble --tag ens --tables $TD --dose_covariates"
A1=$(sbatch --parsable --dependency="afterok:$E1" --array=0-20 --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP" \
     scripts/aki_ddi/cluster/13_same_population_array.slurm)
A2=$(sbatch --parsable --dependency="afterok:$E2" --array=21-31 \
     --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP --max_frac_trimmed 1" scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "AIPW with dose covariates on the same patients (after the ensemble): singles job $A1, pairs job $A2"
