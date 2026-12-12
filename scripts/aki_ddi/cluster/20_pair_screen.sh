#!/usr/bin/env bash
# The all-pairs interaction screen, submitted end to end (login node), in its
# own tables directory so the main results are untouched:
#
#   python scripts/aki_ddi/screen_pairs.py                     # once: which pairs can be screened
#   bash scripts/aki_ddi/cluster/20_pair_screen.sh             # seeds 42-46, every screenable pair
#   SEEDS=42 bash scripts/aki_ddi/cluster/20_pair_screen.sh    # one seed, for a first look
#   SEEDS="43 44 45 46" ENS_SEEDS="42 43 44 45 46" bash scripts/aki_ddi/cluster/20_pair_screen.sh
#                                                              # the other four seeds, later
#   SCREEN_VARIANT=pretrained bash scripts/aki_ddi/cluster/20_pair_screen.sh
#                                                              # every transformer from the
#                                                              # pretrained encoder (22_pretrained.sh)
#
# SCREEN_VARIANT=pretrained runs the same pairs with the fine-tuning options of pretrained_args
# (tx_targets.sh), into tables_screen_pretrained and its own heads directories (tx_heads_screen_
# pretrained...), so the screen from scratch stays as it is; set it for every submission and
# collect step of that variant.
#
# Every pair in aki_ddi_screen_targets.txt runs as the pre-specified pairs do: same model, folds,
# seeds and outcomes (with the negative controls), on the overlap population
# (--max_frac_trimmed 1).
#  1. job 10 once per seed (GPU): heads in $AKI_DDI_CACHE/tx_heads_screen[_seed<S>]
#  2. job 15 once every seed has succeeded (CPU): the ensemble over ENS_SEEDS (default SEEDS)
#  3. job 13 once the ensemble has succeeded (CPU): AIPW on the same patients
#
# Then, when step 3 has finished (TS = $AKI_DDI_OUT/paper_outputs/tables_screen):
#   python scripts/aki_ddi/ensemble_seeds.py --collect --tables $TS
#   python scripts/aki_ddi/merge_results.py --tables $TS
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens --tables $TS
#   python scripts/aki_ddi/compare_methods.py --tables $TS --kind pairs > logs/compare_methods_screen.txt
#   python scripts/aki_ddi/screen_summary.py --tables $TS     # the short report
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
case "${SCREEN_VARIANT:-}" in
    "") SUFFIX="" ;;
    pretrained) SUFFIX="_pretrained" ;;
    *) echo "SCREEN_VARIANT must be unset or pretrained, not '$SCREEN_VARIANT'" >&2; exit 1 ;;
esac
TS="$AKI_DDI_OUT/paper_outputs/tables_screen$SUFFIX"
mkdir -p "$TS"
# Array task N is line N of the pair list, so the list is frozen in the tables directory at the
# first submission: later seeds and the ensemble see the same pairs even if screen_pairs.py reruns.
# A variant takes the screen's own frozen list, so both screen exactly the same pairs.
if [ ! -f "$TS/screen_targets.txt" ]; then
    SRC="$AKI_DDI_OUT/paper_outputs/tables_screen/screen_targets.txt"
    [ -s "$SRC" ] || SRC="$AKI_DDI_OUT/aki_ddi_screen_targets.txt"
    [ -s "$SRC" ] || { echo "no pair list — run screen_pairs.py first" >&2; exit 1; }
    cp "$SRC" "$TS/screen_targets.txt"
fi
export SCREEN_TARGETS="$TS/screen_targets.txt" TX_TARGET_SET=screen
source scripts/aki_ddi/cluster/tx_targets.sh
VARIANT_ARGS=""
if [ -n "$SUFFIX" ]; then
    VARIANT_ARGS=$(pretrained_args)
    echo "fine-tuning from the pretrained encoder: $VARIANT_ARGS"
fi
LAST=$((${#TARGETS[@]} - 1))
echo "${#TARGETS[@]} pairs from $SCREEN_FILE"
NC="$AKI_DDI_OUT/aki_ddi_negative_controls.parquet"
GROUP_ARGS="--outcome_groups kidney_failure recovery"
[ -f "$NC" ] && GROUP_ARGS="$GROUP_ARGS negative_controls"
# The five common negative controls and their union (2026-11-25), once built (25_common_nc_build.slurm):
# every pair then has all eight for the bias calibration (analysis_plan §9).
[ -f "$AKI_DDI_OUT/aki_ddi_negative_controls_common.parquet" ] && GROUP_ARGS="$GROUP_ARGS negative_controls_common"
GROUP_ARGS="$GROUP_ARGS $(extra_files)"
heads_dir() { [ "$1" = 42 ] && echo "$AKI_DDI_CACHE/tx_heads_screen$SUFFIX" || echo "$AKI_DDI_CACHE/tx_heads_screen${SUFFIX}_seed$1"; }
SEEDS="${SEEDS:-42 43 44 45 46}"
ids=()
for S in $SEEDS; do
    OUT="$TS/by_target_seed$S"
    [ "$S" = 42 ] && OUT="$TS/by_target"
    J=$(sbatch --parsable --array=0-"$LAST"%"${PER_SEED:-4}" \
        --export=ALL,TX_TARGET_SET=screen,TX_EXTRA_ARGS="$VARIANT_ARGS --tables $TS --seed $S --max_frac_trimmed 1 --save_heads --heads_dir $(heads_dir "$S") --out_dir $OUT $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
dirs=()
for S in ${ENS_SEEDS:-$SEEDS}; do dirs+=("$(heads_dir "$S")"); done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
ENS="--tables $TS --heads_dirs ${dirs[*]} --ens_dir $AKI_DDI_CACHE/tx_heads_screen${SUFFIX}_ensemble --max_frac_trimmed 1"
E=$(sbatch --parsable --dependency="$DEP" --array=0-"$LAST"%16 --export=ALL,TX_TARGET_SET=screen,ENS_EXTRA_ARGS="$ENS" \
    scripts/aki_ddi/cluster/15_ensemble_array.slurm)
echo "ensemble over seeds ${ENS_SEEDS:-$SEEDS} (after the seeds above): job $E"
SP="--heads_dir $AKI_DDI_CACHE/tx_heads_screen${SUFFIX}_ensemble --tag ens --tables $TS --max_frac_trimmed 1"
A=$(sbatch --parsable --dependency="afterok:$E" --array=0-"$LAST"%16 --export=ALL,TX_TARGET_SET=screen,SAMEPOP_EXTRA_ARGS="$SP" \
    scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "AIPW on the same patients (after the ensemble): job $A"
