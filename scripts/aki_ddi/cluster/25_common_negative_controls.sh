#!/usr/bin/env bash
# The common negative controls in the primary (pretrained) analysis, submitted end to end
# (login node):
#
#   bash scripts/aki_ddi/cluster/25_common_negative_controls.sh            # the 11 pairs, seeds 42-46
#   WITH_SINGLES=1 bash scripts/aki_ddi/cluster/25_common_negative_controls.sh   # and the 21 single drugs
#
# Why: the three original negative controls occur in about 1% of patients and renal
# non-recovery in about a quarter, so they cannot tell whether the bias left after adjustment is
# a fixed number of percentage points (then RAAS + diuretic on non-recovery survives
# calibration) or a fixed share of the baseline risk (then it does not). These outcomes are
# commoner (codes.NEGATIVE_CONTROL_COMMON_PREFIXES, chosen 2026-11-25 before any estimate), so
# the pairs' estimates on them show which. Pairs only by default: the calibration is over pair
# estimates, and single-drug negative controls already fail for both methods.
#
#  0. 25_common_nc_build.slurm (CPU), unless the outcome file already exists: scan diagnosis.csv
#     and write aki_ddi_negative_controls_common.parquet
#  1. job 10 once per seed (GPU), after step 0: the negative_controls_common outcome group only,
#     fine-tuned from the pretrained encoder exactly as 22_pretrained.sh does
#  2. job 15 once every seed has succeeded (CPU): the ensemble
#  3. job 13 once the ensemble has succeeded (CPU): AIPW on the same patients
# Everything goes to its own tables and heads directories (tables_ncc_pretrained,
# tx_heads_ncc_pre...), so the primary results are untouched.
#
# Then, when step 3 has finished (TN = $AKI_DDI_OUT/paper_outputs/tables_ncc_pretrained):
#   grep -h "nc_.*at risk" logs/aki-ncbuild-*.out          # incidence of each outcome
#   python scripts/aki_ddi/ensemble_seeds.py --collect --tables $TN
#   python scripts/aki_ddi/merge_results.py --tables $TN
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens --tables $TN
#   python scripts/aki_ddi/compare_methods.py --tables $TN --kind pairs > logs/compare_methods_ncc_pretrained.txt
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
mkdir -p logs
export TX_TARGET_SET=main
source scripts/aki_ddi/cluster/tx_targets.sh
PRE=$(pretrained_args)
TN="$AKI_DDI_OUT/paper_outputs/tables_ncc_pretrained"
NCC="$AKI_DDI_OUT/aki_ddi_negative_controls_common.parquet"
mkdir -p "$TN"
grep -q aki_ddi_negative_controls_common.parquet scripts/aki_ddi/cluster/tx_targets.sh \
    && grep -q negative_controls_common scripts/aki_ddi/run_transformer_causal.py \
    || { echo "the code has no common negative controls yet — git pull first" >&2; exit 1; }

if [ -f "$NCC" ]; then
    echo "outcomes: $NCC exists, not rebuilt"
    AFTER_BUILD=""
else
    B=$(sbatch --parsable scripts/aki_ddi/cluster/25_common_nc_build.slurm)
    echo "outcomes: build job $B (scan diagnosis.csv, then label)"
    AFTER_BUILD="--dependency=afterok:$B"
fi

# Array indices of the targets to run (TARGETS order, as job 10 reads it), singles and pairs apart
read -r SINGLES PAIRS < <(python - "${TARGETS[@]}" <<'PY'
import sys
singles, pairs = [], []
for i, t in enumerate(sys.argv[1:]):
    (pairs if ":" in t else singles).append(str(i))
print(",".join(singles), ",".join(pairs))
PY
)
[ -n "$SINGLES" ] && [ -n "$PAIRS" ] || { echo "could not list the targets" >&2; exit 1; }
if [ "${WITH_SINGLES:-0}" = 1 ]; then RUN="$SINGLES,$PAIRS"; else RUN="$PAIRS"; SINGLES=""; fi
echo "pairs:   tasks $PAIRS"
[ -n "$SINGLES" ] && echo "singles: tasks $SINGLES"

# The outcome file may not exist yet, so job 10 is given it by name rather than by extra_files;
# jobs 15 and 13 pick it up through extra_files when they start.
GROUP_ARGS="--outcome_groups negative_controls_common --extra_outcomes $NCC"
echo "fine-tuning: $PRE"
ids=()
dirs=()
for S in ${SEEDS:-42 43 44 45 46}; do
    if [ "$S" = 42 ]; then
        HEADS="$AKI_DDI_CACHE/tx_heads_ncc_pre"; OUT="$TN/by_target"
    else
        HEADS="$AKI_DDI_CACHE/tx_heads_ncc_pre_seed$S"; OUT="$TN/by_target_seed$S"
    fi
    dirs+=("$HEADS")
    J=$(sbatch --parsable ${AFTER_BUILD:+"$AFTER_BUILD"} --array="$RUN%${PER_SEED:-4}" \
        --export=ALL,TX_TARGET_SET=main,TX_EXTRA_ARGS="$PRE --tables $TN --seed $S --save_heads --heads_dir $HEADS --out_dir $OUT $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
ENS="--tables $TN --heads_dirs ${dirs[*]} --ens_dir $AKI_DDI_CACHE/tx_heads_ncc_pre_ensemble"
SP="--heads_dir $AKI_DDI_CACHE/tx_heads_ncc_pre_ensemble --tag ens --tables $TN"
E2=$(sbatch --parsable --dependency="$DEP" --array="$PAIRS" \
     --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS --max_frac_trimmed 1" scripts/aki_ddi/cluster/15_ensemble_array.slurm)
A2=$(sbatch --parsable --dependency="afterok:$E2" --array="$PAIRS" \
     --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP --max_frac_trimmed 1" scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "pairs: ensemble job $E2, then AIPW on the same patients job $A2"
if [ -n "$SINGLES" ]; then
    E1=$(sbatch --parsable --dependency="$DEP" --array="$SINGLES" --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS" \
         scripts/aki_ddi/cluster/15_ensemble_array.slurm)
    A1=$(sbatch --parsable --dependency="afterok:$E1" --array="$SINGLES" --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP" \
         scripts/aki_ddi/cluster/13_same_population_array.slurm)
    echo "singles: ensemble job $E1, then AIPW on the same patients job $A1"
fi
