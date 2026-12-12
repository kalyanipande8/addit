#!/usr/bin/env bash
# New heart failure as an outcome, in the primary (pretrained) analysis, submitted end to end
# (login node). Builds the outcome file first if it is missing:
#
#   bash scripts/aki_ddi/cluster/23_heart_failure.sh        # seeds 42-46, all 32 targets
#
# Heart failure (hf, hf_cs, hf_or_death; build_hf_outcome.py) is a first I50/428 code in days
# 90-820, the long-term window kidney failure uses, among patients without one through day 90.
# Only the heart_failure outcome group is trained: every other outcome is already in
# tables_pretrained, so this run writes to its own tables directory and heads directories
# (tx_heads_hf_pre...) and the primary results are untouched. Same targets, encoder, fine-tuning,
# folds, seeds and trimming as 22_pretrained.sh, except the targets analysed only in patients
# who already have heart failure (MRA and RAAS:MRA, run_ddi_analysis.INDICATED): no one in them
# is at risk of new heart failure, so they save no heads, and the ensemble would fail on them and
# hold every AIPW job behind it. They are left out of all three arrays.
#  1. job 10 once per seed (GPU)
#  2. job 15 once every seed has succeeded (CPU): the ensemble, singles and pairs apart
#  3. job 13 once the ensemble has succeeded (CPU): AIPW on the same patients
#
# Then, when step 3 has finished (TH = $AKI_DDI_OUT/paper_outputs/tables_hf_pretrained):
#   python scripts/aki_ddi/ensemble_seeds.py --collect --tables $TH
#   python scripts/aki_ddi/merge_results.py --tables $TH
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens --tables $TH
#   python scripts/aki_ddi/compare_methods.py --tables $TH > logs/compare_methods_hf_pretrained.txt
#   python scripts/aki_ddi/print_results.py --tables $TH --outcomes hf hf_cs hf_or_death
# The negative controls for these targets are the primary analysis's (tables_pretrained).
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
HF="$AKI_DDI_OUT/aki_ddi_hf_outcomes.parquet"
if [ ! -f "$HF" ]; then
    echo "building $HF ..."
    python -u scripts/aki_ddi/build_hf_outcome.py --out "$HF"
fi
export TX_TARGET_SET=main
source scripts/aki_ddi/cluster/tx_targets.sh
PRE=$(pretrained_args)
TH="$AKI_DDI_OUT/paper_outputs/tables_hf_pretrained"
mkdir -p "$TH"
# Array indices of the targets to run (TARGETS order, as job 10 reads it), singles and pairs apart
read -r SINGLES PAIRS < <(python - "${TARGETS[@]}" <<'PY'
import sys
sys.path.insert(0, "scripts/aki_ddi")
from run_ddi_analysis import indicated_population
singles, pairs, skipped = [], [], []
for i, t in enumerate(sys.argv[1:]):
    drugs = t.split(":")
    if indicated_population(drugs) == "heart_failure":
        skipped.append(t)
        continue
    (pairs if len(drugs) > 1 else singles).append(str(i))
print(f"left out (heart-failure population): {' '.join(skipped)}", file=sys.stderr)
print(",".join(singles), ",".join(pairs))
PY
)
[ -n "$SINGLES" ] && [ -n "$PAIRS" ] || { echo "could not list the targets" >&2; exit 1; }
echo "singles: tasks $SINGLES"
echo "pairs:   tasks $PAIRS"
GROUP_ARGS="--outcome_groups heart_failure $(extra_files)"
case "$GROUP_ARGS" in
    *aki_ddi_hf_outcomes.parquet*) ;;
    *) echo "extra_files does not list $HF — git pull first" >&2; exit 1 ;;
esac
echo "fine-tuning: $PRE"
ids=()
dirs=()
for S in ${SEEDS:-42 43 44 45 46}; do
    if [ "$S" = 42 ]; then
        HEADS="$AKI_DDI_CACHE/tx_heads_hf_pre"; OUT="$TH/by_target"
    else
        HEADS="$AKI_DDI_CACHE/tx_heads_hf_pre_seed$S"; OUT="$TH/by_target_seed$S"
    fi
    dirs+=("$HEADS")
    J=$(sbatch --parsable --array="$SINGLES,$PAIRS%${PER_SEED:-4}" \
        --export=ALL,TX_TARGET_SET=main,TX_EXTRA_ARGS="$PRE --tables $TH --seed $S --save_heads --heads_dir $HEADS --out_dir $OUT $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
ENS="--tables $TH --heads_dirs ${dirs[*]} --ens_dir $AKI_DDI_CACHE/tx_heads_hf_pre_ensemble"
E1=$(sbatch --parsable --dependency="$DEP" --array="$SINGLES" --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS" \
     scripts/aki_ddi/cluster/15_ensemble_array.slurm)
E2=$(sbatch --parsable --dependency="$DEP" --array="$PAIRS" \
     --export=ALL,TX_TARGET_SET=main,ENS_EXTRA_ARGS="$ENS --max_frac_trimmed 1" scripts/aki_ddi/cluster/15_ensemble_array.slurm)
echo "ensemble (after all seeds): singles job $E1, pairs job $E2"
SP="--heads_dir $AKI_DDI_CACHE/tx_heads_hf_pre_ensemble --tag ens --tables $TH"
A1=$(sbatch --parsable --dependency="afterok:$E1" --array="$SINGLES" --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP" \
     scripts/aki_ddi/cluster/13_same_population_array.slurm)
A2=$(sbatch --parsable --dependency="afterok:$E2" --array="$PAIRS" \
     --export=ALL,TX_TARGET_SET=main,SAMEPOP_EXTRA_ARGS="$SP --max_frac_trimmed 1" scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "AIPW on the same patients (after the ensemble): singles job $A1, pairs job $A2"
