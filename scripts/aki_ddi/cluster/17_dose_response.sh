#!/usr/bin/env bash
# Dose-response of the transformer estimator, submitted end to end (run on the login node):
#
#   bash scripts/aki_ddi/cluster/17_dose_response.sh           # seeds 42-46, as the main ensemble
#   SEEDS="42 43" PER_SEED=8 bash scripts/aki_ddi/cluster/17_dose_response.sh
#   DOSE_SET=pair_dose bash scripts/aki_ddi/cluster/17_dose_response.sh   # dose x drug targets
#   DOSE_TASKS=8 bash scripts/aki_ddi/cluster/17_dose_response.sh          # only these tasks (e.g. 8, 3,8 or 0-7)
#   DOSE_VARIANT=pretrained bash scripts/aki_ddi/cluster/17_dose_response.sh             # from the
#   DOSE_VARIANT=pretrained DOSE_SET=pair_dose bash scripts/aki_ddi/cluster/17_dose_response.sh  # pretrained encoder
#
# DOSE_VARIANT=pretrained fine-tunes every model from the encoder pretrained on the whole cohort
# (pretrained_args in tx_targets.sh, as 22_pretrained.sh does) into the primary analysis's
# tables_pretrained and its heads directories (tx_heads_pre...), so the dose results from scratch
# stay as they are; then add --tables $AKI_DDI_OUT/paper_outputs/tables_pretrained to every collect
# step below. Unset, the script runs exactly as before.
#
# DOSE_SET=dose (default), tx_targets.sh DOSE_TARGETS: high versus low use among the class's
# users, by recorded strength (users with a parseable strength only) and by number of fills
# (every user). DOSE_SET=pair_dose, PAIR_DOSE_TARGETS: A@dose:B, B's effect at high minus low
# dose of A among A's users with a strength. run_transformer_causal.py explains both.
#  1. job 10 once per seed with TX_TARGET_SET=$DOSE_SET (GPU), saving each seed's heads beside
#     the main targets' (seed 42 in $AKI_DDI_CACHE/tx_heads, others in tx_heads_seed<S>)
#  2. job 15 over the same targets once every seed has succeeded (CPU): the seed ensemble
#  3. job 13 over the same targets once the ensemble has succeeded (CPU): AIPW on the same
#     targets, on its own overlap population and on the patients both methods keep
#
# Then, when step 3 has finished:
#   python scripts/aki_ddi/ensemble_seeds.py --collect && python scripts/aki_ddi/merge_results.py
#   python scripts/aki_ddi/compare_same_population.py --collect --tag ens
#   python scripts/aki_ddi/compare_methods.py --kind $DOSE_SET && python scripts/aki_ddi/te_performance.py
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
DOSE_SET="${DOSE_SET:-dose}"
case "$DOSE_SET" in
  dose|pair_dose) ;;
  *) echo "DOSE_SET must be dose or pair_dose, not '$DOSE_SET'" >&2; exit 1 ;;
esac
export TX_TARGET_SET="$DOSE_SET"
source scripts/aki_ddi/cluster/tx_targets.sh
case "${DOSE_VARIANT:-}" in
    "") SUFFIX=""; TABLES="$AKI_DDI_OUT/paper_outputs/tables"; PRE="" ;;
    pretrained)
        SUFFIX="_pre"; TABLES="$AKI_DDI_OUT/paper_outputs/tables_pretrained"
        PRE="$(pretrained_args) --tables $TABLES "
        echo "fine-tuning from the pretrained encoder into $TABLES: $PRE" ;;
    *) echo "DOSE_VARIANT must be unset or pretrained, not '$DOSE_VARIANT'" >&2; exit 1 ;;
esac
LAST=$(( ${#TARGETS[@]} - 1 ))
# DOSE_TASKS picks array tasks (Slurm syntax: 8, 3,8 or 0-7), so new targets can run without
# retraining finished ones; GPU training is not bit-reproducible, so a rerun would move them.
TASKS="${DOSE_TASKS:-0-$LAST}"
SELECTED=()
IFS=',' read -ra _parts <<< "$TASKS"
for p in "${_parts[@]}"; do
    if [[ "$p" == *-* ]]; then SELECTED+=($(seq "${p%-*}" "${p#*-}")); else SELECTED+=("$p"); fi
done
for i in "${SELECTED[@]}"; do
    [[ "$i" =~ ^[0-9]+$ ]] && (( i <= LAST )) || { echo "DOSE_TASKS: '$i' is not one of the tasks 0-$LAST" >&2; exit 1; }
done
RUN=()
for i in "${SELECTED[@]}"; do RUN+=("${TARGETS[$i]}"); done
echo "tasks $TASKS: ${RUN[*]}"
# Before submitting: does the cohort carry every target's column, and how are the users split?
python - "${RUN[@]}" <<'PY'
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "scripts/aki_ddi")
from run_transformer_causal import DOSE_MODES, analysis_arms, parse_target, split_mode  # noqa: E402

path = os.path.join(os.environ["AKI_DDI_OUT"], "aki_ddi_cohort.parquet")
have = set(pq.read_schema(path).names)
need = {"cm_diabetes", "cm_heart_failure", "cm_cancer", "index_year"} & have
for t in sys.argv[1:]:
    for element in parse_target(t):
        g, mode = split_mode(element) if "@" in element else (element, None)
        need.add(f"exp_{g}")
        if mode:
            need.add(f"{DOSE_MODES[mode]}_{g}")
extra = os.path.join(os.environ["AKI_DDI_OUT"], "aki_ddi_dose_categories.parquet")
from_extra = (need - have) & (set(pq.read_schema(extra).names) if os.path.exists(extra) else set())
if need - have - from_extra:
    sys.exit(f"the cohort has no {sorted(need - have - from_extra)}: rebuild it from an extract with strength, "
             "or write the dose categories first (18_dose_inputs.slurm)")
cohort = pd.read_parquet(path, columns=sorted(need - from_extra) + ["patient_id"])
if from_extra:
    cohort = cohort.merge(pd.read_parquet(extra, columns=["patient_id", *sorted(from_extra)]), on="patient_id", how="left")
print("  arms: [at or below, above] the median; for A@dose:B [00, 10, 01, 11], first drug's bit first")
for t in sys.argv[1:]:
    population, pop, arm, n_arms, info = analysis_arms(cohort, parse_target(t))
    print(f"  {t:24s} {population:14s} users {info['n_users']:>9,}  analysed {int(pop.sum()):>9,}  "
          f"split at {info['dose_split']:.3g}; patients per arm {np.bincount(arm[pop], minlength=n_arms).tolist()}")
PY
NC="$AKI_DDI_OUT/aki_ddi_negative_controls.parquet"
GROUP_ARGS="--outcome_groups kidney_failure recovery"
[ -f "$NC" ] && GROUP_ARGS="$GROUP_ARGS negative_controls"
GROUP_ARGS="$GROUP_ARGS $(extra_files)"
ids=()
dirs=()
for S in ${SEEDS:-42 43 44 45 46}; do
    if [ "$S" = 42 ]; then
        HEADS="$AKI_DDI_CACHE/tx_heads$SUFFIX"; OUT="$TABLES/by_target"
    else
        HEADS="$AKI_DDI_CACHE/tx_heads${SUFFIX}_seed$S"; OUT="$TABLES/by_target_seed$S"
    fi
    dirs+=("$HEADS")
    J=$(sbatch --parsable --array="$TASKS"%"${PER_SEED:-4}" \
        --export=ALL,TX_TARGET_SET=$DOSE_SET,TX_EXTRA_ARGS="$PRE--seed $S --save_heads --heads_dir $HEADS --out_dir $OUT $GROUP_ARGS" \
        scripts/aki_ddi/cluster/10_transformer_causal_array.slurm)
    ids+=("$J")
    echo "seed $S: job $J"
done
DEP="afterok:$(IFS=:; echo "${ids[*]}")"
# Unset DOSE_VARIANT keeps the ensemble's own defaults (the main heads directories and tables), as before.
ENS_EXPORT="ALL,TX_TARGET_SET=$DOSE_SET"
[ -n "$SUFFIX" ] && ENS_EXPORT="$ENS_EXPORT,ENS_EXTRA_ARGS=--tables $TABLES --heads_dirs ${dirs[*]} --ens_dir $AKI_DDI_CACHE/tx_heads${SUFFIX}_ensemble"
E=$(sbatch --parsable --dependency="$DEP" --array="$TASKS" --export="$ENS_EXPORT" \
    scripts/aki_ddi/cluster/15_ensemble_array.slurm)
echo "ensemble (after all seeds): job $E"
SP="--heads_dir $AKI_DDI_CACHE/tx_heads${SUFFIX}_ensemble --tag ens"
[ -n "$SUFFIX" ] && SP="$SP --tables $TABLES"
A=$(sbatch --parsable --dependency="afterok:$E" --array="$TASKS" \
    --export=ALL,TX_TARGET_SET=$DOSE_SET,SAMEPOP_EXTRA_ARGS="$SP" \
    scripts/aki_ddi/cluster/13_same_population_array.slurm)
echo "AIPW on the same targets (after the ensemble): job $A"
