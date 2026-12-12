#!/usr/bin/env bash
# The pre-run review fixes of 2026-11-27, step 2 of 2 (login node): swap in the rebuilt cohort and
# sequences, then let the already-submitted rerun go.
#
#   bash scripts/aki_ddi/cluster/27_swap_v2.sh
#
# The rerun's jobs (26_full_rerun.sh) were put on hold before they started; they read the cohort,
# the drug classes, the sequences and the code at the moment each task starts, so after this swap
# and a git pull they run the fixed analysis, keeping their place in the queue. This script:
#  - refuses unless 27_rebuild_v2.slurm passed (aki_ddi_cohort.next.parquet.ok), the code is the
#    fixed one, and no analysis task is running;
#  - keeps the cohort and sequences in use as *_pre_2026-11-27 and moves the new ones in;
#  - cancels the prediction benchmark if it is still queued or running (it used the old
#    covariates) and submits it again;
#  - releases the held aki-* jobs.
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
STAMP=pre_2026-11-27
CO="$AKI_DDI_OUT/aki_ddi_cohort.parquet"
NEXT="$AKI_DDI_OUT/aki_ddi_cohort.next.parquet"
SEQ="$AKI_DDI_OUT/sequences"
SEQ_NEXT="$AKI_DDI_OUT/sequences_next"
[ -f "$NEXT.ok" ] || { echo "27_rebuild_v2.slurm has not passed (no $NEXT.ok): see logs/aki-rebuild2-*.out" >&2; exit 1; }
[ -f "$SEQ_NEXT/meta.json" ] || { echo "no $SEQ_NEXT — 27_rebuild_v2.slurm did not finish" >&2; exit 1; }
grep -q "MODEL_CAPS" scripts/aki_ddi/tx_data.py || { echo "the code is not the fixed one — git pull first" >&2; exit 1; }
RUNNING=$(squeue -u "$USER" -h -t R -o "%j" | grep -E '^aki-(txcausal|ensemble|samepop|papertab)' | sort | uniq -c || true)
[ -z "$RUNNING" ] || { echo "analysis tasks are running and read the files this moves:"; echo "$RUNNING"; exit 1; } >&2

echo "== swapping in the rebuilt cohort and sequences"
mv "$CO" "${CO%.parquet}_$STAMP.parquet"
mv "$NEXT" "$CO"
rm -f "$NEXT.ok"
mv "$SEQ" "${SEQ}_$STAMP"
mv "$SEQ_NEXT" "$SEQ"
echo "  cohort: $(basename "$CO") (old kept as $(basename "${CO%.parquet}_$STAMP.parquet"))"
echo "  sequences: $(basename "$SEQ") (old kept as $(basename "${SEQ}_$STAMP"))"

echo "== prediction benchmark"
OLD=$(squeue -u "$USER" -h -n aki-predbench -o "%i" | tr '\n' ' ')
[ -z "$OLD" ] || { scancel $OLD; echo "  cancelled $OLD (old covariates)"; }
echo "  submitted job $(sbatch --parsable scripts/aki_ddi/cluster/16_prediction_benchmark.slurm)"

echo "== releasing the held jobs"
HELD=$(squeue -u "$USER" -h -t PD -o "%i %j %r" | awk '$3 ~ /JobHeld/ && $2 ~ /^aki-/ {print $1}' | sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$HELD" ]; then
    scontrol release $HELD
    echo "  released: $HELD"
else
    echo "  none held (nothing to release)"
fi
echo "done: the rerun now runs on the fixed cohort, sequences and code"
