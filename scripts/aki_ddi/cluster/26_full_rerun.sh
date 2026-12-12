#!/usr/bin/env bash
# The exposure fix of 2026-11-26, step 2 of 2 (login node): swap in the rebuilt cohort and rerun
# every analysis the paper reports, from the pretrained encoder, with the AIPW comparator no
# longer adjusting for the index AKI's severity (days 0-7, after exposure):
#
#   bash scripts/aki_ddi/cluster/26_full_rerun.sh
#
# Needs step 1 (26_rebuild_exposures.slurm) to have passed (aki_ddi_cohort.next.parquet.ok), the
# common negative controls to be built (25_common_nc_build.slurm), and no aki-* analysis job left
# in the queue, since it moves files those jobs read.
#  1. archives the cohort in use as aki_ddi_cohort_v1_2026-11-26.parquet and swaps the new one in
#  2. moves the old results out of the way, to paper_outputs/archive_v1_2026-11-26/ (tables) and
#     $AKI_DDI_CACHE/archive_v1_2026-11-26/ (heads), so they can still be compared
#  3. submits, each end to end (seeds 42-46 -> ensemble -> AIPW on the same patients), the screen
#     first so the main analysis gets the GPUs first:
#     - SCREEN_VARIANT=pretrained 20_pair_screen.sh: the 145 screen pairs, all eight negative
#       controls (tables_screen_pretrained)
#     - 22_pretrained.sh: 21 single drugs and the 11 pre-specified pairs, with all eight negative
#       controls (tables_pretrained)
#     - 23_heart_failure.sh: new heart failure for the same targets (tables_hf_pretrained)
#     - 16_prediction_benchmark.slurm: the baselines on the new covariates
# PER_SEED (default 4) caps each seed's concurrent GPU tasks. When everything has finished:
# 24_paper_tables.slurm, then each script's collect steps (in its header).
set -euo pipefail
cd "${AKI_CODE:?source scripts/aki_ddi/cluster/env.sh first}"
source scripts/aki_ddi/cluster/env.sh >/dev/null
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET' — export AKI_DDI_DATASET=aki_research first" >&2; exit 1; }
STAMP=v1_2026-11-26
CO="$AKI_DDI_OUT/aki_ddi_cohort.parquet"
NEXT="$AKI_DDI_OUT/aki_ddi_cohort.next.parquet"
NCC="$AKI_DDI_OUT/aki_ddi_negative_controls_common.parquet"
[ -f "$NEXT.ok" ] || { echo "step 1 has not passed (no $NEXT.ok): see logs/aki-rebuild-*.out" >&2; exit 1; }
[ -f "$NCC" ] || { echo "no $NCC yet: wait for the common negative-control build (aki-ncbuild)" >&2; exit 1; }
BUSY=$(squeue -u "$USER" -h -o "%j" | grep -E '^aki-(txcausal|ensemble|samepop|ncbuild|rebuild|predbench|papertab)' | sort | uniq -c || true)
[ -z "$BUSY" ] || { echo "these jobs are still queued or running, and read the files this moves:"; echo "$BUSY"; exit 1; } >&2
grep -q "negative_controls_common" scripts/aki_ddi/cluster/22_pretrained.sh || { echo "git pull first" >&2; exit 1; }

echo "== swapping in the rebuilt cohort"
mv "$CO" "${CO%.parquet}_$STAMP.parquet"
mv "$NEXT" "$CO"
rm -f "$NEXT.ok"

echo "== archiving the old results"
A_OUT="$AKI_DDI_OUT/paper_outputs/archive_$STAMP"
A_CACHE="$AKI_DDI_CACHE/archive_$STAMP"
mkdir -p "$A_OUT" "$A_CACHE"
for d in tables_pretrained tables_screen_pretrained tables_hf_pretrained tables_ncc_pretrained; do
    if [ -e "$AKI_DDI_OUT/paper_outputs/$d" ]; then
        mv "$AKI_DDI_OUT/paper_outputs/$d" "$A_OUT/"
        echo "  $d"
    fi
done
shopt -s nullglob
for d in "$AKI_DDI_CACHE"/tx_heads_pre "$AKI_DDI_CACHE"/tx_heads_pre_* "$AKI_DDI_CACHE"/tx_heads_screen_pretrained* \
         "$AKI_DDI_CACHE"/tx_heads_hf_pre* "$AKI_DDI_CACHE"/tx_heads_ncc_pre*; do
    mv "$d" "$A_CACHE/" && echo "  $(basename "$d")"
done
shopt -u nullglob

# The screen first: it is the main analysis, and with equal priority Slurm starts the earlier
# submission first, so its 725 tasks take the GPUs (about 24 in gpu_long, shared) before the rest.
echo "== the 145-pair screen (main analysis)"
SCREEN_VARIANT=pretrained bash scripts/aki_ddi/cluster/20_pair_screen.sh
echo "== single drugs and the 11 pre-specified pairs"
bash scripts/aki_ddi/cluster/22_pretrained.sh
echo "== new heart failure"
bash scripts/aki_ddi/cluster/23_heart_failure.sh
echo "== prediction benchmark: job $(sbatch --parsable scripts/aki_ddi/cluster/16_prediction_benchmark.slurm)"
echo "submitted; when all of it has finished: sbatch scripts/aki_ddi/cluster/24_paper_tables.slurm, then collect"
