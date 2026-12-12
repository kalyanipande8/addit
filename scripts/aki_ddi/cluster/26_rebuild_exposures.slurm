#!/usr/bin/env bash
#SBATCH --job-name=aki-rebuild
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-rebuild-%j.out
#SBATCH --error=logs/aki-rebuild-%j.out
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#
# The exposure fix of 2026-11-26, step 1 of 2 (CPU, a few hours). Nothing in use is replaced:
#  1. the drug classes again (build_ingredient_groups.py): THIAZIDE without potassium and with the
#     thiazide-like diuretics, NSAID without glucosamine and chondroitin; the old file is kept as
#     aki_ddi_ingredient_groups_v1_2026-11-26.json
#  2. the medication extract again, since the scan keeps only the classes' ingredients (the old
#     one is kept as $AKI_DDI_CACHE/medications_v1_2026-11-26; the scan resumes if interrupted)
#  3. the cohort, counting only systemic routes (--systemic_only), to aki_ddi_cohort.next.parquet
#  4. compare_cohorts.py: same patients in the same order and nothing but the medication-derived
#     columns changed, or it fails; prints each class's prevalence before and after
#  5. screen_pairs.py on the new cohort: are the 145 frozen screen pairs all still screenable?
# It writes aki_ddi_cohort.next.parquet.ok only if 4 and 5 pass; 26_full_rerun.sh (step 2)
# refuses to start without it.
#
# Cancel anything still reading the old files first (the duplicate screen, the queued common
# negative-control model jobs), then:
#   sbatch scripts/aki_ddi/cluster/26_rebuild_exposures.slurm
#   sed -n '/^patients:/,$p' logs/aki-rebuild-<job>.out        # the comparison, to paste
#
# To undo before step 2: cp $AKI_DDI_OUT/aki_ddi_ingredient_groups_v1_2026-11-26.json
# $AKI_DDI_OUT/aki_ddi_ingredient_groups.json, and move medications_v1_2026-11-26 back to medications.
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research" >&2; exit 1; }
STAMP=v1_2026-11-26
G="$AKI_DDI_OUT/aki_ddi_ingredient_groups.json"
CO="$AKI_DDI_OUT/aki_ddi_cohort.parquet"
NEXT="$AKI_DDI_OUT/aki_ddi_cohort.next.parquet"
CHK="$AKI_DDI_OUT/rebuild_check_$STAMP"
FROZEN="$AKI_DDI_OUT/paper_outputs/tables_screen/screen_targets.txt"
for f in "$AKI_DDI_RAW/standardized_terminology.csv" "$AKI_DDI_RAW/medication_ingredient.csv" "$CO" "$FROZEN"; do
    [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
done
rm -f "$NEXT.ok"
echo "host=$(hostname) started=$(date)"

echo "== 1. drug classes"
[ -f "${G%.json}_$STAMP.json" ] || cp "$G" "${G%.json}_$STAMP.json"
python -u scripts/aki_ddi/build_ingredient_groups.py --out "$G.tmp"
mv "$G.tmp" "$G"

echo "== 2. medication extract"
if [ -d "$AKI_DDI_CACHE/medications" ] && [ ! -d "$AKI_DDI_CACHE/medications_$STAMP" ]; then
    mv "$AKI_DDI_CACHE/medications" "$AKI_DDI_CACHE/medications_$STAMP"
fi
python -u scripts/aki_ddi/extract_raw_subsets.py --only medications --groups "$G"

echo "== 3. cohort (systemic routes only)"
python -u scripts/aki_ddi/build_aki_cohort.py --systemic_only --groups "$G" --out "$NEXT.tmp"
mv "$NEXT.tmp" "$NEXT"

echo "== 4. comparison with the cohort in use"
OK=1
python -u scripts/aki_ddi/compare_cohorts.py --old "$CO" --new "$NEXT" --groups "$G" || OK=0

echo "== 5. the frozen screen pairs on the new cohort"
mkdir -p "$CHK"
python -u scripts/aki_ddi/screen_pairs.py --cohort "$NEXT" --groups "$G" --out "$CHK" > "$CHK/screen_pairs.log"
LOST=$(comm -23 <(sort "$FROZEN") <(sort "$CHK/aki_ddi_screen_targets.txt") | tr '\n' ' ')
NEW=$(comm -13 <(sort "$FROZEN") <(sort "$CHK/aki_ddi_screen_targets.txt") | tr '\n' ' ')
echo "screenable now: $(wc -l < "$CHK/aki_ddi_screen_targets.txt"); frozen list: $(wc -l < "$FROZEN")"
echo "frozen pairs no longer screenable: ${LOST:-none}"
echo "pairs screenable now but not in the frozen list: ${NEW:-none}"
[ -z "$LOST" ] || OK=0

if [ "$OK" = 1 ]; then
    echo ok > "$NEXT.ok"
    echo "PASS: next, bash scripts/aki_ddi/cluster/26_full_rerun.sh (once the common negative controls are built)"
else
    echo "NOT PASSED: nothing has been swapped in; paste this log"
fi
echo "finished=$(date)"
