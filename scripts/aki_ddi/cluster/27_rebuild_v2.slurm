#!/usr/bin/env bash
#SBATCH --job-name=aki-rebuild2
#SBATCH --account=tma-group
#SBATCH --partition=cpu_extra
#SBATCH --output=logs/aki-rebuild2-%j.out
#SBATCH --error=logs/aki-rebuild2-%j.out
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#
# The pre-run review fixes of 2026-11-27, step 1 of 2 (CPU, most of a day: three raw scans).
# Builds everything new beside what is in use; nothing in use is replaced (27_swap_v2.sh does that):
#  1. drug classes (build_ingredient_groups.py): tenofovir salts, tirzepatide, methotrexate out of
#     PLATINUM_CHEMO, companion drugs as hide_codes; old file kept as *_pre_2026-11-27.json
#  2. medication, diagnosis and procedure extracts again (code lists changed: comorbidities, kidney-
#     failure procedures); old caches kept as <name>_pre_2026-11-27 (scans resume if interrupted)
#  3. cohort (--systemic_only, now also without oral vancomycin/neomycin) -> aki_ddi_cohort.next.parquet
#  4. compare_cohorts.py: same patients in the same order; only medication-derived columns and the
#     deliberately changed ones (comorbidities, kidney-failure labels, creatinine test counts, ...) differ
#  5. the 145 frozen screen pairs still screenable on the new cohort
#  6. new heart failure rebuilt on the new cohort and checked identical to the file in use
#  7. sequences with whole histories (the model's cap now comes after masking) -> sequences_next/,
#     with the same code lists as the pretrained encoder (vocab hash), so no re-pretraining
# Writes aki_ddi_cohort.next.parquet.ok only if 4-7 pass.
#
#   sbatch scripts/aki_ddi/cluster/27_rebuild_v2.slurm
#   sed -n '/^== 4/,$p' logs/aki-rebuild2-<job>.out          # the report, to paste
set -euo pipefail
cd "${AKI_CODE:?set AKI_CODE or source cluster/env.sh}"
mkdir -p logs
source scripts/aki_ddi/cluster/env.sh
[ "$AKI_DDI_DATASET" = aki_research ] || { echo "dataset is '$AKI_DDI_DATASET', expected aki_research" >&2; exit 1; }
STAMP=pre_2026-11-27
G="$AKI_DDI_OUT/aki_ddi_ingredient_groups.json"
CO="$AKI_DDI_OUT/aki_ddi_cohort.parquet"
NEXT="$AKI_DDI_OUT/aki_ddi_cohort.next.parquet"
HF="$AKI_DDI_OUT/aki_ddi_hf_outcomes.parquet"
SEQ="$AKI_DDI_OUT/sequences"
SEQ_NEXT="$AKI_DDI_OUT/sequences_next"
PRE="$AKI_DDI_OUT/transformer/pretrained/encoder.pt"
CHK="$AKI_DDI_OUT/rebuild_check_$STAMP"
FROZEN="$AKI_DDI_OUT/paper_outputs/tables_screen/screen_targets.txt"
for f in "$AKI_DDI_RAW/standardized_terminology.csv" "$AKI_DDI_RAW/medication_ingredient.csv" \
         "$AKI_DDI_RAW/diagnosis.csv" "$AKI_DDI_RAW/procedure.csv" "$CO" "$HF" "$PRE" "$FROZEN" "$SEQ/meta.json"; do
    [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
done
rm -f "$NEXT.ok"
echo "host=$(hostname) started=$(date)"

echo "== 1. drug classes"
[ -f "${G%.json}_$STAMP.json" ] || cp "$G" "${G%.json}_$STAMP.json"
python -u scripts/aki_ddi/build_ingredient_groups.py --out "$G.tmp"
mv "$G.tmp" "$G"
python - "$G" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
for k in ("ANTIVIRAL_NEPHRO", "GLP1_RA", "PLATINUM_CHEMO"):
    print(f"  {k}: {', '.join(sorted(set(g[k]['ingredients'].values())))}")
for k, v in sorted(g.items()):
    if v.get("hide_ingredients"):
        print(f"  {k} hides: {', '.join(sorted(set(v['hide_ingredients'].values())))}")
PY

echo "== 2. medication, diagnosis and procedure extracts"
for sub in medications events_dx events_px; do
    if [ -d "$AKI_DDI_CACHE/$sub" ] && [ ! -d "$AKI_DDI_CACHE/${sub}_$STAMP" ]; then
        mv "$AKI_DDI_CACHE/$sub" "$AKI_DDI_CACHE/${sub}_$STAMP"
    fi
done
python -u scripts/aki_ddi/extract_raw_subsets.py --only medications diagnosis procedure --groups "$G"

echo "== 3. cohort (systemic routes only)"
python -u scripts/aki_ddi/build_aki_cohort.py --systemic_only --groups "$G" --out "$NEXT.tmp"
mv "$NEXT.tmp" "$NEXT"

OK=1
echo "== 4. comparison with the cohort in use"
python -u scripts/aki_ddi/compare_cohorts.py --old "$CO" --new "$NEXT" --groups "$G" \
    --may_change cm_ n_baseline_dx_days creat_n_prior before_index_ y_kidney_failure atrisk_kidney_failure \
                 day_kidney_failure kdigo_ creat_ratio || OK=0

echo "== 5. the frozen screen pairs on the new cohort"
mkdir -p "$CHK"
python -u scripts/aki_ddi/screen_pairs.py --cohort "$NEXT" --groups "$G" --out "$CHK" > "$CHK/screen_pairs.log"
LOST=$(comm -23 <(sort "$FROZEN") <(sort "$CHK/aki_ddi_screen_targets.txt") | tr '\n' ' ')
echo "screenable now: $(wc -l < "$CHK/aki_ddi_screen_targets.txt"); frozen list: $(wc -l < "$FROZEN")"
echo "frozen pairs no longer screenable: ${LOST:-none}"
[ -z "$LOST" ] || OK=0

echo "== 6. new heart failure on the new cohort"
python -u scripts/aki_ddi/build_hf_outcome.py --cohort "$NEXT" --out "$CHK/hf_next.parquet" > "$CHK/hf.log"
python - "$HF" "$CHK/hf_next.parquet" <<'PY' || OK=0
import sys, pandas as pd
a, b = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
same = list(a.columns) == list(b.columns) and a.reset_index(drop=True).equals(b.reset_index(drop=True))
print("heart-failure outcomes identical to the file in use:", same)
sys.exit(0 if same else 1)
PY

echo "== 7. sequences with whole histories"
rm -rf "$SEQ_NEXT.tmp"
python -u scripts/aki_ddi/build_sequences.py --out_dir "$SEQ_NEXT.tmp"
rm -rf "$SEQ_NEXT"
mv "$SEQ_NEXT.tmp" "$SEQ_NEXT"
python - "$SEQ" "$SEQ_NEXT" "$PRE" <<'PY' || OK=0
import json, sys
import numpy as np, torch
sys.path.insert(0, "scripts/aki_ddi")
from pretrain_transformer import vocab_hash
old, new, pre = sys.argv[1], sys.argv[2], torch.load(sys.argv[3], map_location="cpu", weights_only=False)
ok = True
for m in ("dx", "px", "med"):
    vn = np.load(f"{new}/{m}.npz", allow_pickle=True)["vocab"]
    vo = np.load(f"{old}/{m}.npz", allow_pickle=True)["vocab"]
    same_old = len(vo) == len(vn) and bool((vo.astype(str) == vn.astype(str)).all())
    same_pre = pre["vocab_hash"][m] == vocab_hash(vn)
    print(f"  {m}: {len(vn):,} codes; same as the sequences in use: {same_old}; matches the pretrained encoder: {same_pre}")
    ok &= same_old and same_pre
pid_o = np.load(f"{old}/patient_id.npy", allow_pickle=True)
pid_n = np.load(f"{new}/patient_id.npy", allow_pickle=True)
same_p = len(pid_o) == len(pid_n) and bool((pid_o == pid_n).all())
print(f"  patients in the same order: {same_p}")
meta = json.load(open(f"{new}/meta.json"))
print("  stored tokens: " + ", ".join(f"{m} {v['n_rows_kept']:,}" for m, v in meta["modalities"].items()))
sys.exit(0 if ok and same_p else 1)
PY

if [ "$OK" = 1 ]; then
    echo ok > "$NEXT.ok"
    echo "PASS: next, bash scripts/aki_ddi/cluster/27_swap_v2.sh"
else
    echo "NOT PASSED: nothing has been swapped in; paste this log"
fi
echo "finished=$(date)"
