# The 32 transformer targets, shared by 10_transformer_causal_array.slurm and
# 13_same_population_array.slurm so array task N is the same target in both.
TARGETS=(
  # single drugs, whole cohort: estimable in the AIPW runs
  ACEI AMINOGLYCOSIDE ANTIVIRAL_NEPHRO ARB BETA_BLOCKER CCB DIURETIC GLYCOPEPTIDE
  K_SPARING LOOP_DIURETIC NEPHROTOXIC_ABX NSAID PPI RAAS STATIN THIAZIDE
  # single drugs, indicated populations
  SGLT2 GLP1_RA METFORMIN MRA PLATINUM_CHEMO
  # pairs, whole cohort
  NSAID:RAAS NSAID:DIURETIC RAAS:DIURETIC NSAID:PPI RAAS:BETA_BLOCKER STATIN:RAAS
  # pairs, indicated populations
  RAAS:SGLT2 DIURETIC:SGLT2 METFORMIN:RAAS RAAS:MRA PLATINUM_CHEMO:NSAID
)

# Dose-response targets (17_dose_response.sh): high versus low use among each class's users, by
# recorded strength and, as the sensitivity analysis, by number of fills. TX_TARGET_SET=dose
# makes jobs 10 and 15 run these instead of the 32 above. NSAID@dose (task 8, added 2026-10-30)
# is the class with the strongest prior for a dose-dependent kidney effect; it was run on its own
# (DOSE_TASKS=8) so the first eight keep their results. STATIN@intensity (task 9) is high- versus
# moderate-intensity statin use (ACC/AHA), from dose_categories.py's file (18_dose_inputs.slurm).
DOSE_TARGETS=(
  STATIN@dose RAAS@dose METFORMIN@dose LOOP_DIURETIC@dose
  STATIN@fills RAAS@fills METFORMIN@fills LOOP_DIURETIC@fills
  NSAID@dose STATIN@intensity
)

# Dose x drug targets (DOSE_SET=pair_dose 17_dose_response.sh): A's users with a recorded strength,
# split at their median as A@dose splits them, crossed with B yes/no; ddi_ate is B's effect at high
# minus low dose of A. STATIN@dose:RAAS has no known mechanism and is the expected null.
# TX_TARGET_SET=pair_dose makes jobs 10, 13 and 15 run these.
PAIR_DOSE_TARGETS=(
  NSAID@dose:RAAS RAAS@dose:NSAID NSAID@dose:DIURETIC LOOP_DIURETIC@dose:RAAS
  RAAS@dose:LOOP_DIURETIC RAAS@dose:MRA RAAS@dose:SGLT2 STATIN@dose:RAAS
)
# Columns kept beside the cohort and joined on patient_id: the negative-control outcomes, the
# clinical dose categories, the heart-failure outcome (build_hf_outcome.py) and the common
# negative controls (build_negative_controls.py --set common), whichever exist.
# Prints "--extra_outcomes <files>" or nothing.
extra_files() {
    local f out=()
    for f in "${AKI_DDI_OUT}/aki_ddi_negative_controls.parquet" "${AKI_DDI_OUT}/aki_ddi_dose_categories.parquet" \
             "${AKI_DDI_OUT}/aki_ddi_hf_outcomes.parquet" "${AKI_DDI_OUT}/aki_ddi_negative_controls_common.parquet"; do
        [ -f "$f" ] && out+=("$f")
    done
    [ ${#out[@]} -gt 0 ] && echo "--extra_outcomes ${out[*]}"
    return 0
}

# Fine-tuning options for every analysis that starts from the encoder pretrained on the whole
# cohort (21_pretrain_transformer.slurm): 22_pretrained.sh, SCREEN_VARIANT=pretrained
# 20_pair_screen.sh, DOSE_VARIANT=pretrained 17_dose_response.sh and, from the dose-weighted
# encoder (PRETRAIN_VARIANT=dose), DOSE_AWARE_VARIANT=pretrained 19_dose_aware.sh. The encoder
# learns at ENCODER_LR (1e-4) and the heads at --lr (1e-3), for up to FT_EPOCHS (5) epochs,
# stopping after FT_PATIENCE (1) without improvement. Takes the encoder's directory (default
# transformer/pretrained). Prints the options, or fails if that pretraining has not finished.
pretrained_args() {
    local dir="${1:-${AKI_DDI_OUT}/transformer/pretrained}"
    [ -f "$dir/done.json" ] || { echo "no finished pretrained encoder in $dir — run 21_pretrain_transformer.slurm first" >&2; return 1; }
    echo "--pretrained $dir/encoder.pt --encoder_lr ${ENCODER_LR:-1e-4} --epochs ${FT_EPOCHS:-5} --patience ${FT_PATIENCE:-1}"
}

case "${TX_TARGET_SET:-main}" in
  main) ;;
  dose) TARGETS=("${DOSE_TARGETS[@]}") ;;
  pair_dose) TARGETS=("${PAIR_DOSE_TARGETS[@]}") ;;
  screen)
    # The all-pairs screen (20_pair_screen.sh): the pairs screen_pairs.py found screenable, from
    # the copy 20_pair_screen.sh froze in the screen's tables directory when it set SCREEN_TARGETS.
    SCREEN_FILE="${SCREEN_TARGETS:-${AKI_DDI_OUT}/aki_ddi_screen_targets.txt}"
    [ -s "$SCREEN_FILE" ] || { echo "no $SCREEN_FILE — run screen_pairs.py first" >&2; exit 1; }
    TARGETS=()
    while IFS= read -r t; do [ -n "$t" ] && TARGETS+=("$t"); done < "$SCREEN_FILE" ;;
  *) echo "TX_TARGET_SET must be main, dose, pair_dose or screen, not '${TX_TARGET_SET}'" >&2; exit 1 ;;
esac
