# The ADDIT pipeline

ADDIT estimates the **additive interaction** between two drug classes on the risk of an
outcome after acute kidney injury (AKI):

    IC = mu11 - mu10 - mu01 + mu00

where `mu_ab` is the risk had every patient taken drug class A (a = 1) or not (a = 0) and drug
class B (b = 1) or not (b = 0). A positive IC means the combination raises risk by more than the
two classes' separate effects add up to.

**Estimator.** A transformer encoder is pretrained once on the coded histories of every cohort
patient (masked-code prediction, no outcomes). For each drug pair, the encoder is fine-tuned with
a propensity head for the four exposure arms and one outcome head per arm, with the pair's own
medication codes removed from the input. Effects come from the cross-fitted heads with the
doubly robust (AIPW) correction and its influence-function intervals, averaged over five
training seeds. Model inputs are recorded on or before the index AKI date only.

**Comparator.** AIPW with engineered covariates and logistic-regression propensity and outcome
models, evaluated on the same patients as ADDIT.

**Checks.** Negative-control outcomes (conditions the drugs cannot plausibly change) are
estimated for every pair and used to calibrate the estimates for residual bias; synthetic
cohorts with planted effects measure bias and interval coverage.

## Files

| step | scripts |
|---|---|
| raw data check | `profile_dataset.py` |
| cache the raw TriNetX tables | `extract_raw_subsets.py` |
| drug classes (RxNorm ingredients by ATC class) | `build_ingredient_groups.py` |
| cohort, exposures, covariates, outcomes | `build_aki_cohort.py`, `aki_severity.py`, `codes.py`, `dose_features.py` |
| negative-control and heart-failure outcomes | `build_negative_controls.py`, `build_hf_outcome.py` |
| coded histories for the transformer | `extract_sequences.py`, `build_sequences.py` |
| transformer | `tx_model.py` (architecture), `tx_data.py` (inputs), `pretrain_transformer.py` |
| ADDIT | `tx_causal.py`, `run_transformer_causal.py`, `ensemble_seeds.py` |
| AIPW comparator | `ddi_estimator.py`, `single_estimator.py`, `compare_same_population.py`, `compare_methods.py` |
| all-pairs screen | `screen_pairs.py` (which pairs are estimable), `screen_summary.py` |
| prediction benchmark | `train_transformer.py`, `prediction_benchmark.py` |
| synthetic validation | `make_synthetic_cache.py`, `validate_transformer_seeds.py` |
| tables | `paper_tables.py`, `merge_results.py`, `print_results.py` |

`print_results.py` and `paper_tables.py` write aggregate results only; patient-level files
stay where the data are.

## Running it

The analysis was run on a Slurm cluster with GPUs. `cluster/CLUSTER.md` describes the setup,
and the scripts in `cluster/` run each step. In order:

```bash
source scripts/aki_ddi/cluster/env.sh
python scripts/aki_ddi/build_ingredient_groups.py             # drug classes, into $AKI_DDI_OUT
sbatch scripts/aki_ddi/cluster/01_extract_parallel.slurm      # cache the raw tables (resumable)
sbatch scripts/aki_ddi/cluster/02_cohort.slurm                # cohort
sbatch scripts/aki_ddi/cluster/25_common_nc_build.slurm       # negative-control outcomes
sbatch scripts/aki_ddi/cluster/04_sequences_array.slurm       # coded histories
sbatch scripts/aki_ddi/cluster/05_build_sequences.slurm
sbatch scripts/aki_ddi/cluster/21_pretrain_transformer.slurm  # pretrain the encoder (GPU)
python scripts/aki_ddi/screen_pairs.py                        # the pairs the screen can estimate
SCREEN_VARIANT=pretrained bash scripts/aki_ddi/cluster/20_pair_screen.sh   # the all-pairs screen
bash scripts/aki_ddi/cluster/22_pretrained.sh                 # single classes, combined-class pairs
bash scripts/aki_ddi/cluster/23_heart_failure.sh              # heart failure
sbatch scripts/aki_ddi/cluster/16_prediction_benchmark.slurm
sbatch scripts/aki_ddi/cluster/11_validate_transformer_seeds.slurm   # synthetic validation
sbatch scripts/aki_ddi/cluster/24_paper_tables.slurm
```

Wait for each step to finish before starting the next. The `.sh` scripts submit their jobs
with Slurm dependencies; the header of each script lists the collect commands to run once its
jobs are done.

The remaining scripts in `cluster/` were used during development, for checks that are not
reported, or to rebuild the cohort in place (`26_*`, `27_*`); they are kept so that the
repository holds the code that was run.

## Tests

The tests run on simulated data and need no patient records. Each is a script:

```bash
for t in scripts/aki_ddi/test_*.py; do python "$t" || echo "FAILED: $t"; done
```

Three of them use the outputs of others: run `test_pipeline_end_to_end.py` before
`test_negative_controls.py`, and `test_transformer_pipeline.py` before
`test_transformer_causal.py`. The file `aki_ddi_ingredient_groups.json` at the top of the
repository is the input the tests use to simulate data. It is an early build of the drug
classes. The analysis builds its own from the TriNetX data with `build_ingredient_groups.py`,
which also applies the exclusions listed in that script.
