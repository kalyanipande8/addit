# ADDIT: drug–drug interactions after acute kidney injury

Code for ADDIT, a transformer-based causal screen of drug–drug interactions after acute kidney
injury (AKI). A transformer pretrained on coded patient histories is placed inside a
cross-fitted doubly robust (AIPW) estimator of the additive interaction between two drug
classes. The repository also contains the cohort construction, the AIPW comparator, the
negative-control and synthetic-data analyses, and the prediction benchmark.

## Layout

| path | contents |
|---|---|
| `scripts/aki_ddi/` | the pipeline: extraction, cohort, sequences, transformer, estimators, screen, tables |
| `scripts/aki_ddi/cluster/` | Slurm scripts in run order (`01_…` to `27_…`) and the cluster runbook |
| `aki_ddi_ingredient_groups.json` | an early build of the drug classes, used by the tests to simulate data (the analysis builds its own) |

`scripts/aki_ddi/README.md` describes the design and each step, and
`scripts/aki_ddi/cluster/CLUSTER.md` describes how the full analysis was run.

## Data

The analysis uses de-identified electronic health records from the TriNetX network. The data
are licensed and are not included here. The scripts expect the TriNetX CSV export at the path
given by `AKI_DDI_RAW` (see `scripts/aki_ddi/cluster/env.sh`).

## Setup

```bash
pip install -r requirements.txt
```

The tests in `scripts/aki_ddi/test_*.py` run on simulated data and need no patient records.

## License

MIT; see `LICENSE`.
