# Running ADDIT on a Slurm cluster

The full analysis needs a cluster: the raw TriNetX export is about 100 GB zipped and up to
about 1 TB unzipped, the cohort step needs 256 GB of memory, and the transformer runs need
GPUs. The order of the steps is in `../README.md`; this page covers the setup.

## Adapting the scripts to your cluster

- **Paths.** `env.sh` sets every path from two roots, `AKI_PROJ` (backed-up storage for the
  zips, the parquet cache, results and the Python environment) and `AKI_SCRATCH` (the unzipped
  CSVs). Set both before sourcing it, or edit their defaults.
- **Slurm account and partitions.** The `#SBATCH` lines name the account and partitions of the
  cluster the analysis ran on (`--account=tma-group`, `cpu_extra`, `gpu_long`, `gpu_short`).
  Change them to yours.
- **Code location.** `AKI_CODE` is where this repository is cloned (default
  `$AKI_PROJ/Treatment_Effect`).

## One-time setup

```bash
source scripts/aki_ddi/cluster/env.sh
bash scripts/aki_ddi/cluster/setup_env.sh          # conda environment, then a self-test
bash scripts/aki_ddi/cluster/setup_torch.sh        # on a GPU node: PyTorch built for its GPU
python scripts/aki_ddi/gpu_check.py                # on a GPU node: runs a kernel to confirm
```

`setup_torch.sh` picks the PyTorch CUDA build from the GPU's compute capability; the header of
the script explains why the build has to match.

## Data

TriNetX delivers a dataset as a zip of CSV tables. `download.sh` and `download_from_curl.sh`
fetch it resumably on the login node (compute nodes usually have no outbound internet), and
`unzip.sh` checks the archive and unpacks it into `$AKI_DDI_RAW`. Then check the tables
against what the pipeline expects:

```bash
python scripts/aki_ddi/profile_dataset.py
```

Only aggregate results should leave the environment approved for the data.
`print_results.py` prints the estimates as compact CSV for that purpose.

## Submitting jobs

`submit.sh` submits a job with email notification when it ends or fails:

```bash
export AKI_EMAIL=you@example.org
bash scripts/aki_ddi/cluster/submit.sh 02_cohort.slurm
```

Logs go to `logs/` in the repository. The extract (`01_*`) is resumable: if a job reaches its
time limit, submit it again and it continues where it stopped.

## Resources

| step | memory / time | note |
|---|---|---|
| extract | 24–32 GB / 24 h per job | streams the CSVs in blocks; time, not memory, is the limit |
| cohort | 256 GB / 8 h | loads the diagnosis and medication caches whole; the step most likely to run out of memory |
| pretraining, ADDIT | 1 GPU, 96–128 GB / 8 h per task | one ADDIT task per target and seed |

`env.sh` limits BLAS to one thread per allocated CPU, so that OpenBLAS does not start a thread
per core on top of Slurm's allocation.
