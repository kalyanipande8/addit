#!/usr/bin/env bash
# Paths and environment for the AKI DDI pipeline on the Clinwulf cluster.
#
#   source scripts/aki_ddi/cluster/env.sh
#
# $HOME on Clinwulf is only 50 GB / 200k files, and this pipeline writes a parquet cache of
# tens of millions of rows plus multi-hundred-GB unzipped CSVs. Everything large therefore
# lives under /vast. The split between the two /vast areas is deliberate:
#
#   /vast/projects/tma-group  20 TB, backed up    -> raw zips and the extracted cache
#   /vast/scratch/$USER       20 TB, NO backup    -> unzipped CSVs and scratch work
#
# Re-downloading 104 GB is painful, so the zips go in the backed-up area. The unzipped CSVs
# are reproducible from the zips, so they go in scratch.

export AKI_USER="${AKI_USER:-$USER}"
export AKI_PROJ="${AKI_PROJ:-/vast/projects/tma-group/${AKI_USER}}"
export AKI_SCRATCH="${AKI_SCRATCH:-/vast/scratch/${AKI_USER}}"

# Raw TriNetX CSVs (unzipped). Point at whichever dataset you are analysing:
#   aki_research       — AKI Research Network, 3.18M patients   <- the triple-whammy dataset
export AKI_DDI_DATASET="${AKI_DDI_DATASET:-aki_research}"
export AKI_DDI_RAW="${AKI_SCRATCH}/raw/${AKI_DDI_DATASET}"

# Extracted parquet cache. Backed up: it costs hours of scanning to rebuild.
export AKI_DDI_CACHE="${AKI_PROJ}/cache/${AKI_DDI_DATASET}"

# Cohort parquet and result tables.
export AKI_DDI_OUT="${AKI_PROJ}/out/${AKI_DDI_DATASET}"

# Where the zips land.
export AKI_DDI_ZIPS="${AKI_PROJ}/raw"

# Keep BLAS single-threaded: Slurm controls parallelism through --cpus-per-task, and letting
# OpenBLAS also spawn one thread per core oversubscribes the node and slows everything down.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

mkdir -p "$AKI_DDI_RAW" "$AKI_DDI_CACHE" "$AKI_DDI_OUT" "$AKI_DDI_ZIPS" 2>/dev/null

# Project code. Override AKI_CODE if you clone somewhere else.
export AKI_CODE="${AKI_CODE:-${AKI_PROJ}/Treatment_Effect}"

# Slurm partition. cpu_extra is the only one whose limit (10 days) accommodates the long
# extract; cpu_long caps at 8h and cpu_short at 6h.
export AKI_PARTITION="${AKI_PARTITION:-cpu_extra}"

# Python environment created by setup_env.sh. The cluster's /usr/bin/python3 is 3.9, which is
# too old for this code, so we use a conda env built from the miniconda/3 module.
export AKI_CONDA_ENV="${AKI_CONDA_ENV:-${AKI_PROJ}/conda/aki}"
if [ -d "${AKI_CONDA_ENV}" ]; then
    module load miniconda/3 2>/dev/null || true
    if command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)" 2>/dev/null || true
        conda activate "${AKI_CONDA_ENV}" 2>/dev/null || true
    fi
fi

echo "AKI DDI environment"
echo "  dataset : ${AKI_DDI_DATASET}"
echo "  raw     : ${AKI_DDI_RAW}"
echo "  cache   : ${AKI_DDI_CACHE}"
echo "  out     : ${AKI_DDI_OUT}"
echo "  code    : ${AKI_CODE}"
echo "  python  : $(command -v python || echo 'none') ($(python -V 2>&1 || echo 'n/a'))"
