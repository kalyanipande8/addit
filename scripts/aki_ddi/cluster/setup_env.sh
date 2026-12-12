#!/usr/bin/env bash
# One-time Python environment setup on Clinwulf.
#
#   bash scripts/aki_ddi/cluster/setup_env.sh
#
# The cluster's /usr/bin/python3 is 3.9, which is too old for this code, so the environment is
# built from the `miniconda/3` module instead. The env lives under /vast/projects rather than
# $HOME: a scientific-Python install runs to tens of thousands of files and $HOME is capped at
# 200k files.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

module load miniconda/3 2>/dev/null || {
    echo "could not load miniconda/3 — check 'module avail' for the right name" >&2
    exit 1
}

echo "conda: $(command -v conda)"
echo "env   : ${AKI_CONDA_ENV}"

# conda-forge with --override-channels, deliberately: Anaconda's default channels require
# accepting their Terms of Service, and those terms carry commercial-use restrictions that an
# individual is not in a position to accept on an institution's behalf. conda-forge is
# community-maintained under permissive licensing and carries everything needed here.
# -y so it is non-interactive; python 3.11 is a safe, well-supported choice.
conda create -y -p "${AKI_CONDA_ENV}" -c conda-forge --override-channels python=3.11
# `conda activate` needs the shell hook in a non-interactive script.
eval "$(conda shell.bash hook)"
conda activate "${AKI_CONDA_ENV}"

python -V
# Packages come from conda-forge too, for the same licensing reason.
conda install -y -p "${AKI_CONDA_ENV}" -c conda-forge --override-channels \
    'pandas>=2.0' 'numpy>=1.24' 'scikit-learn>=1.3' 'scipy>=1.10' 'pyarrow>=14'

echo
python -c "import pandas, numpy, sklearn, scipy, pyarrow; \
print(' pandas ', pandas.__version__); print(' numpy  ', numpy.__version__); \
print(' sklearn', sklearn.__version__); print(' scipy  ', scipy.__version__); \
print(' pyarrow', pyarrow.__version__)"

echo
echo "verifying the estimator on synthetic data (no real data needed) ..."
cd "${AKI_CODE}"
python scripts/aki_ddi/test_triple_estimator.py

echo
echo "environment ready."
echo "from now on, each new session just needs:"
echo "    source scripts/aki_ddi/cluster/env.sh"
echo "next: download the data (cluster/download.sh), then sbatch cluster/01_extract.slurm"
