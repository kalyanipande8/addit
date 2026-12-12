#!/usr/bin/env bash
# Add PyTorch (CUDA build) to the existing conda env, for the transformer steps.
#
# Each PyTorch build ships kernels for a fixed set of GPU generations. The CUDA 12.6 build
# stops at Hopper (compute capability 9.x); Blackwell GPUs (10.x, 12.x) need the CUDA 12.8
# build. With the wrong build torch.cuda.is_available() still prints True, and the job dies at
# its first operation with "no kernel image is available for execution on the device" — which
# is how job 53315 failed. So pick the build from the GPU the training job will get:
#
#   # 1. which GPU does the training partition have? (compute nodes may lack internet,
#   #    so only the query runs there)
#   srun -A tma-group -p gpu_long --gres=gpu:1 --time=00:05:00 \
#        nvidia-smi --query-gpu=name,compute_cap --format=csv
#   # 2. on the login node: cu128 for compute capability 10.x or 12.x, cu126 below that
#   bash scripts/aki_ddi/cluster/setup_torch.sh cu128
#   # 3. prove it runs a real kernel on that GPU
#   srun -A tma-group -p gpu_long --gres=gpu:1 --time=00:05:00 \
#        python scripts/aki_ddi/gpu_check.py
#
# Run on a GPU node with no argument, it reads the compute capability itself.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"

WHEEL="${1:-}"
if [ -z "$WHEEL" ]; then
    if ! CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1) || [ -z "$CC" ]; then
        echo "no GPU visible here: pass the build explicitly (cu126 or cu128), see the header"
        exit 1
    fi
    if [ "${CC%%.*}" -ge 10 ]; then WHEEL=cu128; else WHEEL=cu126; fi
    echo "GPU compute capability ${CC} -> PyTorch ${WHEEL} build"
fi
case "$WHEEL" in cu126|cu128) ;; *) echo "unknown build '${WHEEL}' (expected cu126 or cu128)"; exit 1 ;; esac

# Uninstall first: pip treats an installed torch of the same version as satisfied, whatever
# its CUDA build, and would keep the wrong one.
pip uninstall -y torch || true
pip install torch --index-url "https://download.pytorch.org/whl/${WHEEL}"
python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda)"
if nvidia-smi >/dev/null 2>&1; then
    python "$HERE/../gpu_check.py"
else
    echo "installed; now confirm on a GPU node (step 3 in the header)"
fi
