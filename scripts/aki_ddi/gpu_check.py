"""Fail fast if the installed PyTorch cannot run kernels on this node's GPU.

    python scripts/aki_ddi/gpu_check.py

torch.cuda.is_available() is True whenever a GPU is visible, even when the installed build
ships no kernels for that GPU generation. The mismatch only surfaces at the first real
operation, as "CUDA error: no kernel image is available for execution on the device". This
runs the operations the model starts with (embedding lookup, matmul), so a wrong build fails
here in seconds instead of after the data has loaded. Fix: reinstall with the build that
matches the GPU, as described in the header of cluster/setup_torch.sh.
"""
from __future__ import annotations

import sys

import torch


def main() -> int:
    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAILED: no CUDA device visible (run on a GPU node, via srun or sbatch --gres)")
        return 1
    major, minor = torch.cuda.get_device_capability(0)
    print(f"GPU {torch.cuda.get_device_name(0)} | compute capability {major}.{minor} | "
          f"build has kernels for {' '.join(torch.cuda.get_arch_list())}")
    try:
        emb = torch.nn.Embedding(100, 16).cuda()
        x = emb(torch.arange(10, device="cuda"))
        (x @ x.T).sum().item()
    except Exception as e:  # the CUDA error type differs across torch versions
        print(f"FAILED: GPU kernel test: {e}")
        print("reinstall torch with the build for this GPU: see scripts/aki_ddi/cluster/setup_torch.sh")
        return 1
    print("GPU kernel test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
