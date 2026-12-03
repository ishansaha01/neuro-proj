#!/bin/bash
# Check that PyTorch sees a GPU and can compute on it: sbatch scripts/adroit/gpu_check.slurm
#SBATCH --job-name=neurosim-gpu-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import time
import torch
print("torch", torch.__version__, "cuda available", torch.cuda.is_available())
device = torch.device("cuda")
print("device", torch.cuda.get_device_name(device))
a = torch.randn(8192, 8192, device=device)
torch.cuda.synchronize()
start = time.time()
for _ in range(10):
    b = a @ a
torch.cuda.synchronize()
seconds = (time.time() - start) / 10
print(f"8192^3 float32 matmul: {seconds * 1e3:.1f} ms, {2 * 8192**3 / seconds / 1e12:.1f} TFLOP/s")
PY
