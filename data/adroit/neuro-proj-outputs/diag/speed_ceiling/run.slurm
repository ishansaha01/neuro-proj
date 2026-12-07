#!/bin/bash
# Step 1 of docs/PLAN-skull-speed.md: ct_visible (task 0) and true (task 1) rebuilds, seed 0.
#SBATCH --job-name=neurosim-speedceil
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=outputs/diag/speed_ceiling/slurm-%A_%a.out
set -euo pipefail
source scripts/adroit/env.sh
CASES=(ct_visible true)
python -W ignore scripts/speed_ceiling3d.py --config configs/sim3d_demo.yaml --seed 0 \
  --operators outputs/recon3d/seed0 --ct-run outputs/sim3d/run3d.h5 \
  --case "${CASES[$SLURM_ARRAY_TASK_ID]}" --out outputs/diag/speed_ceiling
