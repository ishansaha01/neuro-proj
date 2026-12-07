#!/bin/bash
# Step-5 evidence path, seed 0: one operator per variant (scripts/hidden_path3d.py).
#SBATCH --job-name=neurosim-hpath
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --array=0-9
#SBATCH --output=outputs/hidden_path/slurm-%A_%a.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=/scratch/network/is1893/neuro-proj-speedprior/src
V=(alpha_0 alpha_0.25 alpha_0.5 alpha_0.75 alpha_0.9 alpha_1.1 alpha_1.25 sigma_1mm sigma_2mm sigma_3mm)
python -W ignore scripts/hidden_path3d.py --config configs/sim3d_demo.yaml --seed 0 \
  --variant "${V[$SLURM_ARRAY_TASK_ID]}" --out outputs/hidden_path/seed0
