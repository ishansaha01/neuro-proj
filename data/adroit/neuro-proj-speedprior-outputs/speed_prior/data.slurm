#!/bin/bash
# Speed-prior training pairs: one head per task, seed 20000 + task, 8 poses.
#SBATCH --job-name=neurosim-spdata
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/speed_prior/slurm-data-%A_%a.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=/scratch/network/is1893/neuro-proj-speedprior/src
python -W ignore scripts/make_speed_prior_dataset.py --config configs/sim3d_demo.yaml \
  --seed $((20000 + SLURM_ARRAY_TASK_ID)) --poses 8 --out outputs/speed_prior/heads \
  --workers "$SLURM_CPUS_PER_TASK"
