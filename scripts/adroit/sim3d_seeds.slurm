#!/bin/bash
# One 3D run per array task, the task id being the seed:
#   sbatch --array=0-7 scripts/adroit/sim3d_seeds.slurm configs/sim3d_demo.yaml outputs/sim3d_seeds
# Each task writes <out>/seed<id>/{run3d.h5,payload.json,sim3d.html}. Then score them all:
#   sbatch --dependency=afterok:<array job id> scripts/adroit/decode_sim3d.slurm outputs/sim3d_seeds
#SBATCH --job-name=neurosim-sim3d
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
source scripts/adroit/env.sh
config="$1"
out="$2/seed${SLURM_ARRAY_TASK_ID}"
python -W ignore scripts/run_sim3d.py --config "$config" --seed "$SLURM_ARRAY_TASK_ID" \
    --out "$out" --workers "$SLURM_CPUS_PER_TASK"
