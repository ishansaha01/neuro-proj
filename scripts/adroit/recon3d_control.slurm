#!/bin/bash
# One subject's operators and the reconstruction methods of the noise-free control
# (ROADMAP D-033, D-034), the array task id being the seed:
#   sbatch --array=0 scripts/adroit/recon3d_control.slurm configs/sim3d_demo.yaml outputs/recon3d_demo
# Each task writes <out>/seed<id>/ (scripts/export_operators3d.py) and prints the tables of
# scripts/recon3d_control.py, with the CT-predicted operator's mismatch first. A third
# argument is the training volumes of scripts/make_prior3d_dataset.py, for the rows with a
# learned prior:
#   sbatch --array=0 scripts/adroit/recon3d_control.slurm <config> <out> outputs/prior3d/dataset.npz
#SBATCH --job-name=neurosim-recon3d-control
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
source scripts/adroit/env.sh
config="$1"
out="$2/seed${SLURM_ARRAY_TASK_ID}"
python -W ignore scripts/export_operators3d.py --config "$config" \
    --seed "$SLURM_ARRAY_TASK_ID" --out "$out" --workers "$SLURM_CPUS_PER_TASK"
python -W ignore scripts/recon3d_control.py --dir "$out" ${3:+--prior-data "$3"}
