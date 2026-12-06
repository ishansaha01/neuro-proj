#!/bin/bash
# Diffusion posterior sampling on one exported subject (ROADMAP D-033), on one GPU:
#   sbatch scripts/adroit/recon3d_dps.slurm outputs/recon3d/seed0 outputs/prior3d/prior3d.pt \
#       --prior-data outputs/prior3d/dataset.npz [more arguments of recon3d_dps.py]
# A one-hour limit, so the job fits backfill gaps in the GPU queue.
#SBATCH --job-name=neurosim-dps3d
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/recon3d_dps.py --dir "$1" --prior "$2" --device cuda \
    --series skull_das skull_ct "${@:3}"
