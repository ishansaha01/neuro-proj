#!/bin/bash
# Training volumes and the 3D diffusion prior, on one GPU node:
#   sbatch scripts/adroit/prior3d.slurm configs/sim3d_demo.yaml outputs/prior3d
#SBATCH --job-name=neurosim-prior3d
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/make_prior3d_dataset.py --config "$1" --heads 1200 --heldout 100 \
    --out "$2/dataset.npz" --workers "$SLURM_CPUS_PER_TASK"
python -W ignore scripts/train_prior3d.py --data "$2/dataset.npz" --out "$2/prior3d.pt" \
    --device cuda --steps 12000
