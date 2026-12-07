#!/bin/bash
# Train the conditional speed prior, then sample subject 0 and the held-out heads.
#SBATCH --job-name=neurosim-sptrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=outputs/speed_prior/slurm-train-%j.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=/scratch/network/is1893/neuro-proj-speedprior/src
export CUBLAS_WORKSPACE_CONFIG=:4096:8
D=/scratch/network/is1893/neuro-proj/outputs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/train_speed_prior.py --heads outputs/speed_prior/heads --heldout 4 \
  --out outputs/speed_prior/speed_prior.pt --device cuda --max-minutes 110
python -W ignore scripts/sample_speed_prior.py --checkpoint outputs/speed_prior/speed_prior.pt \
  --config configs/sim3d_demo.yaml --seed 0 --ct-run $D/sim3d/run3d.h5 --samples 32 \
  --heads outputs/speed_prior/heads --out outputs/speed_prior/seed0
