#!/bin/bash
# D-035 experiment 7: rank operators of subject 0 under two noise models (scripts/rank_noise_models3d.py).
# Usage, from the repository root: sbatch scripts/adroit/rank_noise_models.slurm <out.json> <op_*.npy ...>
#SBATCH --job-name=neurosim-noise
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
D=/scratch/network/is1893/neuro-proj/outputs
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/rank_noise_models3d.py --subject $D/recon3d/seed0 --run $D/sim3d/run3d.h5 \
  --prior-data $D/prior3d/dataset.npz --device cuda --out "$1" --operators "${@:2}"
