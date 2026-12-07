#!/bin/bash
# Rescore the prior-draw operators of the hidden_c ensemble on the fine evidence grid (scripts/score_operators3d.py).
#SBATCH --job-name=neurosim-score
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/hidden_prior/slurm-score-%j.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=/scratch/network/is1893/neuro-proj-speedprior/src
D=/scratch/network/is1893/neuro-proj/outputs
python -W ignore scripts/score_operators3d.py --subject $D/recon3d/seed0 --run $D/sim3d/run3d.h5 \
  --prior-data $D/prior3d/dataset.npz --operators outputs/hidden_prior/seed0/op_task*.npy \
  --out outputs/hidden_prior/seed0/scores.json
