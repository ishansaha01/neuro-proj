#!/bin/bash
# Oracle hidden_c prior ensemble, seed 0: tasks 0..34 (see scripts/hidden_prior_ensemble3d.py).
#SBATCH --job-name=neurosim-hprior
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/hidden_prior/slurm-%A_%a.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=/scratch/network/is1893/neuro-proj-speedprior/src
D=/scratch/network/is1893/neuro-proj/outputs
python -W ignore scripts/hidden_prior_ensemble3d.py "${MODE:-build}" --task "${SLURM_ARRAY_TASK_ID:-0}" \
  --config configs/sim3d_demo.yaml --seed 0 --subject $D/recon3d/seed0 \
  --prior-data $D/prior3d/dataset.npz --out outputs/hidden_prior/seed0
