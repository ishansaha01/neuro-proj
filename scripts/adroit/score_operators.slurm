#!/bin/bash
# Score skull_das operators of subject 0 against the truth and the data (scripts/score_operators3d.py), on CPUs.
# Usage, from the repository root: sbatch scripts/adroit/score_operators.slurm <out.json> <op_*.npy ...>
#SBATCH --job-name=neurosim-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
D=/scratch/network/is1893/neuro-proj/outputs
python -W ignore scripts/score_operators3d.py --subject $D/recon3d/seed0 --run $D/sim3d/run3d.h5 \
  --prior-data $D/prior3d/dataset.npz --out "$1" --operators "${@:2}"
