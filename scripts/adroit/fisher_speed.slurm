#!/bin/bash
# D-035 experiment 6: Fisher information of subject 0's images in hidden_c (scripts/fisher_skull_speed3d.py).
# Usage: sbatch scripts/adroit/fisher_speed.slurm   (STEPS=100 by default)
#SBATCH --job-name=neurosim-fisher
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/fisher_speed/slurm-%x-%j.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
D=/scratch/network/is1893/neuro-proj/outputs
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/fisher_skull_speed3d.py --config configs/sim3d_demo.yaml --seed 0 \
  --subject $D/recon3d/seed0 --run $D/sim3d/run3d.h5 --prior-data $D/prior3d/dataset.npz \
  --out outputs/fisher_speed/${OUT_NAME:-seed0} --steps ${STEPS:-100} --device ${DEVICE:-cuda} ${EXTRA_ARGS:-}
