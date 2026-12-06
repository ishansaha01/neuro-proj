#!/bin/bash
# D-035 second stage: hidden speed from the learned speed prior guided by the images
# (scripts/guide_skull_speed3d.py; docs/PLAN-skull-speed.md experiment 11).
# Usage: OUT_NAME=seed0 EXTRA_ARGS="--draw 1" sbatch scripts/adroit/guide_speed.slurm
# Subject 0 by default; SEED=<n> takes outputs/subjects/seed<n> (scripts/adroit/subject3d.slurm).
#SBATCH --job-name=neurosim-guide
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --output=outputs/guide_speed/slurm-%x-%j.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
D=/scratch/network/is1893/neuro-proj/outputs
SEED=${SEED:-0}
if [ "$SEED" = 0 ]; then SUBJECT=$D/recon3d/seed0 RUN=$D/sim3d/run3d.h5
else SUBJECT=outputs/subjects/seed$SEED/recon3d RUN=outputs/subjects/seed$SEED/run/run3d.h5; fi
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/guide_skull_speed3d.py --config configs/sim3d_demo.yaml --seed "$SEED" \
  --subject "$SUBJECT" --run "$RUN" --prior-data $D/prior3d/dataset.npz \
  --checkpoint outputs/speed_prior/speed_prior.pt --out outputs/guide_speed/${OUT_NAME:-seed0} \
  --device ${DEVICE:-cuda} ${EXTRA_ARGS:-}
