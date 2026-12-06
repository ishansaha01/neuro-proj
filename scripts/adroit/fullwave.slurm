#!/bin/bash
# D-038, experiment 16: steps of scripts/fullwave_greens3d.py for subject 0 on one GPU.
# Stage 0 (a gate before the 1,024 element runs; docs/PLAN-skull-speed.md):
#   OUT=outputs/fullwave/stage0 STEPS="reference elements:0:1 elements:31:1 elements:495:1 \
#     elements:1023:1 compare" sbatch scripts/adroit/fullwave.slurm
# Every element, 32 per array task (about 70 min on an A100):
#   OUT=outputs/fullwave/seed0 sbatch --array=0-31 scripts/adroit/fullwave.slurm
#   OUT=outputs/fullwave/seed0 STEPS=reference sbatch scripts/adroit/fullwave.slurm
#SBATCH --job-name=neurosim-fullwave
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=outputs/fullwave/slurm-%x-%A_%a.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
OUT=${OUT:?output directory}
PER_TASK=${PER_TASK:-32}
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { python -W ignore scripts/fullwave_greens3d.py "$@" --config configs/sim3d_demo.yaml \
  --seed 0 --out-dir "$OUT"; }
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  run elements --first $((SLURM_ARRAY_TASK_ID * PER_TASK)) --count "$PER_TASK"
else
  for step in ${STEPS:?steps}; do
    IFS=: read -r name first count <<< "$step"
    if [ "$name" = elements ]; then run elements --first "$first" --count "$count"; else run "$name"; fi
  done
fi
