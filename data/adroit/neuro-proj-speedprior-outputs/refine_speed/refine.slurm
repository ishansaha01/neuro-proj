#!/bin/bash
# D-035 first test: estimate hidden_c of subject 0 from its noisy images (scripts/refine_skull_speed3d.py).
#SBATCH --job-name=neurosim-refine
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/refine_speed/slurm-%x-%j.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=/scratch/network/is1893/neuro-proj-speedprior/src
D=/scratch/network/is1893/neuro-proj/outputs
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore scripts/refine_skull_speed3d.py --config configs/sim3d_demo.yaml --seed 0 \
  --subject $D/recon3d/seed0 --run $D/sim3d/run3d.h5 --prior-data $D/prior3d/dataset.npz \
  --out outputs/refine_speed/${OUT_NAME:-seed0} --ray-updates ${RAY_UPDATES:-3} \
  --evaluations ${EVALUATIONS:-30} --device ${DEVICE:-cuda}
