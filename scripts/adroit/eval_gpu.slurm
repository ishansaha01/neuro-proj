#!/bin/bash
# One eval file on one GPU: sbatch scripts/adroit/eval_gpu.slurm evals/fus/test_e_fus_031_*.py
# The result goes to evals/results/<eval id>.json, as from scripts/run_evals.py.
#SBATCH --job-name=neurosim-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q -s "$@"
