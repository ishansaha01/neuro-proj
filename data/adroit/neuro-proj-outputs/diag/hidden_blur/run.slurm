#!/bin/bash
#SBATCH --job-name=neurosim-hiddenblur
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=outputs/diag/hidden_blur/slurm-%A_%a.out
set -euo pipefail
source scripts/adroit/env.sh
python -W ignore outputs/diag/hidden_blur/hidden_blur.py "$SLURM_ARRAY_TASK_ID"
