#!/bin/bash
# CT-operator speed/density swap diagnosis, cases 3-5 (0-2 run on the Mac).
#SBATCH --job-name=neurosim-speeddens
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=3-5
#SBATCH --output=outputs/diag/speeddens-%A_%a.out
set -euo pipefail
source scripts/adroit/env.sh
python -W ignore outputs/diag/speed_density.py "$SLURM_ARRAY_TASK_ID"
