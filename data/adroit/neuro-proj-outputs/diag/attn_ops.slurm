#!/bin/bash
# CT-operator absorption diagnosis, one case per array task (0: exported, 1-3: rebuilds).
#SBATCH --job-name=neurosim-attnops
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=outputs/diag/attnops-%A_%a.out
set -euo pipefail
source scripts/adroit/env.sh
python -W ignore outputs/diag/attn_ops_case.py "$SLURM_ARRAY_TASK_ID"
