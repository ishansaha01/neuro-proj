#!/bin/bash
# Unit tests on one CPU node of Adroit: sbatch scripts/adroit/unit_tests.slurm
#SBATCH --job-name=neurosim-tests
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
python -m pytest -q -W ignore tests/unit
