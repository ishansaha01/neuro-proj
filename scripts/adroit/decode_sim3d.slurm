#!/bin/bash
# Decoding baseline over every run in a directory:
#   sbatch scripts/adroit/decode_sim3d.slurm <dir>
# Under other measurement settings (ROADMAP D-035), with a name for the table and the
# options of scripts/decode_sim3d.py after it:
#   sbatch scripts/adroit/decode_sim3d.slurm <dir> decoding_averaged --lab configs/lab_averaged.yaml
#SBATCH --job-name=neurosim-decode
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
python -W ignore scripts/decode_sim3d.py --runs "$1"/seed*/run3d.h5 \
    --out "$1/${2:-decoding}.json" "${@:3}"
