#!/bin/bash
# D-038, experiment 16: assemble subject 0's full-wave Green's functions from the element runs
# of scripts/adroit/fullwave.slurm, then build the full-wave subject and run
# (scripts/make_fullwave_subject3d.py). CPU only.
#   OUT=outputs/fullwave/seed0 sbatch scripts/adroit/fullwave_subject.slurm
#SBATCH --job-name=neurosim-fwsubject
#SBATCH --partition=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/fullwave/slurm-%x-%j.out
set -euo pipefail
source /scratch/network/is1893/neuro-proj/scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
OUT=${OUT:?output directory}
D=/scratch/network/is1893/neuro-proj/outputs
python -W ignore scripts/fullwave_greens3d.py assemble --config configs/sim3d_demo.yaml --seed 0 \
  --out-dir "$OUT"
python -W ignore scripts/make_fullwave_subject3d.py --config configs/sim3d_demo.yaml --seed 0 \
  --subject $D/recon3d/seed0 --run $D/sim3d/run3d.h5 --greens "$OUT/greens.npy" --out "$OUT"
