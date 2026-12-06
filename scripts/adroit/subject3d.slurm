#!/bin/bash
# One 3D subject for the skull-speed experiments: its run (scripts/run_sim3d.py) and its
# exported operators (scripts/export_operators3d.py), on CPUs, into outputs/subjects/seed<SEED>.
# Usage, from the repository root: SEED=1 sbatch scripts/adroit/subject3d.slurm
#SBATCH --job-name=neurosim-subject
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/subjects/slurm-%x-%j.out
set -euo pipefail
source scripts/adroit/env.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
out=outputs/subjects/seed${SEED:?}
python -W ignore scripts/run_sim3d.py --config configs/sim3d_demo.yaml --seed "$SEED" \
    --out "$out/run" --workers "$SLURM_CPUS_PER_TASK"
python -W ignore scripts/export_operators3d.py --config configs/sim3d_demo.yaml --seed "$SEED" \
    --out "$out/recon3d" --workers "$SLURM_CPUS_PER_TASK"
