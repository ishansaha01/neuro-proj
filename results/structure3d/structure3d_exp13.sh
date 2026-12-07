#!/bin/bash
set -euo pipefail
cd /scratch/network/is1893/neuro-proj-structure
source scripts/adroit/env.sh
export PYTHONPATH=$PWD/src
D=/scratch/network/is1893/neuro-proj/outputs
P=/scratch/network/is1893/neuro-proj-speedprior/outputs
E=$P/dps_exp13
for s in 0 1 2; do
  if [ $s = 0 ]; then SUBJECT=$D/recon3d/seed0; OP=$P/refine_speed/signal/op_final.npy
  else SUBJECT=$P/subjects/seed$s/recon3d; OP=$P/refine_speed/seed${s}_signal/op_final.npy; fi
  echo "subject $s"
  python -W ignore scripts/score_structure3d.py --subject $SUBJECT --prior-data $D/prior3d/dataset.npz \
    --operators "fitted skull (8a/9)=$OP" \
    --volumes "diffusion, fitted, exp 12 (Gaussian, 4)=$P/dps_evidence/seed$s/dps_skull_das_fitted.npy" "diffusion, fitted, 13a (Gaussian, 16)=$E/gaussian16/seed$s/dps_skull_das_fitted.npy" "diffusion, fitted, 13b (isotropic, 4)=$E/isotropic4/seed$s/dps_skull_das_fitted.npy" "diffusion, fitted, 13c (isotropic, 16)=$E/isotropic16/seed$s/dps_skull_das_fitted.npy" \
    --out $P/structure3d/exp13_seed$s.json
done
