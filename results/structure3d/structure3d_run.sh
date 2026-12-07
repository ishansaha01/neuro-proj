#!/bin/bash
set -euo pipefail
cd /scratch/network/is1893/neuro-proj-structure
source scripts/adroit/env.sh
export PYTHONPATH=$PWD/src
D=/scratch/network/is1893/neuro-proj/outputs
P=/scratch/network/is1893/neuro-proj-speedprior/outputs
OUT=$P/structure3d
for s in 0 1 2; do
  if [ $s = 0 ]; then SUBJECT=$D/recon3d/seed0; OP=$P/refine_speed/signal/op_final.npy; EXTRA="fitted skull (11b)=$P/guide_speed/skull_basis/op_final.npy"
  else SUBJECT=$P/subjects/seed$s/recon3d; OP=$P/refine_speed/seed${s}_signal/op_final.npy; EXTRA=""; fi
  V=$P/dps_evidence/seed$s
  echo "subject $s"
  python -W ignore scripts/score_structure3d.py --subject $SUBJECT --prior-data $D/prior3d/dataset.npz \
    --operators "fitted skull (8a/9)=$OP" ${EXTRA:+"$EXTRA"} \
    --volumes "diffusion, CT formula skull (exp 12)=$V/dps_skull_das_ct.npy" "diffusion, fitted skull (exp 12)=$V/dps_skull_das_fitted.npy" "diffusion, true skull (exp 12)=$V/dps_skull_das_oracle.npy" \
    --noise-scales 1 3 --out $OUT/seed$s.json
done
