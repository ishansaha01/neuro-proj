#!/bin/bash
set -euo pipefail
cd /scratch/network/is1893/neuro-proj-structure
source scripts/adroit/env.sh
export PYTHONPATH=$PWD/src
D=/scratch/network/is1893/neuro-proj/outputs
P=/scratch/network/is1893/neuro-proj-speedprior/outputs
for s in 0 1 2; do
  if [ $s = 0 ]; then SUBJECT=$D/recon3d/seed0; RUN=$D/sim3d/run3d.h5; OP=$P/refine_speed/signal/op_final.npy
  else SUBJECT=$P/subjects/seed$s/recon3d; RUN=$P/subjects/seed$s/run/run3d.h5; OP=$P/refine_speed/seed${s}_signal/op_final.npy; fi
  echo "subject $s"
  python -W ignore scripts/score_noisy_change3d.py --subject $SUBJECT --run $RUN --prior-data $D/prior3d/dataset.npz \
    --operators "fitted skull (8a/9)=$OP" --out $P/noisy_change/seed$s.json
done
