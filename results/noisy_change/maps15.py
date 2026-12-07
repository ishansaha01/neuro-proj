"""Maps of experiment 15 for one subject, for a figure (not a result: scores are in seed<n>.json)."""
import sys, numpy as np
from neurosim.recon.control3d import load_subject, noisy_images
from neurosim.recon.metrics import task_change_map
from neurosim.recon.volume_inverse import (EVIDENCE_COMPARISON_GRID, GAUSSIAN_PRIOR_COMPONENTS, GCV_ALPHAS,
    change_estimate, change_image, gaussian_prior, operator_evidence, operator_gain)
D = "/scratch/network/is1893/neuro-proj/outputs"; P = "/scratch/network/is1893/neuro-proj-speedprior/outputs"
s = int(sys.argv[1])
S = load_subject(f"{P}/subjects/seed{s}/recon3d"); run = f"{P}/subjects/seed{s}/run/run3d.h5"
prior = gaussian_prior(np.load(f"{D}/prior3d/dataset.npz")["train"], GAUSSIAN_PRIOR_COMPONENTS)
y = noisy_images(S, run, "skull_das"); L = S.labels; floor = S.noise_floor("skull_das")[:, None]
d, sd = change_image(y, L)
ops = {"true": S.problem("skull_das", "op_skull_das")[0], "ct": S.problem("skull_das", "pred_skull_das")[0],
       "fitted": np.load(f"{P}/refine_speed/seed{s}_signal/op_final.npy").astype(np.float64) / floor}
out = {"truth": task_change_map(S.truth, L), "mask": S.mask, "change": d.reshape(S.shape)}
for k, b in ops.items():
    out[f"perimage_{k}"] = task_change_map(S.volumes(operator_evidence(b, y, prior, S.cell_volume, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID).estimate), L)
    out[f"pooled_{k}"] = change_estimate(b * operator_gain(b * S.cell_volume, y, prior.mean) * S.cell_volume, d, sd, prior).estimate.reshape(S.shape)
np.savez(f"{P}/noisy_change/maps_seed{s}.npz", **out); print("ok")
