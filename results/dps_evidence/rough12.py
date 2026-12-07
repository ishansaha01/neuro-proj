"""Experiment 12's reported-only roughness, plus a per-image spread diagnostic."""
import json, sys, numpy as np
from neurosim.recon.control3d import load_subject
from neurosim.recon.volume_inverse import GAUSSIAN_PRIOR_COMPONENTS, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID, gaussian_prior, operator_evidence
D = "/scratch/network/is1893/neuro-proj/outputs"
prior = gaussian_prior(np.load(f"{D}/prior3d/dataset.npz")["train"], GAUSSIAN_PRIOR_COMPONENTS)
out = {}
for s in (0, 1, 2):
    S = load_subject(f"{D}/recon3d/seed0" if s == 0 else f"outputs/subjects/seed{s}/recon3d")
    op = "outputs/refine_speed/signal/op_final.npy" if s == 0 else f"outputs/refine_speed/seed{s}_signal/op_final.npy"
    L = S.labels
    change = lambda v: v[L == 1].mean(0) - v[L == 0].mean(0)
    rough = lambda c: float(sum(np.mean(np.diff(c, axis=a) ** 2) for a in range(3)) / np.mean(c ** 2))
    def spread(v):
        """RMS over task images of each image's deviation from the task mean, over the RMS of the change map."""
        t = v[L == 1]; return float(np.sqrt(np.mean((t - t.mean(0)) ** 2)) / np.sqrt(np.mean(change(v) ** 2)))
    _, y = S.problem("skull_das", "op_skull_das")
    floor = S.noise_floor("skull_das")[:, None]
    rows = {"truth": S.truth}
    for name, b in (("ct", S.problem("skull_das", "pred_skull_das")[0]), ("fitted", np.load(op).astype(np.float64) / floor)):
        rows[f"{name} MAP"] = S.volumes(operator_evidence(b, y, prior, S.cell_volume, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID).estimate)
        rows[f"{name} diffusion"] = np.load(f"outputs/dps_evidence/seed{s}/dps_skull_das_{name}.npy")
    rows["oracle diffusion"] = np.load(f"outputs/dps_evidence/seed{s}/dps_skull_das_oracle.npy")
    out[s] = {k: {"roughness": rough(change(v)), "per_image_spread": spread(v)} for k, v in rows.items()}
    print(s, json.dumps({k: {m: round(x, 3) for m, x in v.items()} for k, v in out[s].items()}), flush=True)
json.dump(out, open("outputs/dps_evidence/roughness.json", "w"), indent=1)
