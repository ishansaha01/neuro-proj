"""How coarse may a hidden_c estimate be? Rebuild the skull_das operator through the
CT-visible medium plus a smoothed copy of the true hidden_c, and score it against the truth.
Case 0: the skull mean of hidden_c only; cases 1..: Gaussian smoothing sigma [mm] inside the
skull (normalised convolution, so the skull edge is not diluted by the zeros outside it)."""
import dataclasses, json, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (VolumeRunConfig, dense_pd_operator, matrix_transducer,
    medium_grid_3d, probe_frame, roi_grid, sequence_3d)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank
from neurosim.head.ablations import apply_skull_effects, remove_hidden_sound_speed
from neurosim.head.generate import generate_head
from neurosim.head.materials import skull_mask
from neurosim.head.plane import sample_frame
from neurosim.recon.metrics import operator_agreement

SIGMAS_MM = [None, 0.5, 1.0, 2.0, 3.0, 5.0]
case = int(sys.argv[1]); sigma_mm = SIGMAS_MM[case]
cfg = from_dict(VolumeRunConfig, load_yaml("configs/sim3d_demo.yaml")); tree = SeedTree(0)
t0 = time.time()
head = generate_head(cfg.head, tree); tr = matrix_transducer(cfg); frame = probe_frame(head, cfg)
grid = medium_grid_3d(cfg, tr); roi = roi_grid(cfg)
true = apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)
visible = remove_hidden_sound_speed(true)
skull = skull_mask(true.labels); hc = true.hidden_c.astype(np.float64)
if sigma_mm is None:
    est = np.where(skull, hc[skull].mean(), 0.0)
else:
    s = sigma_mm * 1e-3 / grid.spacing
    m = skull.astype(np.float64)
    est = np.where(skull, gaussian_filter(hc * m, s) / np.maximum(gaussian_filter(m, s), 1e-12), 0.0)
medium = dataclasses.replace(visible, sound_speed=(visible.sound_speed + est).astype(np.float32))
freqs = band_frequencies(tr, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db)
bank = bent_ray3d_bank(medium, tr, roi, cfg.bent_ray)
pred = dense_pd_operator(bank, RayBank.homogeneous(tr, roi, C_REF), freqs, cfg.voxels.grid(),
                         sequence_3d(cfg), cfg.beamforming)
truth = np.load("outputs/recon3d/seed0/op_skull_das.npy")
res = {"case": "mean_only" if sigma_mm is None else f"sigma_{sigma_mm}mm", "sigma_mm": sigma_mm,
       "operator": operator_agreement(truth, pred),
       "hidden_c_rms_skull": float(np.sqrt(np.mean(hc[skull] ** 2))),
       "residual_rms_skull": float(np.sqrt(np.mean((hc - est)[skull] ** 2))),
       "estimate_rms_skull": float(np.sqrt(np.mean(est[skull] ** 2))),
       "seconds": time.time() - t0}
out = Path("outputs/diag/hidden_blur"); out.mkdir(parents=True, exist_ok=True)
(out / f"seed0_{res['case']}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
