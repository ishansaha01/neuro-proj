"""Rebuild the CT-predicted operator (data through the CT bank, homogeneous beamformer) with
three absorption models and compare each with the true operator op_skull_das."""
import dataclasses, sys, time, h5py, numpy as np
from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.seeding import SeedTree
from neurosim.ct.types import CtVolume
from neurosim.data.ct_prior import ct_medium_maps, prior_hu_mapping
from neurosim.data.volume import (VolumeRunConfig, ct_volume_medium, dense_pd_operator, matrix_transducer,
    medium_grid_3d, probe_frame, roi_grid, sequence_3d)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank
from neurosim.head.ablations import apply_skull_effects
from neurosim.head.generate import generate_head
from neurosim.head.materials import power_law_prefactor
from neurosim.head.plane import sample_frame
from neurosim.head.types import VolumeMedium
cfg = from_dict(VolumeRunConfig, load_yaml("configs/sim3d_demo.yaml")); tree = SeedTree(0)
head = generate_head(cfg.head, tree); tr = matrix_transducer(cfg); frame = probe_frame(head, cfg)
grid = medium_grid_3d(cfg, tr); roi = roi_grid(cfg); voxels = cfg.voxels.grid(); seq = sequence_3d(cfg)
freqs = band_frequencies(tr, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db)
true = apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)
ct = CtVolume(hu=h5py.File("outputs/sim3d/run3d.h5")["ct_hu"][()], grid=head.grid)
ctm, hu, _ = ct_volume_medium(ct, frame, grid, cfg, tree)
skull = cfg.head.materials.skull; y = ctm.alpha_power
mapping = prior_hu_mapping(cfg.ct, cfg.ct_prior, tree)
truth_law = dataclasses.replace(mapping,
    alpha_min=float(power_law_prefactor(skull.absorption_min, skull.absorption_frequency, y)),
    alpha_max=float(power_law_prefactor(skull.absorption_max, skull.absorption_frequency, y)),
    alpha_exponent=skull.absorption_exponent)
print("truth law as alpha0:", truth_law.alpha_min, truth_law.alpha_max, "| CT law:", mapping.alpha_min, mapping.alpha_max, flush=True)
law_medium = VolumeMedium(grid=grid, frame=frame, **ct_medium_maps(hu, truth_law, y, cfg.ct.hu_mapping.bone_threshold_hu, 3))
oracle_attn = dataclasses.replace(ctm, attenuation=true.attenuation)
homogeneous = RayBank.homogeneous(tr, roi, C_REF)
a = np.load("outputs/recon3d/seed0/op_skull_das.npy").astype(np.float64)
exported = np.load("outputs/recon3d/seed0/pred_skull_das.npy").astype(np.float64)
def compare(name, b):
    g = np.sum(a * b) / np.sum(b * b)
    rel = lambda e: np.linalg.norm(e) / np.linalg.norm(a)
    row = np.sum(a * b, 1) / np.maximum(np.sum(b * b, 1), 1e-300)
    corr = np.mean([np.corrcoef(a[i], b[i])[0, 1] for i in range(0, a.shape[0], 7) if b[i].std() > 0])
    print(f"{name:44s} true/pred gain {g:8.2f} ({10*np.log10(g):+5.1f} dB) | error after one gain {rel(a-g*b):.3f} | after per-pixel gains {rel(a-row[:,None]*b):.3f} | PSF corr {corr:.3f}", flush=True)
case = int(sys.argv[1])
if case == 0:
    compare("exported CT operator (Aubry 2003 law)", exported)
for name, medium in [("CT geometry, truth's absorption law", law_medium), ("CT geometry, TRUE absorption map", oracle_attn), ("TRUE medium (sanity: should be exact)", true)][case - 1:case] if case else []:
    t = time.time()
    bank = bent_ray3d_bank(medium, tr, roi, cfg.bent_ray)
    b = dense_pd_operator(bank, homogeneous, freqs, voxels, seq, cfg.beamforming).astype(np.float64)
    compare(f"{name} ({time.time()-t:.0f}s)", b)
