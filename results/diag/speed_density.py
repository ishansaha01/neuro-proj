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
swap = lambda **f: dataclasses.replace(law_medium, **{k: getattr(true, k) for k in f})
cases = {
    0: None,
    1: ("true sound speed (CT density, truth-law absorption)", swap(sound_speed=1)),
    2: ("true density (CT speed, truth-law absorption)", swap(density=1)),
    3: ("true speed + density (truth-law absorption)", swap(sound_speed=1, density=1)),
    4: ("true density + absorption (only CT speed)", swap(density=1, attenuation=1)),
    5: ("true speed + absorption (only CT density)", swap(sound_speed=1, attenuation=1)),
}
if case == 0:
    bone_t, bone_c = true.porosity < 0.99, hu > cfg.ct.hu_mapping.bone_threshold_hu
    bone_t = true.sound_speed > 1700; bone_c = law_medium.sound_speed > 1700
    print("voxels with c>1700: true", bone_t.sum(), "CT", bone_c.sum(), "both", (bone_t & bone_c).sum())
    for k in ("sound_speed", "density", "attenuation"):
        t_, c_ = getattr(true, k), getattr(law_medium, k)
        print(f"{k:12s} in true bone: true mean {t_[bone_t].mean():9.2f} CT mean {c_[bone_t].mean():9.2f} | rms diff (all) {np.sqrt(np.mean((t_-c_)**2)):9.2f}")
    # thickness along depth through probe centre column
    ix, iy = true.sound_speed.shape[0]//2, true.sound_speed.shape[1]//2
    for name, m in (("true", true), ("CT", law_medium)):
        col = np.where(m.sound_speed[ix, iy] > 1700)[0]
        print(name, "centre column bone voxels", col.min() if col.size else None, col.max() if col.size else None, col.size, "spacing", grid.spacing)
else:
    name, medium = cases[case]
    t = time.time()
    bank = bent_ray3d_bank(medium, tr, roi, cfg.bent_ray)
    b = dense_pd_operator(bank, homogeneous, freqs, voxels, seq, cfg.beamforming).astype(np.float64)
    compare(f"{name} ({time.time()-t:.0f}s)", b)
