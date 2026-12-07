import json, numpy as np
from neurosim.common.io import load_bundle
from neurosim.common.grid import Grid3D, sample_volume
from neurosim.data.volume import blood_to_noise
from neurosim.data.types import BEAMFORMERS
out = {}
for seed in range(8):
    base = f"outputs/sim3d_seeds/seed{seed}"
    a, attrs = load_bundle(f"{base}/run3d.h5")
    p = json.load(open(f"{base}/payload.json"))
    C = p["ct"]; grid = Grid3D(tuple(C["shape"]), C["spacing_mm"] * 1e-3, tuple(v * 1e-3 for v in C["origin_mm"]))
    o = np.array(p["probe"]["origin_mm"]) * 1e-3; ax = np.array(p["probe"]["axes"])
    depth = np.arange(0, 40e-3, 0.25e-3)
    bone_mm = []
    for dx, dy in [(0, 0), (6e-3, 0), (-6e-3, 0), (0, 6e-3), (0, -6e-3)]:
        pts = o + dx * ax[0] + dy * ax[1] + depth[:, None] * ax[2]
        hu = sample_volume(a["ct_hu"], grid, pts, order=1)
        bone_mm.append(float((hu >= C["bone_threshold_hu"]).sum() * 0.25))
    act = a["activation"]; mask = act > 0.5
    zs = np.array(p["imaging"]["axes_mm"][2])
    k = np.nonzero(mask)
    lab = a["label"].astype(bool)
    snr = {}
    for key in BEAMFORMERS:
        b = blood_to_noise(a[f"power_doppler/{key}"], a[f"noise_floor/{key}"])
        snr[key] = float(np.median(b[~lab][:, mask]))  # rest-image blood-to-noise in the active region
    out[seed] = {
        "bone_under_probe_mm": round(float(np.mean(bone_mm)), 1),
        "bone_range_mm": [min(bone_mm), max(bone_mm)],
        "active_voxels": int(mask.sum()),
        "active_depth_mm": [round(float(zs[k[2]].min()), 0), round(float(zs[k[2]].max()), 0)],
        "baseline_cbv_active": round(float(a["cbv_baseline"][mask].mean()), 4),
        "blood_to_noise_active_rest": {kk: round(v, 3) for kk, v in snr.items()},
    }
print(json.dumps(out))
