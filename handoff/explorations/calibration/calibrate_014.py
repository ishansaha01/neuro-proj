"""Exploration 4 (not part of the repo): E-RECON-014's scenes, members, stages and metric,
with the calibration's pixel score swapped. `recon.focus` calls `signal_to_floor(record,
weights)` and maximises log mean_p of what it returns; here that function is replaced by
- brightness: the repository's own (must reproduce the registry's ratios);
- coherence_k8: r_full / mean_k r_k over 8 contiguous receive sub-apertures.
Usage: python calibrate_014.py <repo> <out.json> <criterion> [seeds...]
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

repo, out_path, name = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
seeds = [int(v) for v in sys.argv[4:]] or [3, 4, 5, 6, 7]
spec = importlib.util.spec_from_file_location(
    "e014", repo / "evals/recon/test_e_recon_014_focus_calibration_identifiability.py")
e014 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e014)

from neurosim.common.config import from_dict, load_yaml  # noqa: E402
from neurosim.common.seeding import SeedTree  # noqa: E402
from neurosim.data.config import RunConfig  # noqa: E402
from neurosim.fus.config import imaging_setup  # noqa: E402
from neurosim.recon import focus, scanner  # noqa: E402
from neurosim.recon.family_scene import bent_ray_case, draw_member, with_member_skull  # noqa: E402
from neurosim.recon.metrics import travel_time_error  # noqa: E402
from neurosim.recon.rebeamform import Weights, weight_model  # noqa: E402
from neurosim.recon.skull_model import delay_only, model_bank  # noqa: E402
from neurosim.data.scene import power_doppler_operator  # noqa: E402
from neurosim.recon.metrics import map_correlation  # noqa: E402

K = 8


def coherence(record, weights: Weights) -> torch.Tensor:
    full = scanner.signal_to_floor(record, weights)
    n_elements = weights.rx_phase.shape[1]
    edges = np.linspace(0, n_elements, K + 1).round().astype(int)
    tx_energy = weights.tx_phase.abs().square().sum(dim=1)
    sub = 0.0
    for first, last in zip(edges[:-1], edges[1:]):
        mask = torch.zeros(n_elements, dtype=weights.rx_phase.real.dtype)
        mask[first:last] = 1.0
        rx = weights.rx_phase * mask[None, :, None]
        squared = (tx_energy * rx.abs().square().sum(dim=1)).sum(dim=0)
        sub = sub + scanner.signal_to_floor(
            record, Weights(weights.tx_phase, rx, weights.unit_response, squared))
    return full / (sub / K)


if name == "coherence_k8":
    focus.signal_to_floor = coherence
elif name != "brightness":
    raise SystemExit(f"unknown criterion {name}")

cfg = from_dict(RunConfig, load_yaml(e014.CONFIG))
results = {}
for seed in seeds:
    start = time.time()
    scene, trials, family = bent_ray_case(cfg, seed, e014.SKULL_MODEL)
    tree = SeedTree(seed)
    truth = draw_member(family, tree, e014.LATERAL_SPEED_SIGMA, e014.STREAM_SUB)
    scene = with_member_skull(scene, family, truth)
    rng = tree.rng("recon_sampling", e014.STREAM_SUB)
    brain = np.flatnonzero(np.asarray(scene.brain_mask).reshape(-1))
    pixels = np.sort(rng.choice(brain, size=min(e014.FOCUS.n_pixels, brain.shape[0]), replace=False))
    record = scanner.record_channel_data(scene, trials, e014.FOCUS.source_refinement)
    sequence = imaging_setup(scene.imaging).sequence
    weights = [weight_model(family, scene.pixel_grid, sequence, scene.imaging.beamforming, group)
               for group in focus.pixel_groups(pixels, e014.FOCUS.pixels_per_pass)]
    result = focus.calibrate(record, family, weights, e014.FOCUS)
    calibrated = model_bank(family, result.parameters)
    row = {}
    for gauge in ("common", "node"):
        before = travel_time_error(scene.bank_ct, scene.bank_skull, gauge)
        after = travel_time_error(calibrated, scene.bank_skull, gauge)
        row[gauge] = {"nominal_ns": 1e9 * before, "calibrated_ns": 1e9 * after, "ratio": after / before}
    row["criterion_gain"] = result.criterion - result.criterion_start
    # Image-level outcome: the expected time-averaged blood image of each delay-only
    # beamformer against the true mean CBV map, inside the brain.
    setup = imaging_setup(scene.imaging)
    mean_cbv = np.asarray(trials.cbv, dtype=np.float64).mean(axis=0)
    mask = np.asarray(scene.brain_mask, dtype=bool)
    for label, bank in (("nominal", scene.bank_ct), ("calibrated", calibrated), ("true", scene.bank_skull)):
        operator = power_doppler_operator(scene.bank_skull, delay_only(bank), setup, scene.imaging.beamforming, 1)
        image = (operator.astype(np.float64) @ (mean_cbv.reshape(-1) * scene.cell_area)).reshape(mean_cbv.shape)
        row[f"image_correlation_{label}"] = map_correlation(image, mean_cbv, mask)
    row["evaluations"] = result.n_evaluations
    results[seed] = row
    print(f"{name} seed {seed}: error {row['common']['nominal_ns']:.1f} -> "
          f"{row['common']['calibrated_ns']:.1f} ns (ratio {row['common']['ratio']:.3f}); focusing "
          f"error {row['node']['nominal_ns']:.1f} -> {row['node']['calibrated_ns']:.1f} ns (ratio "
          f"{row['node']['ratio']:.3f}); criterion gain {row['criterion_gain']:+.4f}; "
          f"{row['evaluations']} evaluations, {time.time() - start:.0f} s; image correlation with true CBV: "
          f"nominal {row['image_correlation_nominal']:.3f}, calibrated {row['image_correlation_calibrated']:.3f}, "
          f"true delays {row['image_correlation_true']:.3f}", flush=True)
ratios = [results[s]["common"]["ratio"] for s in results]
print(f"{name}: median ratio {np.median(ratios):.3f}, max ratio {max(ratios):.3f} "
      f"(eval bar: median < 0.5 and max < 1.0)")
Path(out_path).write_text(json.dumps(results, indent=1))
