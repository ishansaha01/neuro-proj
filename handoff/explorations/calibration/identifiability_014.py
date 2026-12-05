"""Exploration 5 (not part of the repo): which parameters of the skull family does the focus
criterion identify? E-RECON-014's scenes and settings, with parts of the family held fixed,
and the travel-time error scored after removing what a focus criterion cannot see.

Runs per scene and criterion (brightness, coherence_k8):
  free            all parameters from the nominal member (the eval; harness check)
  lateral_only    HU-map constants fixed at their TRUE values, lateral modes from 0
  constants_only  lateral modes fixed at their TRUE values, constants from nominal
  from_truth      all parameters free, started AT the true member (is the truth a maximum?)
Error gauges, per field point (node), amplitude-weighted over elements:
  common          one delay removed over everything (the eval's metric)
  piston          a delay per node removed (the eval's "focusing" error)
  tilt            + a slope across the aperture per node (moves the focus sideways)
  defocus         + a curvature across the aperture per node (moves the focus in depth)
Usage: python identifiability_014.py <repo> <out.json> [seeds...]
"""
import importlib.util
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

repo, out_path = Path(sys.argv[1]), sys.argv[2]
seeds = [int(v) for v in sys.argv[3:]] or [3, 4, 5, 6, 7]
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
from neurosim.recon.metrics import bank_delays  # noqa: E402
from neurosim.recon.rebeamform import Weights, weight_model  # noqa: E402
from neurosim.recon.skull_model import SkullParameters, model_bank  # noqa: E402

K = 8
CFG = e014.FOCUS
BRIGHTNESS = scanner.signal_to_floor


def coherence(record, weights: Weights) -> torch.Tensor:
    full = BRIGHTNESS(record, weights)
    n_elements = weights.rx_phase.shape[1]
    edges = np.linspace(0, n_elements, K + 1).round().astype(int)
    tx_energy = weights.tx_phase.abs().square().sum(dim=1)
    sub = 0.0
    for first, last in zip(edges[:-1], edges[1:]):
        mask = torch.zeros(n_elements, dtype=weights.rx_phase.real.dtype)
        mask[first:last] = 1.0
        rx = weights.rx_phase * mask[None, :, None]
        squared = (tx_energy * rx.abs().square().sum(dim=1)).sum(dim=0)
        sub = sub + BRIGHTNESS(record, Weights(weights.tx_phase, rx, weights.unit_response, squared))
    return full / (sub / K)


def errors(model, true, element_x) -> dict[str, float]:
    """Weighted rms travel-time error [ns] in the four gauges (module docstring)."""
    model_delay, model_amplitude = bank_delays(model)
    true_delay, true_amplitude = bank_delays(true)
    weight = true_amplitude * (model_amplitude > 0.0)
    difference = model_delay - true_delay
    out = {"common": difference - (weight * difference).sum() / weight.sum()}
    x = element_x / np.abs(element_x).max()
    for name, order in (("piston", 0), ("tilt", 1), ("defocus", 2)):
        basis = np.stack([x**p for p in range(order + 1)], axis=1)  # (n_elements, order + 1)
        residual = np.zeros_like(difference)
        for node in range(difference.shape[1]):
            w = weight[:, node]
            if np.count_nonzero(w) <= order + 1:
                continue
            root = np.sqrt(w)
            coefficients, *_ = np.linalg.lstsq(basis * root[:, None], difference[:, node] * root, rcond=None)
            residual[:, node] = difference[:, node] - basis @ coefficients
        out[name] = residual
    return {name: 1e9 * float(np.sqrt((weight * r**2).sum() / weight.sum())) for name, r in out.items()}


def optimise(record, weights, pmap, start, free_constants, free_lateral):
    vector = start.clone()
    evaluations = 0
    for n_modes in CFG.mode_stages:
        mask = torch.zeros_like(vector)
        if free_constants:
            mask[:3] = 1.0
        if free_lateral:
            mask[3:3 + n_modes] = 1.0
        if float(mask.sum()) == 0.0:
            continue
        x = vector.clone().requires_grad_(True)
        optimiser = torch.optim.LBFGS([x], max_iter=CFG.iterations_per_stage,
                                      max_eval=math.ceil(2.5 * CFG.iterations_per_stage),
                                      line_search_fn="strong_wolfe")
        fixed = vector.clone()

        def closure():
            nonlocal evaluations
            optimiser.zero_grad()
            full = torch.where(mask.bool(), x, fixed)
            value, gradient = focus.criterion_and_gradient(record, weights, pmap, full.detach(), CFG.criterion_power)
            log_prior = CFG.prior_weight * pmap.log_prior(full)
            (-log_prior).backward()
            x.grad -= gradient
            x.grad *= mask
            evaluations += 1
            return -(value + log_prior.detach())

        optimiser.step(closure)
        vector = torch.where(mask.bool(), x.detach(), fixed)
    return vector, evaluations


def criterion_at(record, weights, pmap, vector) -> float:
    return float(focus.focus_criterion(focus.member_ratios(record, weights, pmap, vector), CFG.criterion_power))


cfg = from_dict(RunConfig, load_yaml(e014.CONFIG))
results = {}
for seed in seeds:
    scene, trials, family = bent_ray_case(cfg, seed, e014.SKULL_MODEL)
    tree = SeedTree(seed)
    truth = draw_member(family, tree, e014.LATERAL_SPEED_SIGMA, e014.STREAM_SUB)
    scene = with_member_skull(scene, family, truth)
    rng = tree.rng("recon_sampling", e014.STREAM_SUB)
    brain = np.flatnonzero(np.asarray(scene.brain_mask).reshape(-1))
    pixels = np.sort(rng.choice(brain, size=min(CFG.n_pixels, brain.shape[0]), replace=False))
    record = scanner.record_channel_data(scene, trials, CFG.source_refinement)
    sequence = imaging_setup(scene.imaging).sequence
    weights = [weight_model(family, scene.pixel_grid, sequence, scene.imaging.beamforming, group)
               for group in focus.pixel_groups(pixels, CFG.pixels_per_pass)]
    pmap = focus.parameter_map(family)
    element_x = family.transducer.element_x()
    nominal = family.nominal_parameters()
    zero = np.zeros_like(truth.lateral)
    starts = {
        "free": (pmap.to_vector(nominal), True, True),
        "lateral_only": (pmap.to_vector(replace(truth, lateral=zero)), False, True),
        "constants_only": (pmap.to_vector(replace(nominal, lateral=truth.lateral)), True, False),
        "from_truth": (pmap.to_vector(truth), True, True),
    }
    results[seed] = {"nominal_error": errors(scene.bank_ct, scene.bank_skull, element_x)}
    print(f"\nseed {seed}: true c_bone {truth.c_bone:.0f} c_water {truth.c_water:.0f} hu_bone {truth.hu_bone:.0f}; "
          f"nominal c_bone {nominal.c_bone:.0f} c_water {nominal.c_water:.0f} hu_bone {nominal.hu_bone:.0f}")
    print("  nominal CT bank error [ns]: " + ", ".join(f"{k} {v:.1f}" for k, v in results[seed]["nominal_error"].items()), flush=True)
    for name, score in (("brightness", BRIGHTNESS), ("coherence_k8", coherence)):
        focus.signal_to_floor = score
        at_truth = criterion_at(record, weights, pmap, pmap.to_vector(truth))
        results[seed][name] = {"criterion_truth": at_truth}
        for run, (start, free_constants, free_lateral) in starts.items():
            began = time.time()
            start_bank = model_bank(family, pmap.to_parameters(start))
            before = errors(start_bank, scene.bank_skull, element_x)
            vector, evaluations = optimise(record, weights, pmap, start, free_constants, free_lateral)
            member = pmap.to_parameters(vector)
            after = errors(model_bank(family, member), scene.bank_skull, element_x)
            row = {"start_error": before, "end_error": after,
                   "criterion_start": criterion_at(record, weights, pmap, start),
                   "criterion_end": criterion_at(record, weights, pmap, vector),
                   "c_bone": member.c_bone, "c_water": member.c_water, "hu_bone": member.hu_bone,
                   "evaluations": evaluations}
            results[seed][name][run] = row
            print(f"  {name:12s} {run:14s} " + " ".join(
                f"{g} {before[g]:5.1f}->{after[g]:5.1f}" for g in before)
                + f" | criterion {row['criterion_start']:+.3f}->{row['criterion_end']:+.3f} (truth {at_truth:+.3f})"
                + f" | c_bone {member.c_bone:.0f} c_water {member.c_water:.0f} hu {member.hu_bone:.0f}"
                + f" | {time.time() - began:.0f} s", flush=True)
        Path(out_path).write_text(json.dumps(results, indent=1))
