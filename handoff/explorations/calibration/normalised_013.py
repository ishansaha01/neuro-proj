"""Exploration 2 (not part of the repo): as coherence_013.py, but every member's weights are
also built from its re-traced bank (exact travel times of the real backend), not only from
the calibration's fixed-path shortcut. Separates two possible causes of E-RECON-013's
failure: the criterion itself, or the shortcut's travel-time error.
Usage: python coherence_013_exact.py <repo> <out.json>
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

repo = Path(sys.argv[1])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e013 = load("e013", repo / "evals/recon/test_e_recon_013_focus_criterion_maximum.py")
OUT = sys.argv[2]

from neurosim.common.config import from_dict, load_yaml  # noqa: E402
from neurosim.common.constants import C_REF  # noqa: E402
from neurosim.common.seeding import SeedTree  # noqa: E402
from neurosim.data.config import RunConfig  # noqa: E402
from neurosim.fus.config import imaging_setup  # noqa: E402
from neurosim.fus.operators import weight_factors  # noqa: E402
from neurosim.fus.types import GreensBank  # noqa: E402
from neurosim.recon import scanner  # noqa: E402
from neurosim.recon.family_scene import bent_ray_case, draw_member, with_member_skull  # noqa: E402
from neurosim.recon.metrics import travel_time_error  # noqa: E402
from neurosim.recon.rebeamform import Weights, _unit_phasor, model_weights, weight_model  # noqa: E402
from neurosim.recon.skull_model import model_bank, parameter_tensors  # noqa: E402

KS = (4, 8)


def subaperture_ratios(record, weights, k):
    n_elements = weights.rx_phase.shape[1]
    edges = np.linspace(0, n_elements, k + 1).round().astype(int)
    tx_energy = weights.tx_phase.abs().square().sum(dim=1)
    out = []
    for first, last in zip(edges[:-1], edges[1:]):
        mask = torch.zeros(n_elements, dtype=weights.rx_phase.real.dtype)
        mask[first:last] = 1.0
        rx = weights.rx_phase * mask[None, :, None]
        squared = (tx_energy * rx.abs().square().sum(dim=1)).sum(dim=0)
        out.append(scanner.signal_to_floor(
            record, Weights(weights.tx_phase, rx, weights.unit_response, squared)))
    return torch.stack(out)


def masked(weights, mask):
    return Weights(weights.tx_phase, weights.rx_phase * mask[None, :, None],
                   weights.unit_response, weights.squared_weights)


def pair_coherence(record, weights, k):
    """Re rho_kl = Re E[S_k S_l*] / sqrt(E|S_k|^2 E|S_l|^2) for every pair of K contiguous
    receive sub-apertures, by polarisation: (P_{k+l} - P_k - P_l) / (2 sqrt(P_k P_l)).
    Returns (all-pairs mean, adjacent-pairs mean), each (n_sel,)."""
    n_elements = weights.rx_phase.shape[1]
    edges = np.linspace(0, n_elements, k + 1).round().astype(int)
    masks = []
    for first, last in zip(edges[:-1], edges[1:]):
        mask = torch.zeros(n_elements, dtype=weights.rx_phase.real.dtype)
        mask[first:last] = 1.0
        masks.append(mask)
    single = [scanner.mean_blood_power(record, masked(weights, m)) for m in masks]
    every, adjacent = [], []
    for a in range(k):
        for b in range(a + 1, k):
            both = scanner.mean_blood_power(record, masked(weights, masks[a] + masks[b]))
            rho = (both - single[a] - single[b]) / (2.0 * torch.sqrt(single[a] * single[b]))
            every.append(rho)
            if b == a + 1:
                adjacent.append(rho)
    return torch.stack(every).mean(dim=0), torch.stack(adjacent).mean(dim=0)


def criteria(record, weights):
    full = scanner.signal_to_floor(record, weights)
    values = {"brightness": float(torch.log(full.mean()))}
    sub = subaperture_ratios(record, weights, 8).mean(dim=0)
    values["coherence_k8"] = float(torch.log((full / sub).mean()))
    for k in KS:
        every, adjacent = pair_coherence(record, weights, k)
        values[f"rho_all_k{k}"] = float(every.mean())
        values[f"rho_adj_k{k}"] = float(adjacent.mean())
    return values


def node_list(family, pixel_grid, sequence, beamforming, pixels):
    """The ROI nodes of `rebeamform.weight_model`, in its order."""
    grid_bank = GreensBank(
        freqs=family.freqs, roi=family.roi,
        B=np.broadcast_to(np.complex64(1.0),
                          (family.freqs.size, family.transducer.n_elements, *family.roi.shape)),
        c_ref=C_REF, transducer=family.transducer, backend="analytic")
    factors = weight_factors(grid_bank, pixel_grid, sequence, beamforming, pixels)
    return np.unique(factors.nodes)


def exact_weights(model, bank, nodes):
    """Delay-only weights from a traced bank: the tail of `rebeamform.model_weights` with the
    bank's own unit phasors at the nodes."""
    values = torch.from_numpy(
        np.ascontiguousarray(bank.B.reshape(bank.B.shape[0], bank.B.shape[1], -1)[:, :, nodes]))
    magnitude = values.abs()
    at_nodes = torch.where(magnitude > 0, values / torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)), torch.zeros_like(values))
    at_pixels = sum(model.corner_weight[c] * at_nodes[:, :, model.corner[c]] for c in range(4))
    receive = model.reference * at_pixels
    transmit = model.tx_phasors @ receive
    rx_unit, rx_magnitude = _unit_phasor(receive)
    tx_phase, tx_magnitude = _unit_phasor(transmit)
    rx_phase = rx_unit * model.apodization
    unit_response = torch.einsum("f,fp,fp->p", model.pulse, tx_magnitude.sum(dim=1),
                                 (rx_magnitude * model.apodization).sum(dim=1))
    squared = (tx_phase.abs().square().sum(dim=1) * rx_phase.abs().square().sum(dim=1)).sum(dim=0)
    return Weights(tx_phase, rx_phase, unit_response, squared)


def main(out_path):
    cfg = from_dict(RunConfig, load_yaml(e013.CONFIG))
    results = {}
    for seed in (3, 4, 5):
        start = time.time()
        scene, trials, family = bent_ray_case(cfg, seed, e013.SKULL_MODEL)
        tree = SeedTree(seed)
        truth = draw_member(family, tree, e013.LATERAL_SPEED_SIGMA, e013.STREAM_SUB)
        scene = with_member_skull(scene, family, truth)
        rng = tree.rng("recon_sampling", e013.STREAM_SUB)
        brain = np.flatnonzero(np.asarray(scene.brain_mask).reshape(-1))
        pixels = np.sort(rng.choice(brain, size=min(e013.N_PIXELS, brain.shape[0]), replace=False))
        record = scanner.record_channel_data(scene, trials, 1)
        sequence = imaging_setup(scene.imaging).sequence
        weights = weight_model(family, scene.pixel_grid, sequence, scene.imaging.beamforming, pixels)
        nodes = node_list(family, scene.pixel_grid, sequence, scene.imaging.beamforming, pixels)
        members = {"true": truth, "nominal": family.nominal_parameters()}
        for i in range(e013.N_PERTURBATIONS):
            members[f"perturbed{i}"] = e013._perturbed(family, truth, rng)
        rows = {}
        for name, member in members.items():
            bank = model_bank(family, member)
            with torch.no_grad():
                shortcut = criteria(record, model_weights(weights, *parameter_tensors(family, member)))
                exact = criteria(record, exact_weights(weights, bank, nodes))
            rows[name] = {
                "error_ns": 1e9 * travel_time_error(bank, scene.bank_skull, "common"),
                "focus_error_ns": 1e9 * travel_time_error(bank, scene.bank_skull, "node"),
                **{f"shortcut_{k}": v for k, v in shortcut.items()},
                **{f"exact_{k}": v for k, v in exact.items()},
            }
        results[seed] = rows
        print(f"\nseed {seed} ({time.time() - start:.0f} s)")
        keys = [k for k in rows["true"] if k not in ("error_ns", "focus_error_ns")]
        print(f"  {'member':11s} {'err ns':>7s} {'foc ns':>7s} " + " ".join(f"{k[:18]:>18s}" for k in keys))
        for name, row in rows.items():
            print(f"  {name:11s} {row['error_ns']:7.1f} {row['focus_error_ns']:7.1f} "
                  + " ".join(f"{row[k]:+18.4f}" for k in keys), flush=True)
        for k in keys:
            rivals = [rows[m][k] for m in rows if m != "true"]
            print(f"  {k:28s} margin {rows['true'][k] - max(rivals):+.4f}  wins "
                  f"{sum(rows['true'][k] > r for r in rivals)}/9")
    print("\nover the three seeds:")
    for k in keys:
        margins = [results[s]["true"][k] - max(results[s][m][k] for m in results[s] if m != "true") for s in results]
        wins = sum(results[s]["true"][k] > results[s][m][k] for s in results for m in results[s] if m != "true")
        print(f"  {k:28s} smallest margin {min(margins):+.4f}  wins {wins}/27")
    Path(out_path).write_text(json.dumps(results, indent=1))


main(OUT)
