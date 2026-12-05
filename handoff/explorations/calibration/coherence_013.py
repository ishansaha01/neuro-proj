"""Exploration (not part of the repo): the scenes, members and perturbations of E-RECON-013,
scored with the brightness criterion (as the eval) and with a coherence criterion.

Coherence of pixel p for K contiguous receive sub-apertures: C_p = r_full / mean_k r_k, with
r the blood-power-to-noise-floor ratio of the full-aperture beamformer and of each
sub-aperture beamformer (same model weights, the other elements switched off). C_p is K when
the sub-aperture sums add in phase with equal power, 1 when they add incoherently.
Criterion: log mean_p C_p (per pixel), and, as a variant, log of (sum_p r_full / sum_p mean_k r_k).

Primary variant, fixed before the first run: K = 4, per-pixel. Usage: python coherence_013.py <repo>
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

repo = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    "e013", repo / "evals/recon/test_e_recon_013_focus_criterion_maximum.py")
e013 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e013)

from neurosim.common.config import from_dict, load_yaml  # noqa: E402
from neurosim.common.seeding import SeedTree  # noqa: E402
from neurosim.data.config import RunConfig  # noqa: E402
from neurosim.fus.config import imaging_setup  # noqa: E402
from neurosim.recon import scanner  # noqa: E402
from neurosim.recon.family_scene import bent_ray_case, draw_member, with_member_skull  # noqa: E402
from neurosim.recon.rebeamform import Weights, model_weights, weight_model  # noqa: E402
from neurosim.recon.skull_model import parameter_tensors  # noqa: E402

KS = (2, 4, 8)


def subaperture_ratios(record, weights: Weights, k: int) -> torch.Tensor:
    """r_k for K contiguous receive sub-apertures: (K, n_sel)."""
    n_elements = weights.rx_phase.shape[1]
    edges = np.linspace(0, n_elements, k + 1).round().astype(int)
    tx_energy = weights.tx_phase.abs().square().sum(dim=1)  # (nf, n_sel)
    out = []
    for first, last in zip(edges[:-1], edges[1:]):
        mask = torch.zeros(n_elements, dtype=weights.rx_phase.real.dtype)
        mask[first:last] = 1.0
        rx = weights.rx_phase * mask[None, :, None]
        squared = (tx_energy * rx.abs().square().sum(dim=1)).sum(dim=0)
        out.append(scanner.signal_to_floor(
            record, Weights(weights.tx_phase, rx, weights.unit_response, squared)))
    return torch.stack(out)


def criteria(record, weights: Weights) -> dict[str, float]:
    full = scanner.signal_to_floor(record, weights)
    values = {"brightness": float(torch.log(full.mean()))}
    for k in KS:
        sub = subaperture_ratios(record, weights, k).mean(dim=0)
        values[f"coherence_k{k}"] = float(torch.log((full / sub).mean()))
        values[f"coherence_sum_k{k}"] = float(torch.log(full.sum() / sub.sum()))
    return values


def main() -> None:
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
        weights = weight_model(family, scene.pixel_grid, imaging_setup(scene.imaging).sequence,
                               scene.imaging.beamforming, pixels)

        def at(member):
            with torch.no_grad():
                return criteria(record, model_weights(weights, *parameter_tensors(family, member)))

        true = at(truth)
        nominal = at(family.nominal_parameters())
        perturbed = [at(e013._perturbed(family, truth, rng)) for _ in range(e013.N_PERTURBATIONS)]
        rows = {}
        for name in true:
            rivals = [nominal[name]] + [p[name] for p in perturbed]
            rows[name] = {"true": true[name], "nominal": nominal[name],
                          "best_perturbation": max(p[name] for p in perturbed),
                          "margin": true[name] - max(rivals),
                          "wins": int(sum(true[name] > r for r in rivals))}
        results[seed] = rows
        print(f"seed {seed} ({time.time() - start:.0f} s, {scene.bank_skull.transducer.n_elements} elements, "
              f"{pixels.size} pixels)")
        for name, row in rows.items():
            print(f"  {name:18s} true {row['true']:+.4f} nominal {row['nominal']:+.4f} "
                  f"best pert {row['best_perturbation']:+.4f} margin {row['margin']:+.4f} "
                  f"wins {row['wins']}/9", flush=True)
    print("\nsmallest margin over seeds:")
    for name in results[3]:
        print(f"  {name:18s} {min(results[s][name]['margin'] for s in results):+.4f}  "
              f"wins {sum(results[s][name]['wins'] for s in results)}/27")
    Path(sys.argv[2]).write_text(json.dumps(results, indent=1))


main()
