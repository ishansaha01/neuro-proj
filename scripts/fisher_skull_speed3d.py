"""Fisher information of a subject's images in the skull's hidden speed (D-035, experiment 6).

Usage: ``python scripts/fisher_skull_speed3d.py --config configs/sim3d_demo.yaml --seed 0
--subject outputs/recon3d/seed0 --run outputs/sim3d/run3d.h5 --prior-data
outputs/prior3d/dataset.npz --out outputs/fisher_speed/seed0 --device cuda``.

At the subject's true medium, with rays frozen there, the Fisher information of its noisy
`skull_das` images in the white noise `z` of the Gaussian hidden-speed prior
(`recon.skull_speed3d.HiddenSpeedFisher`), and its largest eigenvalues from `--steps`
Lanczos products (`recon.skull_speed3d.lanczos`). The noise variance is the evidence's best
for the images under the true frozen operator, so this is the information of the run's
images under the evidence's model: one variance (`--noise constant`,
`recon.volume_inverse.operator_evidence`, fine grid) or the speckle form `a + b ybar^2`
(`--noise signal`, `recon.evidence_torch.fit_signal_noise`; D-035 experiment 8). In
`z` the prior is `N(0, I)`: each eigenvalue above 1 is one combination of the hidden speed
the images set better than the prior does.

Writes `result.json` (Ritz values and residual bounds, rewritten after every step, with the
counts above 1, 10 and 100 and provenance) and `modes.npy`, the hidden speed [m/s] of the
leading `--modes` eigenvectors (unit `z` norm), shape (modes, nx, ny, nz).

Scale (demo): `z` has 201 438 values; one product is two frozen-ray passes on the CPU and a
forward-mode and a reverse-mode operator pass on the GPU, about as long as one evaluation
of `scripts/refine_skull_speed3d.py` (under a minute on an A100); the Lanczos basis of 100
steps holds 160 MB.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    VolumeRunConfig,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    roi_grid,
    sequence_3d,
    subject_medium_3d,
)
from neurosim.fus.backends.frozen_ray3d import freeze_rays, travel_times
from neurosim.fus.beamform3d import make_beamformer_3d
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank
from neurosim.head.ablations import remove_hidden_sound_speed
from neurosim.head.generate import generate_head
from neurosim.head.materials import skull_mask
from neurosim.recon.control3d import load_subject, noisy_images
from neurosim.recon.evidence_torch import fit_signal_noise, prior_tensors, signal_noise_variance
from neurosim.recon.forward3d import delay_model_3d, pd_operator_3d
from neurosim.recon.skull_speed3d import HiddenSpeedFisher, gaussian_hidden_speed, lanczos
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_prior,
    operator_evidence,
)

SERIES = "skull_das"
COUNT_LEVELS = (1.0, 10.0, 100.0)


def main(argv: list[str]) -> int:
    """Compute the leading eigenvalues and write them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--noise", choices=("constant", "signal"), default="constant",
                        help="one noise variance, or one growing with the signal")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    start = time.time()
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    subject = load_subject(args.subject)
    meta = json.loads((Path(args.subject) / "meta.json").read_text(encoding="utf-8"))
    run_provenance = provenance(cfg, args.seed)
    if (meta["config_hash"], meta["seed"]) != (run_provenance["config_hash"], args.seed):
        raise ValueError("the subject was exported with another config or seed")
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    head = generate_head(cfg.head, SeedTree(args.seed))
    transducer, roi = matrix_transducer(cfg), roi_grid(cfg)
    grid = medium_grid_3d(cfg, transducer)
    true = subject_medium_3d(head, probe_frame(head, cfg), grid, cfg)
    mask = skull_mask(true.labels)
    micro = cfg.head.microstructure
    prior_hidden = gaussian_hidden_speed(remove_hidden_sound_speed(true).sound_speed, mask,
                                         grid.spacing, micro.hidden_correlation,
                                         micro.porosity_r2)
    freqs = band_frequencies(transducer, cfg.frequencies.n_frequencies,
                             cfg.frequencies.truncation_db)
    homogeneous = RayBank.homogeneous(transducer, roi, C_REF)
    voxels, sequence = cfg.voxels.grid(), sequence_3d(cfg)
    beamformer = make_beamformer_3d(voxels, homogeneous, freqs, sequence, cfg.beamforming)

    floor = subject.noise_floor(SERIES)
    images = noisy_images(subject, args.run, SERIES)
    prior_np = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    speed = true.sound_speed.astype(np.float64)
    rays, bank = freeze_rays(true, transducer, roi, cfg.bent_ray)
    straight = rays.path_length / C_REF
    model = delay_model_3d(bank, homogeneous, freqs, voxels, sequence, cfg.beamforming,
                           beamformer=beamformer).to(device)
    residual = torch.from_numpy(travel_times(rays, 1.0 / speed) - straight).to(device, torch.float32)
    with torch.no_grad():
        operator = pd_operator_3d(model, residual).cpu().numpy().astype(np.float64)
    evidence_prior = prior_tensors(prior_np, device)
    if args.noise == "signal":
        images_t = torch.from_numpy(images).to(device)
        noise_fit = fit_signal_noise(torch.from_numpy(operator / floor[:, None]).to(device), images_t,
                                     evidence_prior, subject.cell_volume)
        noise = {"signal_noise": {"log_evidence": noise_fit.log_evidence,
                                  "electronic": noise_fit.electronic, "speckle": noise_fit.speckle}}
        variance = signal_noise_variance(images_t.mean(dim=1).cpu(),
                                         torch.tensor(noise_fit.electronic),
                                         torch.tensor(noise_fit.speckle)).numpy()
    else:
        fit = operator_evidence(operator / floor[:, None], images, prior_np, subject.cell_volume,
                                GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
        noise = {"sigma": fit.sigma, "evidence_at_grid_edge": fit.at_grid_edge}
        variance = fit.sigma**2
    fisher = HiddenSpeedFisher(rays, model, prior_hidden, speed, straight,
                               torch.from_numpy(1.0 / floor), evidence_prior,
                               subject.cell_volume, float(images.mean()), variance,
                               images.shape[1])
    setup_seconds = time.time() - start
    print(json.dumps({"setup_seconds": setup_seconds, **noise}), flush=True)

    result = {
        **noise, "prior_std": prior_hidden.std,
        "n_parameters": int(speed.size), "n_images": int(images.shape[1]), "args": vars(args),
        "setup_seconds": setup_seconds,
        **{k: run_provenance[k] for k in ("config_hash", "root_seed", "git_commit")},
    }

    def summary(values: np.ndarray, bounds: np.ndarray) -> dict:
        converged = bounds < 0.01 * np.maximum(values, 1.0)
        return {
            "ritz_values": values.tolist(), "residual_bounds": bounds.tolist(),
            **{f"above_{level:g}": int(np.sum(values > level)) for level in COUNT_LEVELS},
            **{f"above_{level:g}_converged": int(np.sum((values > level) & converged))
               for level in COUNT_LEVELS},
            "signal_dof_of_ritz_values": float(np.sum(np.maximum(values, 0.0) / (1.0 + np.maximum(values, 0.0)))),
        }

    def progress(step: int, values: np.ndarray, bounds: np.ndarray) -> None:
        result.update(steps_done=step, seconds=time.time() - start, **summary(values, bounds))
        (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps({"step": step, "seconds": round(time.time() - start),
                          "top": [round(v, 3) for v in values[:5]],
                          **{k: result[k] for k in result if k.startswith("above_")}}), flush=True)

    first = SeedTree(args.seed).rng("fisher_lanczos").standard_normal(speed.size)
    values, vectors, bounds = lanczos(fisher, first, args.steps, progress)
    modes = np.stack([prior_hidden.field(torch.from_numpy(v.reshape(speed.shape))).numpy()
                      for v in vectors[:args.modes]])
    np.save(out / "modes.npy", modes.astype(np.float32))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
