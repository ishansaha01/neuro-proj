"""Rank skull_das operators of one subject by the evidence of its noisy images under two noise
models (D-035, docs/PLAN-skull-speed.md experiment 7).

Usage: ``python scripts/rank_noise_models3d.py --subject outputs/recon3d/seed0
--run outputs/sim3d/run3d.h5 --prior-data outputs/prior3d/dataset.npz
--operators outputs/hidden_path/seed0/op_*.npy --out outputs/noise_models/seed0.json
--device cuda``.

For the subject's true operator (``op_skull_das``) and every operator file (raw units), the
log evidence per image of the run's 120 noisy images (`recon.control3d.noisy_images`):
- one noise variance for every voxel (`recon.volume_inverse.operator_evidence`, fine grid:
  the scoring of experiments 2 to 5);
- a per-voxel variance `a + b ybar^2` that grows with the voxel's mean image
  (`recon.evidence_torch.fit_signal_noise`).
Both on the same images, in one run, so the evidences of one model compare between
operators. Prints and writes both, with each operator's PSF correlation with the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from neurosim.common.io import git_commit
from neurosim.recon.control3d import load_subject, noisy_images
from neurosim.recon.evidence_torch import fit_signal_noise, prior_tensors
from neurosim.recon.metrics import operator_agreement
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_prior,
    operator_evidence,
)

SERIES = "skull_das"


def main(argv: list[str]) -> int:
    """Score every operator under both noise models and write one JSON table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--operators", nargs="*", default=[], help="op_*.npy files")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    start = time.time()
    device = torch.device(args.device)
    subject = load_subject(args.subject)
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    prior_t = prior_tensors(prior, device)
    floor = subject.noise_floor(SERIES)[:, None]
    images = noisy_images(subject, args.run, SERIES)
    images_t = torch.from_numpy(images).to(device)
    truth = subject.operator(f"op_{SERIES}")
    operators = {"true": truth}
    for path in map(Path, args.operators):
        operators[path.stem.removeprefix("op_")] = np.load(path).astype(np.float64)
    rows = {}
    for name, operator in operators.items():
        constant = operator_evidence(operator / floor, images, prior, subject.cell_volume,
                                     GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
        signal = fit_signal_noise(torch.from_numpy(operator / floor).to(device), images_t,
                                  prior_t, subject.cell_volume)
        rows[name] = {
            "psf_correlation": operator_agreement(truth, operator)["psf_correlation"],
            "constant_noise": {"log_evidence_per_image": constant.log_evidence,
                               "sigma": constant.sigma, "at_grid_edge": constant.at_grid_edge},
            "signal_noise": {"log_evidence_per_image": signal.log_evidence,
                             "electronic": signal.electronic, "speckle": signal.speckle},
        }
        print(f"{name:20s} psf {rows[name]['psf_correlation']:.3f}  constant {constant.log_evidence:9.1f}"
              f"  signal {signal.log_evidence:9.1f}  (a {signal.electronic:.4f}, b {signal.speckle:.3f})",
              flush=True)
    result = {"subject": str(args.subject), "run": str(args.run), "rows": rows,
              "n_images": int(images.shape[1]), "git_commit": git_commit(),
              "seconds": time.time() - start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
