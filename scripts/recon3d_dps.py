"""Diffusion-prior reconstruction on one subject, in the noise-free control (ROADMAP D-033, D-034).

Usage: ``python scripts/recon3d_dps.py --dir outputs/recon3d/seed0 --prior
outputs/prior3d/prior3d.pt --prior-data outputs/prior3d/dataset.npz --device mps``, on the files
of `scripts/export_operators3d.py`, the prior of `scripts/train_prior3d.py` and its training
volumes. Every estimate gets the panel of `recon.metrics.reconstruction_panel`. Images and
operators are in units of each voxel's noise floor (`recon.control3d.Subject.problem`).

Rows, for each through-the-skull series a scanner forms (`recon.volume_dps`, "projection"
guidance; the gradient guidance of DPS did not fit the data even with the true operator):

- prior only: no data update, the floor a prior alone gives;
- oracle: the true operator, the Tikhonov pseudo-inverse (GCV strength) as the update, a bound;
- CT-guided: the CT-predicted operator times one gain from the data
  (`recon.volume_inverse.operator_gain`), the linear-Gaussian update of the Gaussian prior of the
  training volumes (`gaussian_gain`) with the noise level of ``--noise-level``: ``mismatch``,
  the D-033 rule (the misfit of the Tikhonov solution with that operator); ``evidence``, the
  level and gain of maximum evidence (`recon.volume_inverse.operator_evidence`, as
  `scripts/score_operators3d.py` scores the MAP; docs/PLAN-skull-speed.md experiment 12). With
  ``evidence`` each such row also gets the Gaussian-prior MAP at that level.
  ``--update isotropic`` builds the update from the Gaussian prior's isotropic version
  (`recon.volume_inverse.isotropic_prior`: a Wiener filter that takes from the data only the
  directions the images determine and leaves the rest to the diffusion prior;
  docs/PLAN-skull-speed.md experiment 13); ``gaussian``, the default, from the prior itself.

- with ``--operators name=path ...`` (``skull_das`` only): each given operator (raw units, as
  `scripts/export_operators3d.py` saves them; for example a skull-speed estimate of D-035)
  in place of the CT-predicted one, with the CT-guided row's recipe.
All with shared noise across the images of a sample (common random numbers). Results go to
``--out`` (default ``dps_methods.json`` next to the operators) and the volumes to
``dps_<series>_<row>.npy`` next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.seeding import SeedTree
from neurosim.recon.checkpoint import load_prior
from neurosim.recon.config import DpsConfig
from neurosim.recon.control3d import load_subject
from neurosim.recon.seeding import SAMPLING_STREAM, torch_generator
from neurosim.recon.volume_dps import posterior_reconstruct
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_gain,
    gaussian_prior,
    gcv_alpha,
    isotropic_prior,
    mismatch_sigma,
    operator_evidence,
    operator_gain,
    svd,
    tikhonov,
    tikhonov_gain,
)

PADDED = 20  # the prior's side, scripts/train_prior3d.py


def main(argv: list[str]) -> int:
    """Run every row and print the panels; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", required=True, help="output of export_operators3d.py")
    parser.add_argument("--prior", required=True, help="output of train_prior3d.py")
    parser.add_argument("--prior-data", required=True, help="output of make_prior3d_dataset.py")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--series", nargs="+", default=["skull_das", "skull_ct"])
    parser.add_argument("--operators", nargs="*", default=[], metavar="NAME=PATH",
                        help="extra skull_das operators, scored like the CT-predicted one")
    parser.add_argument("--out", help="results file (default dps_methods.json in --dir)")
    parser.add_argument("--noise-level", choices=("mismatch", "evidence"), default="mismatch",
                        help="noise level of the calibrated rows' update")
    parser.add_argument("--update", choices=("gaussian", "isotropic"), default="gaussian",
                        help="prior of the calibrated rows' update")
    args = parser.parse_args(argv)
    subject = load_subject(args.dir)
    prior = load_prior(args.prior)
    gaussian = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    update_prior = isotropic_prior(gaussian) if args.update == "isotropic" else gaussian
    cfg = DpsConfig(n_steps=args.steps, n_samples=args.samples)
    cell = subject.cell_volume
    out = Path(args.out) if args.out else subject.directory / "dps_methods.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, dict[str, float]]] = {}

    def run(series: str, row: str, operator: np.ndarray, y: np.ndarray, gain: np.ndarray):
        start = time.time()
        volumes = posterior_reconstruct(
            prior, operator, y, cell, subject.shape, PADDED, cfg,
            torch_generator(SeedTree(0), SAMPLING_STREAM), guidance="projection", gain=gain,
            shared_noise=True, device=args.device,
        )
        np.save(out.parent / f"dps_{series}_{row}.npy", volumes)
        panel = subject.panel(volumes)
        print(f"  {panel['r2']:+.3f} R2  {panel['map_correlation']:+.3f} map r  "
              f"{panel['rank_correlation']:+.3f} rank r  {panel['half_max_dice']:.2f} Dice  "
              f"{panel['peak_error_mm']:.1f} peak mm  {panel['centroid_error_mm']:.1f} centr mm"
              f"  {panel['roughness']:.2f} rough  {panel['image_spread']:.2f} spread"
              f"  {row}  ({time.time() - start:.0f} s)", flush=True)
        return panel

    for series in args.series:
        print(f"\n{series}", flush=True)
        truth_op, y = subject.problem(series, f"op_{series}")
        rows = {"truth (reference for roughness and spread)": subject.panel(subject.truth),
                "prior only": run(series, "prior", truth_op, y, np.zeros(truth_op.shape[::-1]))}
        decomposition = svd(truth_op)
        alpha = gcv_alpha(decomposition, y, GCV_ALPHAS)
        rows["oracle: true operator, Tikhonov update"] = run(
            series, "oracle", truth_op, y, tikhonov_gain(decomposition, alpha)
        )

        def calibrated(label: str, row: str, b: np.ndarray) -> None:
            """The CT-guided recipe with model operator `b` (noise-floor units)."""
            if args.noise_level == "evidence":
                fit = operator_evidence(b, y, gaussian, cell, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
                b, sigma = b * fit.gain, fit.sigma
                rows[f"{row}: Gaussian-prior MAP at the evidence's noise level"] = subject.panel(
                    fit.estimate)
            else:
                b = b * operator_gain(b * cell, y, gaussian.mean)
                b_svd = svd(b)
                sigma = mismatch_sigma(b, y, tikhonov(b_svd, y, gcv_alpha(b_svd, y, GCV_ALPHAS)))
            rows[label] = run(series, row, b, y,
                              gaussian_gain(b * cell, update_prior, sigma**2) * cell)

        calibrated(f"CT-guided: calibrated CT operator, {args.update} update", "ct",
                   subject.problem(series, f"pred_{series}")[0])
        if series == "skull_das":
            floor = subject.noise_floor(series)[:, None]
            for name, path in (item.split("=", 1) for item in args.operators):
                calibrated(f"{name}: calibrated operator, {args.update} update", name,
                           np.load(path).astype(np.float64) / floor)
        results[series] = rows
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
