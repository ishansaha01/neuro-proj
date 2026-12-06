"""Reconstruct a subject's task response from its noisy images, per image and pooled
(docs/PLAN-skull-speed.md experiment 15).

Usage: ``python scripts/score_noisy_change3d.py --subject outputs/recon3d/seed0 --run
outputs/sim3d/run3d.h5 --prior-data outputs/prior3d/dataset.npz
--operators fitted=outputs/refine_speed/signal/op_final.npy --out outputs/noisy_change/seed0.json``.

On the run's noisy skull_das images (`recon.control3d.noisy_images`), for the true operator,
the CT-predicted one and every ``--operators`` file (raw units, as
`scripts/export_operators3d.py` saves them), each scaled by one gain from the data
(`recon.volume_inverse.operator_gain`):
- per image: the Gaussian-prior MAP of every image at the evidence's noise level
  (`operator_evidence`, as `scripts/score_operators3d.py`), then its task-minus-rest map;
- pooled: the change image (mean task minus mean rest image, with its noise from the images'
  spread) reconstructed once (`recon.volume_inverse.change_estimate`).
Also the change image itself, unreconstructed. Each map is scored against the true
task-minus-rest map with `recon.metrics.map_panel` and the Fourier shell correlation
resolution of the masked maps.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.io import git_commit
from neurosim.recon.control3d import load_subject, noisy_images
from neurosim.recon.metrics import fourier_shells, fsc_resolution, map_panel, task_change_map
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    change_estimate,
    change_image,
    gaussian_prior,
    operator_evidence,
    operator_gain,
)

SERIES = "skull_das"


def main(argv: list[str]) -> int:
    """Score every row and write one JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--operators", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    start = time.time()
    subject = load_subject(args.subject)
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    floor = subject.noise_floor(SERIES)[:, None]
    images = noisy_images(subject, args.run, SERIES)
    labels, mask, cell = subject.labels, subject.mask, subject.cell_volume
    true_map = task_change_map(subject.truth, labels)
    change, noise_std = change_image(images, labels)
    operators = {"true skull": subject.problem(SERIES, f"op_{SERIES}")[0],
                 "CT formula skull": subject.problem(SERIES, f"pred_{SERIES}")[0]}
    operators.update((name, np.load(path).astype(np.float64) / floor)
                     for name, path in (item.split("=", 1) for item in args.operators))

    def score(estimate_map: np.ndarray, extra: dict) -> dict:
        shells = fourier_shells(estimate_map * mask, true_map * mask, subject.spacing)
        return {**map_panel(estimate_map, true_map, mask, subject.spacing),
                "fsc_map_mm": 1e3 * fsc_resolution(shells), **extra}

    rows = {"change image (no reconstruction)": score(change.reshape(subject.shape), {})}
    for name, b in operators.items():
        per_image = operator_evidence(b, images, prior, cell, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
        rows[f"per image MAP, {name}"] = score(
            task_change_map(subject.volumes(per_image.estimate), labels),
            {"sigma": per_image.sigma, "at_grid_edge": per_image.at_grid_edge})
        gain = operator_gain(b * cell, images, prior.mean)
        pooled = change_estimate(b * gain * cell, change, noise_std, prior)
        rows[f"pooled, {name}"] = score(pooled.estimate.reshape(subject.shape),
                                        {"scale": pooled.scale, "at_grid_edge": pooled.at_grid_edge})
    for name, row in rows.items():
        print(f"  {row['map_correlation']:+.3f} map r  {row['rank_correlation']:+.3f} rank r  "
              f"{row['half_max_dice']:.2f} Dice  {row['centroid_error_mm']:.1f} centr mm  "
              f"{row['fsc_map_mm']:.1f} FSC mm  {name}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"git_commit": git_commit(), "args": vars(args),
                               "seconds": time.time() - start, "rows": rows}, indent=1),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
