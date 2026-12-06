"""Score a subject's blood-volume reconstructions for their 3D structure (ROADMAP D-036).

Usage: ``python scripts/score_structure3d.py --subject outputs/recon3d/seed0 --prior-data
outputs/prior3d/dataset.npz --operators fitted=outputs/refine_speed/signal/op_final.npy
--volumes diffusion_fitted=outputs/dps_evidence/seed0/dps_skull_das_fitted.npy
--out outputs/structure3d/seed0.json``.

Rows, all on the noise-free skull_das images (`Subject.problem`), the control of D-033:
- the truth itself (the panel's best values) and the sensor's own images, unreconstructed;
- the Gaussian-prior MAP (`recon.volume_inverse.operator_evidence`: one gain from the data,
  noise level of maximum evidence) with the true operator, the CT-predicted one and every
  ``--operators`` file (raw units, as `scripts/export_operators3d.py` saves them), at each
  multiple ``--noise-scales`` of the evidence's noise level (1 is the MAP of
  `scripts/score_operators3d.py`; larger is smoother);
- every ``--volumes`` file (n_images, nx, ny, nz), for example diffusion samples saved by
  `scripts/recon3d_dps.py`.
Each row gets `recon.metrics.reconstruction_panel` and the Fourier shells
(`recon.metrics.fourier_shells`) of its task-minus-rest map and of its images, on the
calibrated held-out changes that R^2 scores (`recon.metrics.reconstruction_volumes`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.io import git_commit
from neurosim.recon.control3d import load_subject
from neurosim.recon.metrics import fourier_shells, reconstruction_volumes, task_change_map
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_map,
    gaussian_prior,
    operator_evidence,
)

SERIES = "skull_das"


def main(argv: list[str]) -> int:
    """Score every row and write one JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--operators", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--volumes", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--noise-scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    start = time.time()
    subject = load_subject(args.subject)
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    floor = subject.noise_floor(SERIES)[:, None]
    _, images = subject.problem(SERIES, f"op_{SERIES}")
    estimates = {"truth": subject.truth, "sensor images": subject.volumes(images)}
    operators = {"true skull": subject.problem(SERIES, f"op_{SERIES}")[0],
                 "CT formula skull": subject.problem(SERIES, f"pred_{SERIES}")[0]}
    operators.update((name, np.load(path).astype(np.float64) / floor)
                     for name, path in (item.split("=", 1) for item in args.operators))
    for name, b in operators.items():
        fit = operator_evidence(b, images, prior, subject.cell_volume, GCV_ALPHAS,
                                EVIDENCE_COMPARISON_GRID)
        for scale in args.noise_scales:
            estimates[f"MAP, {name}, noise x{scale:g}"] = subject.volumes(gaussian_map(
                b * fit.gain * subject.cell_volume, images, prior, (scale * fit.sigma) ** 2))
    estimates.update((name, np.load(path)) for name, path in
                     (item.split("=", 1) for item in args.volumes))

    rows = {}
    for name, volumes in estimates.items():
        panel = subject.panel(volumes)
        observed, expected = reconstruction_volumes(
            subject.volumes(volumes), subject.truth, subject.labels, subject.mask, subject.folds)
        shells = {"map": fourier_shells(task_change_map(expected, subject.labels),
                                        task_change_map(observed, subject.labels), subject.spacing),
                  "frames": fourier_shells(expected, observed, subject.spacing)}
        rows[name] = {"panel": panel,
                      "shells": {k: {f: v.tolist() for f, v in s._asdict().items()}
                                 for k, s in shells.items()}}
        print(f"  {panel['r2']:+.3f} R2  {panel['map_correlation']:+.3f} map r  "
              f"{panel['fsc_map_mm']:.1f}/{panel['fsc_frames_mm']:.1f} FSC mm (map/frames)  "
              f"{panel['ssim_map']:.3f}/{panel['ssim_frames']:.3f} SSIM  "
              f"{panel['roughness']:.2f} rough  {name}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"git_commit": git_commit(), "args": vars(args),
                               "seconds": time.time() - start, "rows": rows}, indent=1),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
