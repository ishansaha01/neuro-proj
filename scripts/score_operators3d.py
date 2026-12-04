"""Score saved skull_das operators of one subject against the truth and against the data.

Usage: ``python scripts/score_operators3d.py --subject outputs/recon3d/seed0
--run outputs/sim3d/run3d.h5 --prior-data outputs/prior3d/dataset.npz
--operators outputs/hidden_path/seed0/op_*.npy --out outputs/hidden_path/seed0/scores.json``.

For every operator file (raw units, as `scripts/export_operators3d.py` saves them), and for
the subject's own true (``op_skull_das``) and CT-predicted (``pred_skull_das``) operators:
- against the truth: `recon.metrics.operator_agreement` with ``op_skull_das``;
- against the data, twice: the noise-free images ``A X`` (`Subject.problem`) and the run's
  simulated noisy images (`recon.control3d.noisy_images`): the log marginal likelihood per
  image under the operator (`recon.volume_inverse.operator_evidence`, one gain from the data,
  noise level by maximum evidence on `EVIDENCE_COMPARISON_GRID`) and the Gaussian-prior
  MAP's reconstruction panel.
Evidences are comparable only between operators scored in one run of this script (one
machine: BLAS rounding moves them by about 1e-3 relative between machines).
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
    """Score every operator and write one JSON table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--operators", nargs="*", default=[], help="op_*.npy files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    start = time.time()
    subject = load_subject(args.subject)
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    floor = subject.noise_floor(SERIES)[:, None]
    truth = subject.operator(f"op_{SERIES}")
    images = {"noise_free": subject.problem(SERIES, f"op_{SERIES}")[1],
              "noisy": noisy_images(subject, args.run, SERIES)}
    operators = {"true": truth, "exported_ct": subject.operator(f"pred_{SERIES}")}
    for path in map(Path, args.operators):
        operators[path.stem.removeprefix("op_")] = np.load(path).astype(np.float64)
    rows = {}
    for name, operator in operators.items():
        row: dict = {"operator": operator_agreement(truth, operator)}
        for kind, y in images.items():
            fit = operator_evidence(operator / floor, y, prior, subject.cell_volume,
                                    GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
            row[kind] = {"log_evidence_per_image": fit.log_evidence, "sigma": fit.sigma,
                         "at_grid_edge": fit.at_grid_edge, "gain": fit.gain,
                         "map_panel": subject.panel(fit.estimate)}
        rows[name] = row
        print(f"{name:24s} psf {row['operator']['psf_correlation']:.3f} | "
              + " | ".join(f"{k} logev {row[k]['log_evidence_per_image']:10.2f} "
                           f"R2 {row[k]['map_panel']['r2']:.3f}" for k in images), flush=True)
    result = {"subject": str(args.subject), "run": str(args.run), "rows": rows,
              "n_images": int(subject.x_true.shape[1]), "git_commit": git_commit(),
              "seconds": time.time() - start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
