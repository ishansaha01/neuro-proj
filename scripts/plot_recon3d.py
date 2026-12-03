"""Figure of the noise-free reconstruction methods on one subject (ROADMAP D-033).

Usage: ``python scripts/plot_recon3d.py --dir outputs/recon3d/seed0 --prior-data
outputs/prior3d/dataset.npz``, after `scripts/recon3d_control.py` and `scripts/recon3d_dps.py`.
For the two through-the-skull series a scanner forms, it shows what the reconstruction score
compares (`recon.metrics.reconstruction_r2`): the change from the mean rest image, in the image
of strongest response, on the slice through the activated region, for the truth and every
method; each panel is scaled to its own largest change, since the score fits a gain. Writes
``methods.png`` next to the operators.
"""

from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from neurosim.recon.control3d import load_subject  # noqa: E402
from neurosim.recon.volume_dps import mismatch_sigma  # noqa: E402
from neurosim.recon.volume_inverse import (  # noqa: E402
    gaussian_map,
    gaussian_prior,
    gcv_alpha,
    svd,
    tikhonov,
)

ALPHAS = np.logspace(-12, 0, 49)  # as scripts/recon3d_control.py
N_COMPONENTS = 100
SERIES = {"skull_das": "uncorrected", "skull_ct": "CT-corrected"}


def main(argv: list[str]) -> int:
    """Draw the figure; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", required=True)
    parser.add_argument("--prior-data", required=True)
    args = parser.parse_args(argv)
    subject = load_subject(args.dir)
    prior = gaussian_prior(np.load(args.prior_data)["train"], N_COMPONENTS)
    n = subject.truth.shape[0]
    rest = subject.labels == 0
    peak = int(np.argmax(np.abs(subject.truth - subject.truth[rest].mean(0)).sum((1, 2, 3))))
    true_change = subject.truth[peak] - subject.truth[rest].mean(0)
    cut = int(np.unravel_index(np.argmax(np.abs(true_change)), true_change.shape)[1])

    def change(volumes: np.ndarray) -> np.ndarray:
        return volumes[peak] - volumes[rest].mean(0)

    def volumes(columns: np.ndarray) -> np.ndarray:
        return columns.T.reshape(n, *subject.shape)

    panels: dict[str, list[tuple[str, np.ndarray, float]]] = {}
    for series in SERIES:
        _, y = subject.problem(series, f"op_{series}")
        b, _ = subject.problem(series, f"pred_{series}")
        b_svd = svd(b)
        alpha = gcv_alpha(b_svd, y, ALPHAS)
        tik = tikhonov(b_svd, y, alpha)
        sigma = mismatch_sigma(b, y, tik)
        estimates = {
            "sensor image\n(as beamformed)": y,
            "Tikhonov with\nCT-predicted blur": tik,
            "Gaussian prior +\nCT-predicted blur": gaussian_map(
                b * subject.cell_volume, y, prior, sigma**2
            ),
        }
        rows = [("ground truth", true_change, 1.0)]
        rows += [(k, change(volumes(v)), subject.score(v)) for k, v in estimates.items()]
        dps = subject.directory / f"dps_{series}_ct.npy"
        if dps.exists():
            d = np.load(dps)
            rows.append(("diffusion prior +\nCT-predicted blur", change(d), subject.score(d)))
        panels[series] = rows
    n_cols = max(len(r) for r in panels.values())
    fig, axes = plt.subplots(len(SERIES), n_cols, figsize=(2.4 * n_cols, 5.4), squeeze=False)
    for i, (series, rows) in enumerate(panels.items()):
        for j in range(n_cols):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if j >= len(rows):
                ax.axis("off")
                continue
            name, vol, score = rows[j]
            image = vol[:, cut, :].T
            limit = float(np.abs(image).max()) or 1.0
            ax.imshow(image, cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_title(f"{name}\nR² = {score:.2f}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{SERIES[series]} data", fontsize=10)
    fig.suptitle(
        "Noise-free control, subject 0: change from rest at peak response "
        "(middle slice through the activation, depth down)", fontsize=11,
    )
    out = subject.directory / "methods.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
