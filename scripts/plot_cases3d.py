"""One figure per simulated subject: ground truth, sensor input, reconstruction output and
decoded response, side by side for every sensor series.

Usage: ``python scripts/plot_cases3d.py --runs outputs/sim3d_seeds/seed*/run3d.h5
--out outputs/sim3d_seeds/cases``. Each figure has a row per sensor series and five columns,
all on the slice (x by depth) through the centre of the activated patch, at the image where
the true response peaks:

1. the true change of blood volume from rest (the target);
2. the sensor's change from rest, in units of its noise floor (the input);
3. the reconstruction output of the image score (`recon.metrics.reconstruction_outputs`):
   column 2 mapped onto the truth's units by the gain and offset fitted on training images,
   on the truth's colour scale; no reconstruction method yet, only this linear map;
4. the sensor averaged over every task image minus every rest image;
5. the decoder's held-out prediction of the response over time against the true response
   (`recon.metrics.response_predictions`).
Folds are the run's own (`recon.volume_metrics.run_folds`), so the panels are what was scored.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from neurosim.common.config import from_dict, parse_yaml  # noqa: E402
from neurosim.common.io import load_bundle  # noqa: E402
from neurosim.data.types import BEAMFORMER_TITLES, TRUTH_TITLE  # noqa: E402
from neurosim.data.volume import VolumeRunConfig  # noqa: E402
from neurosim.recon.config import MetricsConfig  # noqa: E402
from neurosim.recon.metrics import (  # noqa: E402
    reconstruction_outputs,
    response_predictions,
)
from neurosim.recon.volume_metrics import (  # noqa: E402
    TRUTH,
    run_folds,
    series_of_run,
    volume_run_metrics,
)
from neurosim.viewer.export import SERIES_COLORS  # noqa: E402

ROWS = ("skull_das", "skull_ct", "skull_true", "clean_das")


def _slice(volume: np.ndarray, j: int) -> np.ndarray:
    """The x-by-depth slice at elevation index j, depth down the rows: (nz, nx)."""
    return volume[:, j, :].T


def plot_case(path: str, out: Path, cfg: MetricsConfig) -> Path:
    """Draw one subject's figure (module docstring) and return its path."""
    arrays, attrs = load_bundle(path)
    seed = int(attrs["root_seed"])
    labels = arrays["label"].astype(np.int64)
    folds = run_folds(labels, seed, cfg.n_folds)
    mask = np.asarray(arrays["brain_mask"], dtype=bool)
    activation = arrays["activation"]
    series = series_of_run(arrays)
    run_cfg = from_dict(VolumeRunConfig, parse_yaml(attrs["config_yaml"], path))
    scores = volume_run_metrics(arrays, seed, cfg, run_cfg.voxels.spacing)
    peak = int(np.argmax(np.where(labels == 1, arrays["amplitude"], -np.inf)))
    j = int(np.unravel_index(np.argmax(activation), activation.shape)[1])
    times = arrays["time"]

    def in_volume(values_on_mask: np.ndarray) -> np.ndarray:
        volume = np.full(mask.shape, np.nan)
        volume[mask] = values_on_mask
        return volume

    figure, axes = plt.subplots(
        len(ROWS), 5, figsize=(17, 3.1 * len(ROWS)), constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.9]},
    )
    outline = _slice(activation, j) > 0.5
    for row, key in enumerate(ROWS):
        images = series[key]
        observed, expected = reconstruction_outputs(images, series[TRUTH], labels, mask, folds)
        true_change = in_volume(observed[peak])
        recon = in_volume(expected[peak])
        rest = images[labels == 0].mean(axis=0)
        sensor_change = images[peak] - rest
        task_average = images[labels == 1].mean(axis=0) - rest
        truth_scale = np.nanmax(np.abs(true_change)) or 1.0
        panels = (
            (_slice(true_change, j), truth_scale, "true change (blood fraction)"),
            (_slice(sensor_change, j), np.percentile(np.abs(sensor_change), 99) or 1.0,
             "sensor input (× noise floor)"),
            (_slice(recon, j), truth_scale, "reconstruction output (truth's scale)"),
            (_slice(task_average, j), np.percentile(np.abs(task_average), 99) or 1.0,
             "sensor, task minus rest average"),
        )
        for column, (image, scale, title) in enumerate(panels):
            ax = axes[row, column]
            shown = ax.imshow(image, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="equal")
            ax.contour(outline, levels=[0.5], colors="k", linewidths=0.8, linestyles="--")
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=10)
            figure.colorbar(shown, ax=ax, shrink=0.7)
        axes[row, 0].set_ylabel(
            f"{BEAMFORMER_TITLES[key]}\nreconstruction R² {scores[key]['reconstruction_r2']:.3f}",
            fontsize=9, color=SERIES_COLORS[key],
        )
        ax = axes[row, 4]
        predicted = response_predictions(images, arrays["amplitude"], folds, cfg.n_components)
        for start in np.flatnonzero(np.diff(np.concatenate(([0], labels))) == 1):
            after = labels[start:] == 0
            stop = start + int(np.argmax(after)) if after.any() else len(labels)
            ax.axvspan(times[start], times[stop - 1], color="0.92")
        ax.plot(times, arrays["amplitude"], color="k", linewidth=2, label="true response")
        ax.plot(times, predicted, color=SERIES_COLORS[key], linewidth=1.2, label="decoded")
        ax.axvline(times[peak], color="0.5", linewidth=0.8, linestyle=":")
        ax.set_title(f"decoding R² {scores[key]['response_r2']:.3f}", fontsize=10)
        ax.set_xlabel("time [s]" if row == len(ROWS) - 1 else "")
        ax.legend(fontsize=8, loc="upper right")
    figure.suptitle(
        f"Subject {seed}: {TRUTH_TITLE} against each sensor series, at t = {times[peak]:.0f} s "
        f"(peak response); slice x by depth through the activated patch (dashed outline)",
        fontsize=11,
    )
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"subject{seed}.png"
    figure.savefig(target, dpi=90)
    plt.close(figure)
    return target


def main(argv: list[str]) -> int:
    """Draw every subject's figure; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="run3d.h5 bundles")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    for path in args.runs:
        print(f"saved {plot_case(path, Path(args.out), MetricsConfig())}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
