"""Regional time courses of an image series, and the task blocks of a trial set.

Shared by `scripts/plot_run.py` and the interactive viewer, so both report the same numbers.
"""

from __future__ import annotations

import numpy as np

# Images whose true response is below this fraction of the largest count as rest.
REST_FRACTION = 0.05


def rest_images(amplitude: np.ndarray) -> np.ndarray:
    """True for the images whose true response is below `REST_FRACTION` of the largest.

    amplitude: true task response per image (fractional CBV change), shape (n,).
    """
    magnitude = np.abs(amplitude)
    return magnitude < REST_FRACTION * magnitude.max()


def regional_change(series: np.ndarray, weights: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """Fractional change of the weighted regional sum of an image series.

    series: images, shape (n, *weights.shape) (a plane or a volume).
    weights: regional weights, shape (nz, nx) or (nx, ny, nz).
    rest: True for the images that define the baseline, shape (n,).

    Returns the weighted sum per image divided by its mean over the rest images, minus 1.
    """
    regional = np.tensordot(
        series.astype(np.float64), weights.astype(np.float64), axes=weights.ndim
    )
    return regional / regional[rest].mean() - 1.0


def task_blocks(time: np.ndarray, label: np.ndarray) -> list[tuple[float, float]]:
    """Time spans [s] of the runs of task-labelled images, as (first, last) image times."""
    steps = np.diff(np.concatenate(([0], label, [0])))
    first, last = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1) - 1
    return [(float(time[a]), float(time[b])) for a, b in zip(first, last)]
