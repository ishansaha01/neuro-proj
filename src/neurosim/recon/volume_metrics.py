"""Task-decoding baseline of a 3D run: how well each beamformer's images carry the task.

For every series of a 3D run (`data.volume`: the four beamformer keys of
`data.types.BEAMFORMERS`, and the true CBV as the ceiling). The two headline scores
(ROADMAP D-030) are scored against the ground truth itself, not against task labels:

- `response_r2`: the continuous decoding score. A linear decoder predicts the brain's true
  response strength (the fractional CBV change a(t) of the activated patch) from single
  images; cross-validated R^2 (`recon.metrics.response_r2`). The BCI score.
- `reconstruction_r2`: the image score. How much of the true change-from-rest pattern each
  image explains, with a gain and offset fitted on training images
  (`recon.metrics.reconstruction_r2`).

Diagnostics, the metrics of the 2D experiment (`recon.experiment.scene_metrics`) applied to
volumes:

- `decoding_accuracy`: cross-validated PCA + LDA decoding of the task state from single
  images (Norman et al. 2021; `recon.metrics.decoding_accuracy`).
- `matched_filter_accuracy`: the same with the matched filter of the task-minus-rest
  template, which needs no dimensionality reduction (`recon.decoding`).
- `activation_dice`: overlap of the voxels whose task t statistic exceeds the threshold
  with the true activated voxels (`recon.metrics.activation_dice`).
- `activation_cnr`: single-trial d-prime of the activated region relative to the rest of
  the brain (`recon.metrics.activation_cnr`).
- `cbv_correlation`: correlation of each image with the true CBV inside the brain.

The power Doppler images are taken in units of their own noise floor
(`data.volume.blood_to_noise`), which removes each beamformer's normalisation gain. Folds
are dealt from the seed stream ``("decoding_folds", 0)`` of the run's root seed
(`run_folds`), so every series of a run is scored on the same folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neurosim.common.seeding import SeedTree
from neurosim.data.noise_lab import LabParams, lab_draw
from neurosim.data.types import BEAMFORMERS, TRUTH
from neurosim.data.volume import blood_to_noise
from neurosim.recon.config import MetricsConfig
from neurosim.recon.decoding import matched_filter_accuracy
from neurosim.recon.metrics import (
    activation_cnr,
    activation_dice,
    cbv_correlation,
    decoding_accuracy,
    reconstruction_r2,
    response_r2,
    stratified_folds,
)

SERIES: tuple[str, ...] = (TRUTH, *BEAMFORMERS)


def series_of_run(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The image series of a saved 3D run (`scripts/run_sim3d.py`), each (n, nx, ny, nz):
    the true CBV and every beamformer's power Doppler in units of its noise floor
    (`data.volume.blood_to_noise`)."""
    series = {TRUTH: arrays["cbv"].astype(np.float64)}
    for key in BEAMFORMERS:
        series[key] = blood_to_noise(arrays[f"power_doppler/{key}"], arrays[f"noise_floor/{key}"])
    return series


def run_folds(labels: np.ndarray, root_seed: int, n_folds: int) -> np.ndarray:
    """The cross-validation folds of a run: dealt from the stream ``("decoding_folds", 0)``."""
    order = SeedTree(root_seed).rng("decoding_folds", 0).permutation(len(labels))
    return stratified_folds(np.asarray(labels).astype(np.int64), n_folds, order)


def control_series(
    arrays: dict[str, np.ndarray],
    onsets: tuple[float, ...],
    peak_fractional_change: float,
    ensemble_duration: float,
    voxel_mm: float,
) -> dict[str, np.ndarray]:
    """The positive control of a saved run (`data.noise_lab`, ROADMAP D-032): every series
    without measurement noise (each image its expected value), the brain response as
    simulated. Needs the run's lab bases (runs saved since 3 Dec). Same keys and shapes as
    `series_of_run`."""
    shape = arrays["activation"].shape
    names = sorted(k.split("/")[2] for k in arrays if k.startswith("lab/truth/"))
    truth_blood = {n: arrays[f"lab/truth/{n}"].astype(np.float64) for n in names}
    bases = {key: {n: arrays[f"lab/{key}/{n}"] for n in names} for key in BEAMFORMERS}
    run = lab_draw(
        truth_blood, bases,
        {key: arrays[f"noise_floor/{key}"] for key in BEAMFORMERS},
        {key: arrays[f"effective_frames/{key}"] for key in BEAMFORMERS},
        float(arrays["lab/noise_frames"]), arrays["time"],
        arrays["amplitude"] / peak_fractional_change, onsets, ensemble_duration, shape,
        voxel_mm, LabParams(measurement_noise=False), np.random.default_rng(0),
    )
    series = {TRUTH: run.truth.reshape(-1, *shape)}
    series.update({key: images.reshape(-1, *shape) for key, images in run.series.items()})
    return series


def volume_run_metrics(
    arrays: dict[str, np.ndarray],
    root_seed: int,
    cfg: MetricsConfig,
    series: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Every metric (module docstring) of every series of one saved 3D run.

    arrays: the run bundle's arrays (`label`, `cbv`, `activation`, `brain_mask`,
        `power_doppler/<key>`, `noise_floor/<key>`).
    root_seed: the run's root seed (folds).
    cfg: metric settings, as in the 2D experiment.
    series: the image series to score; None = the run's own (`series_of_run`), or pass
        `control_series` for the positive control.
    """
    labels = np.asarray(arrays["label"]).astype(np.int64)
    folds = run_folds(labels, root_seed, cfg.n_folds)
    activation = arrays["activation"]
    mask = np.asarray(arrays["brain_mask"], dtype=bool)
    results: dict[str, dict[str, float]] = {}
    for name, images in (series if series is not None else series_of_run(arrays)).items():
        results[name] = {
            "response_r2": response_r2(images, arrays["amplitude"], folds, cfg.n_components),
            "reconstruction_r2": reconstruction_r2(images, arrays["cbv"], labels, mask, folds),
            "decoding_accuracy": decoding_accuracy(images, labels, folds, cfg.n_components),
            "matched_filter_accuracy": matched_filter_accuracy(images, labels, folds),
            "activation_dice": activation_dice(
                images, labels, activation, mask, cfg.t_threshold, cfg.activation_threshold
            ),
            "activation_cnr": activation_cnr(
                images, labels, activation, mask, cfg.activation_threshold,
                cfg.reference_threshold,
            ),
            "cbv_correlation": cbv_correlation(images, arrays["cbv"], mask),
        }
    return results


def summarise(per_run: list[dict[str, dict[str, float]]]) -> dict[str, Any]:
    """Mean, standard deviation and count of every metric of every series over runs."""
    summary: dict[str, Any] = {}
    for name in SERIES:
        summary[name] = {}
        for metric in per_run[0][name]:
            values = np.array([run[name][metric] for run in per_run], dtype=np.float64)
            summary[name][metric] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "n": int(values.size),
            }
    return summary


__all__ = [
    "SERIES",
    "TRUTH",
    "control_series",
    "run_folds",
    "series_of_run",
    "summarise",
    "volume_run_metrics",
]
