"""Task-decoding baseline of a 3D run: how well each beamformer's images carry the task.

For every series of a 3D run (`data.volume`: the four beamformer keys of
`data.types.BEAMFORMERS`, and the true CBV as the ceiling). The two headline scores
(ROADMAP D-030) are scored against the ground truth itself, not against task labels:

- `response_r2`: the continuous decoding score. A linear decoder predicts the brain's true
  response strength (the fractional CBV change a(t) of the activated patch) from single
  images; cross-validated R^2 (`recon.metrics.response_r2`). The BCI score.
- `response_r2_filtered`: the same from the last few images kept apart, a spatial readout
  followed by a short filter in time (`recon.metrics.filtered_response_r2`, ROADMAP D-038):
  the temporal averaging a causal decoder may do, without the lag of averaging the images.
- `reconstruction_r2`: the image score. How much of the true change-from-rest pattern each
  image explains, with a gain and offset fitted on training images
  (`recon.metrics.reconstruction_r2`).

With them, the rest of the reconstruction panel (`recon.metrics.reconstruction_panel`,
ROADMAP D-034), which compares the mean task image minus the mean rest image with the
truth's: `map_correlation`, `rank_correlation`, `half_max_dice`, `peak_error_mm`,
`centroid_error_mm`. These are scores of condition averages: one image is close to a single
speckle look (ROADMAP D-022), so the pattern shows in the average of tens of images long
before it shows in any one of them (ROADMAP D-036).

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

A saved run can also be scored under other measurement settings without simulating the sound
again (`lab_series`, the noise lab of ROADMAP D-031): a longer acquisition per image, a
higher frame rate, a trailing average over images, or no measurement noise at all (the
positive control, D-032).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neurosim.common.seeding import SeedTree
from neurosim.data.noise_lab import LabParams, lab_draw
from neurosim.data.types import BEAMFORMERS, TRUTH
from neurosim.data.volume import VolumeRunConfig, blood_to_noise
from neurosim.recon.config import MetricsConfig
from neurosim.recon.decoding import matched_filter_accuracy
from neurosim.recon.metrics import (
    activation_cnr,
    activation_dice,
    cbv_correlation,
    contiguous_folds,
    decoding_accuracy,
    filtered_response_r2,
    reconstruction_panel,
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


FOLD_SCHEMES = ("random", "blocks")


def run_folds(
    labels: np.ndarray, root_seed: int, n_folds: int, scheme: str = "random"
) -> np.ndarray:
    """The cross-validation folds of a run.

    scheme ``"random"``: images dealt to the folds at random, class by class, from the
    stream ``("decoding_folds", 0)``. ``"blocks"``: the images, in time order, cut into
    `n_folds` runs (`recon.metrics.contiguous_folds`), so that a held-out image's neighbours
    in time are held out with it (ROADMAP D-039); every run must hold both rest and task.
    """
    labels = np.asarray(labels).astype(np.int64)
    if scheme == "random":
        order = SeedTree(root_seed).rng("decoding_folds", 0).permutation(len(labels))
        return stratified_folds(labels, n_folds, order)
    if scheme != "blocks":
        raise ValueError(f"fold scheme {scheme!r}; known: {FOLD_SCHEMES}")
    folds = contiguous_folds(len(labels), n_folds)
    for fold in range(n_folds):
        if np.unique(labels[folds == fold]).size < 2:
            raise ValueError(f"fold {fold} of {n_folds} holds only one of rest and task")
    return folds


def lab_series(
    arrays: dict[str, np.ndarray],
    run_cfg: VolumeRunConfig,
    params: LabParams,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Every series of a saved run drawn again under the lab settings `params`
    (`data.noise_lab.lab_draw`, ROADMAP D-031), from the run's basis images: no new
    simulation of the sound.

    arrays: the run bundle's arrays, with the lab bases (runs saved since 3 Dec);
    run_cfg: the run's config (task onsets, peak response, acquisition, voxel size);
    params: the settings; `LabParams(measurement_noise=False)` is the positive control of
        ROADMAP D-032;
    rng: the generator of the draw, e.g. the run's stream ``("noise_lab", 0)``.

    Returns (series, response). series: as `series_of_run`, each (n, nx, ny, nz), the
    sensor series in units of their noise floor and, under `TRUTH`, the ground truth of
    this draw (it differs from the run's when `params` changes the brain's response or its
    physiology). response: the true task response a(t) of this draw, (n,).
    """
    shape = arrays["activation"].shape
    names = sorted(k.split("/")[2] for k in arrays if k.startswith("lab/truth/"))
    truth_blood = {n: arrays[f"lab/truth/{n}"].astype(np.float64) for n in names}
    bases = {key: {n: arrays[f"lab/{key}/{n}"] for n in names} for key in BEAMFORMERS}
    task = run_cfg.head.task
    run = lab_draw(
        truth_blood, bases,
        {key: arrays[f"noise_floor/{key}"] for key in BEAMFORMERS},
        {key: arrays[f"effective_frames/{key}"] for key in BEAMFORMERS},
        float(arrays["lab/noise_frames"]), arrays["time"],
        arrays["amplitude"] / task.peak_fractional_change, task.onsets,
        run_cfg.n_frames / run_cfg.frame_rate, shape, run_cfg.voxels.spacing * 1e3, params,
        rng,
    )
    series = {TRUTH: run.truth.reshape(-1, *shape)}
    series.update({key: images.reshape(-1, *shape) for key, images in run.series.items()})
    return series, run.response


def volume_run_metrics(
    arrays: dict[str, np.ndarray],
    root_seed: int,
    cfg: MetricsConfig,
    spacing: float,
    series: dict[str, np.ndarray] | None = None,
    response: np.ndarray | None = None,
    fold_scheme: str = "random",
) -> dict[str, dict[str, float]]:
    """Every metric (module docstring) of every series of one saved 3D run.

    arrays: the run bundle's arrays (`label`, `amplitude`, `cbv`, `activation`,
        `brain_mask`, `power_doppler/<key>`, `noise_floor/<key>`).
    root_seed: the run's root seed (folds).
    cfg: metric settings, as in the 2D experiment.
    spacing: voxel side [m] (the localisation errors of the panel).
    series, response: the image series to score, with their ground truth under `TRUTH`,
        and the true response a(t) they carry; None = the run's own (`series_of_run`, the
        bundle's `amplitude`), or pass both from `lab_series`.
    fold_scheme: `run_folds`. With ``"blocks"`` the two response decoders also leave out of
        training the `cfg.n_taps - 1` images next to the held-out run, so no image is an
        input of both a training and a held-out trial.
    """
    labels = np.asarray(arrays["label"]).astype(np.int64)
    folds = run_folds(labels, root_seed, cfg.n_folds, fold_scheme)
    purge = cfg.n_taps - 1 if fold_scheme == "blocks" else 0
    activation = arrays["activation"]
    mask = np.asarray(arrays["brain_mask"], dtype=bool)
    series = series if series is not None else series_of_run(arrays)
    response = response if response is not None else arrays["amplitude"]
    truth = series[TRUTH]
    results: dict[str, dict[str, float]] = {}
    for name, images in series.items():
        panel = reconstruction_panel(images, truth, labels, mask, folds, spacing)
        results[name] = {
            "response_r2": response_r2(images, response, folds, cfg.n_components, purge),
            "response_r2_filtered": filtered_response_r2(
                images, response, folds, cfg.n_components, cfg.n_taps, purge
            ),
            "reconstruction_r2": panel.pop("r2"),
            **panel,
            "decoding_accuracy": decoding_accuracy(images, labels, folds, cfg.n_components),
            "matched_filter_accuracy": matched_filter_accuracy(images, labels, folds),
            "activation_dice": activation_dice(
                images, labels, activation, mask, cfg.t_threshold, cfg.activation_threshold
            ),
            "activation_cnr": activation_cnr(
                images, labels, activation, mask, cfg.activation_threshold,
                cfg.reference_threshold,
            ),
            "cbv_correlation": cbv_correlation(images, truth, mask),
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
    "FOLD_SCHEMES",
    "SERIES",
    "TRUTH",
    "lab_series",
    "run_folds",
    "series_of_run",
    "summarise",
    "volume_run_metrics",
]
