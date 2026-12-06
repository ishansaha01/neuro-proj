"""recon.volume_metrics: the 3D decoding baseline on synthetic volume series, and the same
series drawn again under other measurement settings (the noise lab)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from neurosim.common.seeding import SeedTree
from neurosim.data.noise_lab import LabParams, blood_patterns, sensor_bases, spontaneous_patterns
from neurosim.data.types import BEAMFORMERS, CLEAN_DAS
from neurosim.data.volume import VolumeRunConfig
from neurosim.head.cbv import cbv_at
from neurosim.recon.config import MetricsConfig
from neurosim.recon.volume_metrics import (
    SERIES,
    TRUTH,
    lab_series,
    summarise,
    volume_run_metrics,
)

SPACING = 1.0e-3  # voxel side [m]


def _arrays(signal: float, seed: int = 0) -> dict[str, np.ndarray]:
    """40 images of a 6^3 volume; a 2^3 activated block brightens by `signal` in task images,
    in the clean image only; the other beamformers see noise."""
    rng = np.random.default_rng(seed)
    shape = (6, 6, 6)
    activation = np.zeros(shape, dtype=np.float32)
    activation[1:3, 1:3, 1:3] = 1.0
    labels = np.tile([0, 0, 1, 1], 10).astype(np.int8)
    baseline = rng.uniform(0.02, 0.04, shape)  # spatial texture, so correlations are defined
    # The response varies from image to image, as the hemodynamic time course does.
    amplitude = 0.2 * labels * rng.uniform(0.5, 1.0, labels.size)
    cbv = (baseline * (1.0 + amplitude[:, None, None, None] * activation[None])).astype(
        np.float32
    )
    arrays = {
        "label": labels,
        "amplitude": amplitude.astype(np.float32),
        "cbv": cbv,
        "activation": activation,
        "brain_mask": np.ones(shape, dtype=bool),
    }
    for key in BEAMFORMERS:
        noise = rng.normal(1.0, 0.1, (40, *shape))
        # The clean series follows the true response (amplitude), the others are noise.
        task = (
            signal * (amplitude / 0.2)[:, None, None, None] * activation[None]
            if key == CLEAN_DAS
            else 0.0
        )
        arrays[f"power_doppler/{key}"] = (noise + task + 0.5).astype(np.float32)
        arrays[f"noise_floor/{key}"] = np.full(np.prod(shape), 0.5, dtype=np.float32)
    return arrays


def test_a_strong_task_signal_is_decoded_and_located_and_noise_is_not():
    results = volume_run_metrics(
        _arrays(signal=0.5), root_seed=0, cfg=MetricsConfig(n_components=5), spacing=SPACING
    )
    assert set(results) == set(SERIES)
    assert results[TRUTH]["decoding_accuracy"] == 1.0
    assert results[CLEAN_DAS]["matched_filter_accuracy"] > 0.95
    assert results[CLEAN_DAS]["activation_dice"] > 0.8
    for key in set(BEAMFORMERS) - {CLEAN_DAS}:
        assert results[key]["matched_filter_accuracy"] < 0.8
        assert results[key]["activation_dice"] < 0.5


def test_folds_come_from_the_seed_so_scores_are_reproducible():
    first = volume_run_metrics(
        _arrays(0.05), root_seed=3, cfg=MetricsConfig(n_components=5), spacing=SPACING
    )
    again = volume_run_metrics(
        _arrays(0.05), root_seed=3, cfg=MetricsConfig(n_components=5), spacing=SPACING
    )
    assert first == again


def test_summary_gives_mean_sd_and_count_over_runs():
    runs = [
        volume_run_metrics(_arrays(0.5, seed), seed, MetricsConfig(n_components=5), SPACING)
        for seed in (0, 1)
    ]
    summary = summarise(runs)
    accuracy = summary[CLEAN_DAS]["matched_filter_accuracy"]
    values = [run[CLEAN_DAS]["matched_filter_accuracy"] for run in runs]
    assert accuracy["n"] == 2 and np.isclose(accuracy["mean"], np.mean(values))


def test_ground_truth_scores_one_and_a_clear_signal_beats_noise_on_both_scores():
    results = volume_run_metrics(
        _arrays(signal=0.5), root_seed=0, cfg=MetricsConfig(n_components=5), spacing=SPACING
    )
    assert results[TRUTH]["response_r2"] > 0.99
    assert np.isclose(results[TRUTH]["reconstruction_r2"], 1.0)
    assert results[CLEAN_DAS]["response_r2"] > 0.8
    # Pooled over every brain voxel, and only 8 of 216 carry the change, so the noise of
    # the other 208 caps the clean series well below 1; it is still far above noise alone.
    assert results[CLEAN_DAS]["reconstruction_r2"] > 0.1
    for key in set(BEAMFORMERS) - {CLEAN_DAS}:
        assert results[key]["response_r2"] < 0.2
        assert abs(results[key]["reconstruction_r2"]) < 0.1


def test_the_condition_average_map_of_a_clear_signal_is_located_and_noise_is_not():
    results = volume_run_metrics(
        _arrays(signal=0.5), root_seed=0, cfg=MetricsConfig(n_components=5), spacing=SPACING
    )
    assert np.isclose(results[TRUTH]["map_correlation"], 1.0)
    assert results[TRUTH]["peak_error_mm"] == 0.0 and results[TRUTH]["half_max_dice"] == 1.0
    assert results[CLEAN_DAS]["map_correlation"] > 0.9
    assert results[CLEAN_DAS]["half_max_dice"] > 0.8
    # The brightest voxel of the map is one of the 2 x 2 x 2 activated block, as the
    # truth's is: at most the block's diagonal apart.
    assert results[CLEAN_DAS]["peak_error_mm"] <= 1e3 * SPACING * np.sqrt(3.0) + 1e-9
    for key in set(BEAMFORMERS) - {CLEAN_DAS}:
        assert results[key]["map_correlation"] < 0.5


# ---- The same run under other measurement settings (lab_series) ---------------------------

LAB_SHAPE = (5, 5, 4)
RUN_CFG = VolumeRunConfig()  # onsets at 10, 50 and 90 s, 0.4 s of frames per image
AVERAGED = LabParams(ensemble_duration_scale=2.5, frame_rate_scale=5.0, averaging=5)


def _lab_arrays(seed: int = 0) -> dict[str, np.ndarray]:
    """A run bundle with the lab bases, 120 images one second apart: a 3 x 3 x 2 patch
    responds to three 20 s blocks; every beamformer sees the blood through the same nearly
    diagonal operator, at 20 times its noise floor and 3 speckle looks per image."""
    rng = np.random.default_rng(seed)
    n_voxels = int(np.prod(LAB_SHAPE))
    baseline = rng.uniform(0.02, 0.04, LAB_SHAPE)
    activation = np.zeros(LAB_SHAPE, dtype=np.float32)
    activation[1:4, 1:4, 1:3] = 1.0
    mask = np.ones(LAB_SHAPE, dtype=bool)
    time = np.arange(120.0)
    task = RUN_CFG.head.task
    # A smooth response to each block: rises over 5 s after the onset, falls over 5 s
    # after the block's end.
    ramp = sum(
        np.clip((time - onset) / 5.0, 0.0, 1.0)
        - np.clip((time - onset - task.block_duration) / 5.0, 0.0, 1.0)
        for onset in task.onsets
    )
    amplitude = task.peak_fractional_change * ramp
    blood = blood_patterns(baseline, activation, spontaneous_patterns(mask, SeedTree(seed)))
    operator = np.eye(n_voxels) + 0.02 * rng.uniform(0.0, 1.0, (n_voxels, n_voxels))
    bases = sensor_bases(operator, blood, cell_volume=1.0)
    floor = np.full(n_voxels, 0.05 * bases["rest"].mean(), dtype=np.float32)
    arrays = {
        "time": time,
        "label": (ramp > 0.5).astype(np.int8),
        "amplitude": amplitude.astype(np.float32),
        "cbv": cbv_at(baseline, activation, amplitude).astype(np.float32),
        "activation": activation,
        "brain_mask": mask,
        "lab/noise_frames": np.array(200.0),
        **{f"lab/truth/{name}": pattern.astype(np.float32) for name, pattern in blood.items()},
    }
    for key in BEAMFORMERS:
        arrays.update({f"lab/{key}/{name}": basis for name, basis in bases.items()})
        arrays[f"noise_floor/{key}"] = floor
        arrays[f"effective_frames/{key}"] = np.full(n_voxels, 3.0, dtype=np.float32)
    return arrays


def _lab_scores(arrays: dict[str, np.ndarray], params: LabParams, seed: int = 0):
    series, response = lab_series(arrays, RUN_CFG, params, SeedTree(seed).rng("noise_lab", 0))
    return volume_run_metrics(
        arrays, seed, MetricsConfig(n_components=5), SPACING, series, response
    )


def test_lab_series_at_the_runs_settings_carries_the_runs_truth_and_response():
    arrays = _lab_arrays()
    series, response = lab_series(arrays, RUN_CFG, LabParams(), np.random.default_rng(0))
    assert set(series) == set(SERIES)
    assert all(images.shape == (120, *LAB_SHAPE) for images in series.values())
    np.testing.assert_allclose(series[TRUTH], arrays["cbv"], rtol=1e-5)
    np.testing.assert_allclose(response, arrays["amplitude"], rtol=1e-6)


def test_lab_series_is_reproducible_from_the_seed_stream_and_differs_between_seeds():
    arrays = _lab_arrays()
    first, _ = lab_series(arrays, RUN_CFG, AVERAGED, SeedTree(4).rng("noise_lab", 0))
    again, _ = lab_series(arrays, RUN_CFG, AVERAGED, SeedTree(4).rng("noise_lab", 0))
    other, _ = lab_series(arrays, RUN_CFG, AVERAGED, SeedTree(5).rng("noise_lab", 0))
    np.testing.assert_array_equal(first[CLEAN_DAS], again[CLEAN_DAS])
    assert not np.array_equal(first[CLEAN_DAS], other[CLEAN_DAS])


def test_without_measurement_noise_every_series_decodes_the_response():
    scores = _lab_scores(_lab_arrays(), LabParams(measurement_noise=False))
    for name in SERIES:
        assert scores[name]["response_r2"] > 0.99
        assert scores[name]["map_correlation"] > 0.99


def test_a_longer_acquisition_and_a_trailing_average_raise_the_decoding_score():
    # 3 speckle looks per image as run: a voxel fluctuates by 58 %, the 18-voxel patch by
    # 14 %, against a response of at most 20 %, and the decoder finds nothing. 2.5 times the
    # acquisition and 5 images give about 37 looks: the patch fluctuates by 4 %. Over
    # seeds 0 to 7 the score rises by 0.30 to 0.64; the bar is 0.2 on the first three.
    for seed in (0, 1, 2):
        arrays = _lab_arrays(seed)
        as_run = _lab_scores(arrays, LabParams(), seed)[CLEAN_DAS]["response_r2"]
        averaged = _lab_scores(arrays, AVERAGED, seed)[CLEAN_DAS]["response_r2"]
        assert as_run < 0.2
        assert averaged > as_run + 0.2


def test_scores_use_the_truth_of_the_draw_when_the_lab_changes_the_response():
    # A delayed response: the ground truth of the draw is the delayed one. Scored against
    # it, the truth is perfect; scored against the run's own (undelayed) truth it is not.
    arrays = _lab_arrays()
    delayed = replace(LabParams(measurement_noise=False), response_delay=4.0)
    series, response = lab_series(arrays, RUN_CFG, delayed, np.random.default_rng(0))
    cfg = MetricsConfig(n_components=5)
    scores = volume_run_metrics(arrays, 0, cfg, SPACING, series, response)
    assert np.isclose(scores[TRUTH]["reconstruction_r2"], 1.0)
    assert scores[TRUTH]["response_r2"] > 0.99
    against_the_run = volume_run_metrics(arrays, 0, cfg, SPACING, {**series, TRUTH: arrays["cbv"]})
    assert against_the_run[CLEAN_DAS]["response_r2"] < 0.99


# ---- The filtered decoder: the last images kept apart (ROADMAP D-038) ----------------------

LONG_ACQUISITION = replace(AVERAGED, averaging=1)


def test_filtered_decoder_has_no_lag_where_averaging_the_images_has():
    # Without noise an image is the response exactly, so a decoder of single images is
    # perfect. A decoder of 5-image trailing means cannot be: the mean follows the response
    # of the last 5 s (0.846 to 0.850 here). The filtered decoder looks back over the same
    # 5 images and loses nothing.
    for seed in (0, 1, 2):
        arrays = _lab_arrays(seed)
        averaged = _lab_scores(arrays, replace(AVERAGED, measurement_noise=False), seed)
        apart = _lab_scores(arrays, replace(LONG_ACQUISITION, measurement_noise=False), seed)
        assert averaged[CLEAN_DAS]["response_r2"] < 0.9
        assert apart[CLEAN_DAS]["response_r2_filtered"] > 0.999


def test_filtered_decoder_uses_the_earlier_images_under_noise():
    # With noise one image decodes nothing here and five do: over seeds 0 to 7 the filtered
    # decoder scores 0.30 to 0.59 above the single-image decoder (and within 0.04 of the
    # decoder of averaged images, which is the same information); the bar is 0.2.
    for seed in (0, 1, 2):
        scores = _lab_scores(_lab_arrays(seed), LONG_ACQUISITION, seed)[CLEAN_DAS]
        assert scores["response_r2_filtered"] > scores["response_r2"] + 0.2
