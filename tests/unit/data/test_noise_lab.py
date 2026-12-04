"""data.noise_lab: the bases are exact, the defaults reproduce the run, each setting acts where
it should."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from neurosim.common.seeding import SeedTree
from neurosim.head.cbv import cbv_at
from neurosim.data.noise_lab import (
    N_PATTERNS,
    LabParams,
    blood_patterns,
    lab_draw,
    sensor_bases,
    spontaneous_patterns,
    trailing_mean,
)

SHAPE = (4, 4, 3)
V = int(np.prod(SHAPE))
TIMES = np.arange(30.0)
ONSETS = (5.0, 18.0)


def _setup(seed: int = 0):
    rng = np.random.default_rng(seed)
    baseline = rng.uniform(0.02, 0.05, SHAPE)
    activation = np.zeros(SHAPE)
    activation[1:3, 1:3, 1] = 1.0
    mask = np.ones(SHAPE, dtype=bool)
    patterns = spontaneous_patterns(mask, SeedTree(seed))
    blood = blood_patterns(baseline, activation, patterns)
    operator = rng.uniform(0.0, 1.0, (V, V)) * np.eye(V) * 5.0 + rng.uniform(0.0, 0.1, (V, V))
    bases = {"key": sensor_bases(operator, blood, cell_volume=1e-9)}
    shape = np.clip(np.sin((TIMES - 5.0) / 6.0), 0.0, None)  # any response shape in [0, 1]
    return baseline, activation, blood, operator, bases, shape


# Speckle and noise made negligible: a run acquiring for 1 us per image, stretched a
# million times (1 s, the time between images) at a million times the frame rate.
QUIET = LabParams(ensemble_duration_scale=1e6, frame_rate_scale=1e6)


def _draw(params: LabParams, seed: int = 0, floor_scale: float = 1.0, ensemble: float = 0.4):
    baseline, activation, blood, operator, bases, shape = _setup()
    floor = {"key": np.full(V, 1e-12 * floor_scale, dtype=np.float32)}
    frames = {"key": np.full(V, 2.0, dtype=np.float32)}
    return lab_draw(
        blood, bases, floor, frames, 200.0, TIMES, shape, ONSETS, ensemble, SHAPE, 1.0, params,
        np.random.default_rng(seed),
    )


def test_patterns_are_smooth_unit_rms_fields_from_their_own_stream():
    mask = np.ones(SHAPE, dtype=bool)
    patterns = spontaneous_patterns(mask, SeedTree(3))
    assert patterns.shape == (N_PATTERNS, *SHAPE)
    np.testing.assert_allclose(np.sqrt((patterns**2).mean(axis=(1, 2, 3))), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(patterns, spontaneous_patterns(mask, SeedTree(3)))


def test_bases_rebuild_the_expected_image_of_any_combination_exactly():
    baseline, activation, blood, operator, bases, _ = _setup()
    a = 0.13
    cbv = cbv_at(baseline, activation, a).astype(np.float64)
    direct = operator @ (cbv.ravel() * 1e-9)
    rebuilt = bases["key"]["rest"] + a * bases["key"]["task"].astype(np.float64)
    np.testing.assert_allclose(rebuilt, direct, rtol=1e-5)


def test_defaults_give_the_runs_ground_truth():
    baseline, activation, *_, shape = _setup()
    run = _draw(LabParams())
    expected = cbv_at(baseline, activation, 0.2 * shape).reshape(TIMES.size, -1)
    np.testing.assert_allclose(run.truth, expected, rtol=1e-5)
    np.testing.assert_allclose(run.response, 0.2 * shape)


def test_with_negligible_noise_each_image_is_its_expected_value_over_the_floor():
    *_, bases, shape = _setup()
    run = _draw(QUIET, ensemble=1e-6)
    expected = bases["key"]["rest"][None, :] + (0.2 * shape)[:, None] * bases["key"]["task"]
    # 2e6 independent looks leave a relative spread of 0.07 %; 1440 values reach about
    # 4 standard deviations, so 0.5 % bounds the leftover randomness, not a model error.
    np.testing.assert_allclose(run.series["key"] * 1e-12, expected, rtol=5e-3)


def test_motion_moves_the_sensor_view_but_not_the_truth():
    still = _draw(QUIET, ensemble=1e-6)
    moving = _draw(replace(QUIET, motion_rms=1.5), ensemble=1e-6)
    np.testing.assert_array_equal(still.truth, moving.truth)
    assert np.abs(still.series["key"] - moving.series["key"]).max() > 0.01 * np.abs(
        still.series["key"]
    ).max()


def test_delay_shifts_the_response_and_averaging_is_a_trailing_mean():
    base = _draw(QUIET, ensemble=1e-6)
    delayed = _draw(replace(QUIET, response_delay=3.0), ensemble=1e-6)
    np.testing.assert_allclose(delayed.response[3:], base.response[:-3], atol=1e-12)
    raw = _draw(LabParams(), seed=5)
    averaged = _draw(replace(LabParams(), averaging=4), seed=5)
    np.testing.assert_allclose(averaged.series["key"][10], raw.series["key"][7:11].mean(axis=0))


def test_acquisition_cannot_outlast_the_time_between_images():
    import pytest

    with pytest.raises(ValueError, match="exceeds the time between images"):
        _draw(LabParams(ensemble_duration_scale=3.0))


def test_a_faster_frame_rate_averages_noise_but_adds_no_blood_looks():
    # No electronic noise to speak of (tiny floor): only speckle is left, which the frame
    # rate cannot change, so the spread of the images stays the same.
    slow = _draw(LabParams(), seed=2, floor_scale=1e-9)
    fast = _draw(LabParams(frame_rate_scale=5.0), seed=2, floor_scale=1e-9)
    ratio = fast.series["key"].std() / slow.series["key"].std()
    assert 0.9 < ratio < 1.1


def test_without_measurement_noise_a_linear_decoder_recovers_the_response():
    # The positive control: noise-free images are an exact linear function of the response.
    from neurosim.recon.metrics import response_r2, stratified_folds

    run = _draw(LabParams(measurement_noise=False))
    labels = (run.response > 0.5 * run.response.max()).astype(int)
    folds = stratified_folds(labels, 3, np.arange(TIMES.size))
    assert response_r2(run.series["key"], run.response, folds, n_components=5) > 0.99
    noisy = _draw(LabParams())
    assert not np.allclose(noisy.series["key"], run.series["key"])


def test_trailing_mean_averages_what_has_been_seen_so_far():
    values = np.arange(12.0).reshape(6, 2) ** 2
    averaged = trailing_mean(values, 3)
    np.testing.assert_allclose(averaged[0], values[0])
    np.testing.assert_allclose(averaged[1], values[:2].mean(axis=0))
    np.testing.assert_allclose(averaged[5], values[3:6].mean(axis=0))
    np.testing.assert_array_equal(trailing_mean(values, 1), values)
