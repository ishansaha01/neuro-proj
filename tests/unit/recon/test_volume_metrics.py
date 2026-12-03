"""recon.volume_metrics: the 3D decoding baseline on synthetic volume series."""

from __future__ import annotations

import numpy as np

from neurosim.data.types import BEAMFORMERS, CLEAN_DAS
from neurosim.recon.config import MetricsConfig
from neurosim.recon.volume_metrics import SERIES, TRUTH, summarise, volume_run_metrics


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
        _arrays(signal=0.5), root_seed=0, cfg=MetricsConfig(n_components=5)
    )
    assert set(results) == set(SERIES)
    assert results[TRUTH]["decoding_accuracy"] == 1.0
    assert results[CLEAN_DAS]["matched_filter_accuracy"] > 0.95
    assert results[CLEAN_DAS]["activation_dice"] > 0.8
    for key in set(BEAMFORMERS) - {CLEAN_DAS}:
        assert results[key]["matched_filter_accuracy"] < 0.8
        assert results[key]["activation_dice"] < 0.5


def test_folds_come_from_the_seed_so_scores_are_reproducible():
    first = volume_run_metrics(_arrays(0.05), root_seed=3, cfg=MetricsConfig(n_components=5))
    again = volume_run_metrics(_arrays(0.05), root_seed=3, cfg=MetricsConfig(n_components=5))
    assert first == again


def test_summary_gives_mean_sd_and_count_over_runs():
    runs = [volume_run_metrics(_arrays(0.5, seed), seed, MetricsConfig(n_components=5))
            for seed in (0, 1)]
    summary = summarise(runs)
    accuracy = summary[CLEAN_DAS]["matched_filter_accuracy"]
    values = [run[CLEAN_DAS]["matched_filter_accuracy"] for run in runs]
    assert accuracy["n"] == 2 and np.isclose(accuracy["mean"], np.mean(values))


def test_ground_truth_scores_one_and_a_clear_signal_beats_noise_on_both_scores():
    results = volume_run_metrics(
        _arrays(signal=0.5), root_seed=0, cfg=MetricsConfig(n_components=5)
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
