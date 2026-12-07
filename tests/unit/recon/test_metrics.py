"""Evaluation metrics on cases with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from scipy import ndimage

from neurosim.common.seeding import SeedTree
from neurosim.recon.gauge import gauge_free_basis, remove_gauge
from neurosim.recon.metrics import (
    activation_cnr,
    activation_dice,
    cbv_correlation,
    centroid_distance,
    decoding_accuracy,
    delay_error,
    FourierShells,
    dice_overlap,
    fourier_shells,
    fsc_resolution,
    image_spread,
    interval_coverage,
    map_correlation,
    map_roughness,
    operator_agreement,
    peak_distance,
    rank_correlation,
    reconstruction_panel,
    stratified_folds,
    structural_similarity,
    task_change_map,
    task_t_map,
)


def _rng(sub: int) -> np.random.Generator:
    return SeedTree(0).rng("recon_sampling", 9000, sub)


def _task_images(rng: np.random.Generator, n: int = 40, gain: float = 5.0):
    """Noise images with a response in the top-left 3 x 3 pixels of the task trials."""
    labels = np.tile([0, 1], n // 2)
    activation = np.zeros((8, 8))
    activation[:3, :3] = 1.0
    images = 10.0 + rng.standard_normal((n, 8, 8))
    images += gain * labels[:, None, None] * activation
    return images, labels, activation


def test_stratified_folds_balance_the_classes():
    labels = np.array([0] * 12 + [1] * 8)
    folds = stratified_folds(labels, 4, _rng(0).permutation(20))
    for fold in range(4):
        assert np.sum(labels[folds == fold] == 0) == 3
        assert np.sum(labels[folds == fold] == 1) == 2
    with pytest.raises(ValueError):
        stratified_folds(np.array([0, 0, 0, 1]), 2, np.arange(4))


def test_decoder_separates_separable_classes_and_not_shuffled_ones():
    rng = _rng(1)
    images, labels, _ = _task_images(rng, n=60)
    folds = stratified_folds(labels, 5, rng.permutation(60))
    assert decoding_accuracy(images, labels, folds, 10) == 1.0
    shuffled = rng.permutation(labels)
    accuracies = [
        decoding_accuracy(
            images,
            shuffled := rng.permutation(labels),
            stratified_folds(shuffled, 5, rng.permutation(60)),
            10,
        )
        for _ in range(20)
    ]
    assert abs(np.mean(accuracies) - 0.5) < 0.1
    assert shuffled.shape == labels.shape


def test_t_map_is_the_welch_statistic():
    images = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 10.0]).reshape(6, 1, 1)
    labels = np.array([0, 0, 0, 1, 1, 1])
    # rest: mean 2, var 1; task: mean 7, var 7; t = 5 / sqrt(1/3 + 7/3)
    np.testing.assert_allclose(task_t_map(images, labels), [[5.0 / np.sqrt(8.0 / 3.0)]])
    assert task_t_map(np.ones((4, 2, 2)), np.array([0, 0, 1, 1])).max() == 0.0


def test_dice_overlap_known_values():
    first = np.array([1, 1, 0, 0], dtype=bool)
    assert dice_overlap(first, first) == 1.0
    assert dice_overlap(first, ~first) == 0.0
    assert dice_overlap(first, np.array([1, 0, 1, 0], dtype=bool)) == 0.5
    assert dice_overlap(np.zeros(4, dtype=bool), np.zeros(4, dtype=bool)) == 0.0


def test_activation_dice_finds_a_strong_response():
    images, labels, activation = _task_images(_rng(2))
    mask = np.ones((8, 8), dtype=bool)
    assert activation_dice(images, labels, activation, mask, 5.0, 0.5) == 1.0
    assert activation_dice(images, 1 - labels, activation, mask, 5.0, 0.5) == 0.0


def test_cbv_correlation_is_scale_invariant_and_masked():
    rng = _rng(3)
    truth = rng.uniform(size=(3, 6, 6))
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:5, 1:5] = True
    estimate = 3.0 * truth + 1.0
    estimate[:, ~mask] = rng.uniform(size=(3, int((~mask).sum())))
    np.testing.assert_allclose(cbv_correlation(estimate, truth, mask), 1.0)
    np.testing.assert_allclose(cbv_correlation(-estimate, truth, mask), -1.0)


def test_cnr_is_the_d_prime_of_the_region_ratio():
    labels = np.array([0, 0, 1, 1])
    activation = np.array([[1.0, 0.0]])
    mask = np.ones((1, 2), dtype=bool)
    # active / reference ratios: rest 1.0 and 1.2, task 1.9 and 2.1 -> (2.0 - 1.1) / sqrt(0.02)
    images = np.array([[[1.0, 1.0]], [[2.4, 2.0]], [[1.9, 1.0]], [[4.2, 2.0]]])
    np.testing.assert_allclose(
        activation_cnr(images, labels, activation, mask, 0.5, 0.01), 0.9 / np.sqrt(0.02)
    )
    with pytest.raises(ValueError):
        activation_cnr(images, labels, np.ones((1, 2)), mask, 0.5, 0.01)


def test_coverage_of_gaussian_posterior_samples_is_nominal():
    rng = _rng(4)
    n_values, n_samples = 40000, 4
    centre = rng.standard_normal(n_values)
    scale = rng.uniform(0.5, 2.0, n_values)
    truth = centre + scale * rng.standard_normal(n_values)
    samples = centre + scale * rng.standard_normal((n_samples, n_values))
    levels = np.array([0.5, 0.8, 0.9])
    coverage = interval_coverage(samples, truth, levels)
    np.testing.assert_allclose(coverage, levels, atol=0.01)  # binomial error at most 0.0025
    narrow = interval_coverage(centre + 0.5 * (samples - centre), truth, levels)
    assert np.all(narrow < levels - 0.1)
    with pytest.raises(ValueError):
        interval_coverage(samples[:1], truth, levels)


def test_delay_error_ignores_the_gauge_directions():
    element_x = np.linspace(-0.01, 0.01, 16)
    rng = _rng(5)
    truth = 1e-7 * rng.standard_normal(16)
    shifted = truth + 3e-7 + 2e-5 * element_x
    assert delay_error(shifted, truth, element_x, "mean_tilt") < 1e-20
    assert delay_error(shifted, truth, element_x, "mean") > 1e-8
    bump = np.zeros(16)
    bump[3] = 1e-7
    residual = remove_gauge(bump, element_x, "mean")
    np.testing.assert_allclose(
        delay_error(truth + bump, truth, element_x, "mean"), np.sqrt(np.mean(residual**2))
    )


@pytest.mark.parametrize("gauge, n_gauge", [("mean", 1), ("mean_tilt", 2)])
def test_gauge_free_basis_is_orthonormal_and_orthogonal_to_the_gauge(gauge, n_gauge):
    element_x = np.linspace(-0.01, 0.01, 16)
    basis = gauge_free_basis(element_x, gauge)
    assert basis.shape == (16, 16 - n_gauge)
    np.testing.assert_allclose(basis.T @ basis, np.eye(16 - n_gauge), atol=1e-12)
    np.testing.assert_allclose(basis.T @ np.ones(16), 0.0, atol=1e-12)
    if gauge == "mean_tilt":
        np.testing.assert_allclose(basis.T @ element_x, 0.0, atol=1e-12)
    # Smoothest first: mode k has k + n_gauge sign changes, give or take one.
    for k in range(8):
        changes = int(np.sum(np.diff(np.sign(basis[:, k])) != 0))
        assert abs(changes - (k + n_gauge)) <= 1
    with pytest.raises(ValueError):
        gauge_free_basis(element_x, "none")


def test_rank_correlation_ignores_monotone_amplitude_changes():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.0, 1.0, (6, 7, 5))
    mask = np.ones(truth.shape, dtype=bool)
    distorted = truth**4  # same order, very different amplitudes
    assert rank_correlation(distorted, truth, mask) == pytest.approx(1.0)
    assert map_correlation(distorted, truth, mask) < 0.95


def test_peak_and_centroid_distance_measure_a_shift_in_metres():
    truth = np.zeros((9, 9, 9))
    truth[4, 4, 4] = 1.0
    shifted = np.roll(truth, (3, 0, 4), axis=(0, 1, 2))
    mask = np.ones(truth.shape, dtype=bool)
    assert peak_distance(shifted, truth, mask, 1e-3) == pytest.approx(5e-3)
    assert centroid_distance(shifted, truth, mask, 1e-3) == pytest.approx(5e-3)
    assert centroid_distance(-truth, truth, mask, 1e-3) == np.inf


def test_reconstruction_panel_is_perfect_for_the_truth_and_drops_for_a_shift():
    rng = np.random.default_rng(1)
    labels = np.tile([0, 1], 20)
    pattern = np.zeros((8, 8, 8))
    pattern[3:5, 3:5, 3:5] = np.arange(1, 9).reshape(2, 2, 2) / 8.0  # graded: an order to get
    strength = rng.uniform(0.5, 1.0, (40, 1, 1, 1))
    truth = 0.03 + 0.01 * labels[:, None, None, None] * strength * pattern
    mask = np.ones(pattern.shape, dtype=bool)
    folds = np.arange(40) % 5
    perfect = reconstruction_panel(truth, truth, labels, mask, folds, 1e-3)
    assert perfect["r2"] == pytest.approx(1.0)
    assert perfect["rank_correlation"] == pytest.approx(1.0)
    assert perfect["peak_error_mm"] == 0.0 and perfect["half_max_dice"] == 1.0
    assert perfect["ssim_map"] == pytest.approx(1.0) and perfect["ssim_frames"] == pytest.approx(1.0)
    assert perfect["fsc_map_mm"] == pytest.approx(2.0)  # the finest shell of an 8-voxel side
    moved = reconstruction_panel(np.roll(truth, 2, axis=3), truth, labels, mask, folds, 1e-3)
    assert moved["centroid_error_mm"] == pytest.approx(2.0)
    assert moved["r2"] < 0.5


def test_panel_rank_correlation_is_not_capped_by_ties_outside_the_response():
    rng = np.random.default_rng(2)
    labels = np.tile([0, 1], 20)
    pattern = np.zeros((8, 8, 8))
    pattern[2:6, 2:6, 2:6] = rng.uniform(0.2, 1.0, (4, 4, 4))
    truth = 0.03 + 0.01 * labels[:, None, None, None] * pattern
    noisy = truth + 1e-9 * rng.standard_normal(truth.shape)  # breaks the ties outside
    mask = np.ones(pattern.shape, dtype=bool)
    panel = reconstruction_panel(noisy, truth, labels, mask, np.arange(40) % 5, 1e-3)
    assert panel["rank_correlation"] > 0.99
    assert rank_correlation(
        task_change_map(noisy, labels), task_change_map(truth, labels), mask
    ) < 0.9


def test_operator_agreement_known_cases():
    rng = _rng(7)
    truth = rng.uniform(0.0, 1.0, (30, 40))
    same = operator_agreement(truth, truth)
    assert same["gain_db"] == pytest.approx(0.0, abs=1e-12)
    assert same["shape_error"] == pytest.approx(0.0, abs=1e-12)
    assert same["psf_correlation"] == pytest.approx(1.0)
    # Twice as bright: the gain is -3 dB and the shape is untouched.
    bright = operator_agreement(truth, 2.0 * truth)
    assert bright["gain_db"] == pytest.approx(-10.0 * np.log10(2.0))
    assert bright["shape_error"] == pytest.approx(0.0, abs=1e-12)
    assert bright["psf_correlation"] == pytest.approx(1.0)
    # Shifted point-spread functions: the shape is wrong whatever the gain.
    shifted = operator_agreement(truth, np.roll(truth, 5, axis=1))
    assert shifted["shape_error"] > 0.3
    assert abs(shifted["psf_correlation"]) < 0.5


def test_operator_agreement_skips_constant_rows():
    truth = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    prediction = np.array([[2.0, 4.0, 6.0], [0.0, 5.0, 1.0]])
    assert operator_agreement(truth, prediction)["psf_correlation"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="shapes"):
        operator_agreement(truth, prediction[:1])


def test_map_roughness_of_a_ramp_and_its_scale_invariance():
    ramp = np.broadcast_to(np.arange(6.0)[:, None, None], (6, 4, 5))
    assert map_roughness(ramp) == pytest.approx(1.0 / np.mean(ramp**2))
    assert map_roughness(7.0 * ramp) == pytest.approx(map_roughness(ramp))
    assert map_roughness(np.ones((4, 4, 4))) == 0.0


def test_image_spread_of_a_response_whose_strength_varies():
    labels = np.tile([0, 1], 20)
    pattern = _rng(5).standard_normal((4, 4))
    strength = np.where(labels == 1, 1.0 + 0.3 * _rng(6).standard_normal(40), 0.0)
    images = 2.0 + strength[:, None, None] * pattern
    task = strength[labels == 1]
    assert image_spread(images, labels) == pytest.approx(task.std() / task.mean())
    assert image_spread(2.0 + (labels[:, None, None] == 1) * pattern, labels) == pytest.approx(0.0, abs=1e-12)


def _shell_index(n: int) -> np.ndarray:
    """Radial frequency of an n-cube's DFT samples in units of 1 / n, rounded."""
    i = np.fft.fftfreq(n, 1.0 / n)
    return np.rint(np.sqrt(sum(a**2 for a in np.meshgrid(i, i, i, indexing="ij")))).astype(int)


def test_fourier_shells_find_where_an_estimate_stops_carrying_the_truth():
    """Below shell 5 the estimate is the truth (times 3); above it, unrelated noise."""
    n, spacing = 32, 1e-3
    rng = _rng(20)
    truth = rng.standard_normal((n, n, n))
    noise = np.fft.fftn(rng.standard_normal((n, n, n)))
    keep = _shell_index(n) <= 5
    estimate = np.real(np.fft.ifftn(np.where(keep, 3.0 * np.fft.fftn(truth), noise)))
    shells = fourier_shells(estimate, truth, spacing)
    np.testing.assert_allclose(shells.frequency, np.arange(1, 17) / (n * spacing))
    np.testing.assert_allclose(shells.correlation[:5], 1.0, atol=1e-9)
    np.testing.assert_allclose(shells.power_ratio[:5], 9.0, rtol=1e-9)
    assert np.all(np.abs(shells.correlation[5:]) < 0.15)  # about 1/sqrt(shell size) by chance
    assert 1.0 / shells.frequency[5] < fsc_resolution(shells) < 1.0 / shells.frequency[4]


def test_fourier_shells_pool_the_images_of_a_series():
    rng = _rng(21)
    truth, estimate = rng.standard_normal((2, 3, 6, 6, 6))
    pooled = fourier_shells(estimate, truth, 1e-3)
    cross = sum(np.real(np.fft.fftn(e) * np.conj(np.fft.fftn(t))) for e, t in zip(estimate, truth))
    power_e = sum(np.abs(np.fft.fftn(e)) ** 2 for e in estimate)
    power_t = sum(np.abs(np.fft.fftn(t)) ** 2 for t in truth)
    shell = _shell_index(6)
    expected = [cross[shell == k].sum() / np.sqrt(power_e[shell == k].sum() * power_t[shell == k].sum())
                for k in (1, 2, 3)]
    np.testing.assert_allclose(pooled.correlation, expected, rtol=1e-12)


def test_fsc_resolution_interpolates_and_has_two_limits():
    frequency = np.array([100.0, 200.0, 300.0])
    crossing = FourierShells(frequency, np.array([0.9, 0.7, 0.3]), np.ones(3))
    assert fsc_resolution(crossing) == pytest.approx(1.0 / 250.0)
    assert fsc_resolution(crossing._replace(correlation=np.array([0.9, 0.8, 0.6]))) == pytest.approx(1.0 / 300.0)
    assert fsc_resolution(crossing._replace(correlation=np.array([0.4, 0.8, 0.9]))) == np.inf
    assert fsc_resolution(crossing._replace(correlation=np.array([0.9, np.nan, 0.9]))) == pytest.approx(1.0 / 200.0)


def test_structural_similarity_equals_its_definition_at_a_voxel():
    """At the centre of a 15-cube the Gaussian window (radius 6 voxels) sees no edge, so the
    index is the weighted moments of Wang et al. (2004), written out."""
    rng = _rng(22)
    truth = rng.standard_normal((15, 15, 15))
    estimate = 0.6 * truth + rng.standard_normal(truth.shape) + 0.3
    taps = np.exp(-0.5 * (np.arange(-6, 7) / 1.5) ** 2)
    weights = np.einsum("i,j,k->ijk", taps, taps, taps)
    weights /= weights.sum()
    x, y = estimate[1:14, 1:14, 1:14], truth[1:14, 1:14, 1:14]
    mx, my = (weights * x).sum(), (weights * y).sum()
    vx, vy = (weights * (x - mx) ** 2).sum(), (weights * (y - my) ** 2).sum()
    cxy = (weights * (x - mx) * (y - my)).sum()
    data_range = 4.0
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    expected = (2 * mx * my + c1) * (2 * cxy + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    centre = np.zeros(truth.shape, dtype=bool)
    centre[7, 7, 7] = True
    assert structural_similarity(estimate, truth, centre, data_range) == pytest.approx(expected, rel=1e-9)


def test_blur_keeps_the_coarse_structure_and_loses_ssim():
    """A blurred truth: the coarse shells still correlate, the fine shells lose power, and
    SSIM, which also scores local contrast, drops below 1."""
    rng = _rng(23)
    truth = ndimage.gaussian_filter(rng.standard_normal((24, 24, 24)), 1.0, mode="wrap")
    blurred = ndimage.gaussian_filter(truth, 1.5, mode="wrap")
    shells = fourier_shells(blurred, truth, 1e-3)
    # A real, positive filter keeps every frequency's phase; only its gain varying across a
    # shell's width (most at the fine shells) keeps the correlation below 1.
    assert np.all(shells.correlation[:3] > 0.99) and np.all(shells.correlation > 0.9)
    assert shells.power_ratio[-1] < 0.01 < shells.power_ratio[0]
    mask = np.ones(truth.shape, dtype=bool)
    assert structural_similarity(truth, truth, mask, np.ptp(truth)) == pytest.approx(1.0)
    assert structural_similarity(blurred, truth, mask, np.ptp(truth)) < 0.8
