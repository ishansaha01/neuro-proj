"""The 3D imaging chain (ROADMAP D-024): greens3d, synthesis3d, beamform3d, operators3d, and
the 3D parts of resolution, speckle, window and synthesis."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid2D, Grid3D
from neurosim.common.units import db_cm_mhz_to_np_m
from neurosim.fus.beamform3d import beamform_3d, make_beamformer_3d, receive_apodization_3d
from neurosim.fus.config import BeamformingConfig, OperatorSupportConfig
from neurosim.fus.greens3d import TabulatedGreens3D, medium_greens_3d, trilinear_weights
from neurosim.fus.operators import pd_operator
from neurosim.fus.operators3d import psf_operator_3d
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.reference3d import reference_greens_3d
from neurosim.fus.resolution import (
    axial_correlation_length,
    image_spectrum,
    transmit_sine_aperture,
    transverse_correlation_lengths_3d,
)
from neurosim.fus.speckle import cell_flow_correlation_3d, pixel_independent_frames
from neurosim.fus.synthesis import transmit_delays
from neurosim.fus.synthesis3d import channel_spectra_3d
from neurosim.fus.types import (
    MatrixTransducer,
    PlaneWaveSequence,
    RayBank,
    Transducer,
    VolumeScatterers,
)
from neurosim.fus.window import round_trip_span

ARRAY = MatrixTransducer(n_x=6, n_y=5, pitch=1.0e-3, element_size=0.9e-3,
                         center_frequency=2.0e6, fractional_bandwidth=0.6)
SEQUENCE = PlaneWaveSequence((-6.0, 0.0, 6.0), 500.0, 20, (4.0, 0.0, -4.0))
ROI = Grid3D((7, 7, 7), 1.0e-3, (-3.0e-3, -3.0e-3, 12.0e-3))
PIXELS = Grid3D((4, 3, 4), 0.5e-3, (-0.75e-3, -0.5e-3, 14.0e-3))
FREQS = band_frequencies(ARRAY, 40, 20.0)


def _smooth_bank(seed: int = 0) -> RayBank:
    """A bank with smooth random ray parameters (a stand-in for an aberrating medium)."""
    rng = np.random.default_rng(seed)
    points = ROI.coords()
    shape = (ARRAY.n_elements, *ROI.shape)
    tilt = rng.normal(size=(ARRAY.n_elements, 3))
    residual = 1e-7 * np.einsum("ec,xyzc->exyz", tilt, points / 3e-3) + 5e-8
    amplitude = 0.6 + 0.1 * np.einsum("ec,xyzc->exyz", tilt, points / 1e-2) ** 2
    return RayBank(
        roi=ROI,
        delay_residual=residual.astype(np.float32),
        amplitude=amplitude.astype(np.float32),
        alpha0_path=np.full(shape, 2e-3, dtype=np.float32),
        alpha_power=1.1,
        c_ref=C_REF,
        transducer=ARRAY,
        backend="test",
    )


def test_matrix_firing_delays_are_projections_on_the_transmit_direction():
    delays = transmit_delays(ARRAY, SEQUENCE, C_REF)
    positions = ARRAY.element_positions()
    angles = np.radians(np.array([[-6.0, 4.0], [0.0, 0.0], [6.0, -4.0]]))
    expected = (np.sin(angles) @ positions[:, :2].T) / C_REF
    np.testing.assert_allclose(delays, expected - expected.min(axis=1, keepdims=True), atol=1e-18)


def test_round_trip_span_of_a_plane_grid_equals_that_of_its_one_plane_volume():
    linear = Transducer(16, 0.4e-3, 0.36e-3, 2.0e6, 0.6)
    sequence = PlaneWaveSequence((-5.0, 5.0), 500.0, 10)
    plane = Grid2D.from_extent((-4e-3, 4e-3), (10e-3, 20e-3), 1e-3)
    volume = Grid3D((9, 1, 11), 1e-3, (-4e-3, 0.0, 10e-3))
    # The volume's single layer of cells spans y = -0.5 to 0.5 mm, the plane has y = 0:
    # the volume's span is slightly larger, otherwise the two agree.
    span_plane = round_trip_span(linear, sequence, plane, C_REF)
    span_volume = round_trip_span(linear, sequence, volume, C_REF)
    assert span_volume >= span_plane
    assert span_volume == pytest.approx(span_plane, rel=0.02)


def test_trilinear_weights_reproduce_linear_functions_and_refuse_far_points():
    rng = np.random.default_rng(3)
    points = ROI.coords().reshape(-1, 3)
    linear = points @ np.array([2.0, -1.0, 0.5]) + 0.3
    inside = rng.uniform(ROI.origin, np.asarray(ROI.origin) + 6e-3, size=(50, 3))
    nodes, weights = trilinear_weights(ROI, inside)
    np.testing.assert_allclose(weights.sum(axis=0), 1.0)
    np.testing.assert_allclose(
        (linear[nodes] * weights).sum(axis=0), inside @ np.array([2.0, -1.0, 0.5]) + 0.3
    )
    with pytest.raises(ValueError, match="outside the bank ROI"):
        trilinear_weights(ROI, np.array([[0.0, 0.0, 30e-3]]))


def test_medium_greens_is_the_reference_times_the_rebuilt_bank():
    bank = _smooth_bank()
    nodes = ROI.coords()[::3, ::3, ::3].reshape(-1, 3)  # on ROI nodes: no interpolation
    greens = medium_greens_3d(bank, nodes, FREQS)
    reference = reference_greens_3d(ARRAY, nodes, FREQS, C_REF, 3)
    rebuilt = bank.spectra(FREQS)[:, :, ::3, ::3, ::3].reshape(FREQS.size, ARRAY.n_elements, -1)
    np.testing.assert_allclose(greens, reference * rebuilt, rtol=2e-5)
    homogeneous = medium_greens_3d(RayBank.homogeneous(ARRAY, ROI, C_REF), nodes, FREQS)
    np.testing.assert_allclose(homogeneous, reference, rtol=1e-12)
    assert db_cm_mhz_to_np_m(1.0, FREQS, 1.1).shape == FREQS.shape


def test_a_unit_scatterer_images_to_one_at_its_pixel_in_the_model_medium():
    bank = _smooth_bank()
    beamformer = make_beamformer_3d(PIXELS, bank, FREQS, SEQUENCE)
    points = PIXELS.coords().reshape(-1, 3)
    for index in (0, 17, points.shape[0] - 1):
        spectra = channel_spectra_3d(
            bank, FREQS, VolumeScatterers(points[index][None], np.ones(1)), SEQUENCE
        )
        image = beamform_3d(beamformer, spectra).reshape(-1)
        assert image[index] == pytest.approx(1.0, abs=2e-6)


def test_frames_beamformed_together_equal_frames_beamformed_alone():
    bank = RayBank.homogeneous(ARRAY, ROI, C_REF)
    beamformer = make_beamformer_3d(PIXELS, bank, FREQS, SEQUENCE)
    rng = np.random.default_rng(4)
    spectra = rng.normal(size=(3, FREQS.size, 3, ARRAY.n_elements)) + 0j
    together = beamform_3d(beamformer, spectra)
    assert together.shape == (3, *PIXELS.shape)
    for frame in range(3):
        np.testing.assert_allclose(together[frame], beamform_3d(beamformer, spectra[frame]),
                                   rtol=1e-6)
    with pytest.raises(ValueError, match="expected"):
        beamform_3d(beamformer, spectra[..., :-1])


def test_noise_gain_is_the_sum_of_the_squared_weights():
    beamformer = make_beamformer_3d(PIXELS, _smooth_bank(), FREQS, SEQUENCE)
    total = np.zeros(PIXELS.n_voxels)
    for _, tx_weights, rx_weights in beamformer.weight_chunks():
        tx_sum = (np.abs(tx_weights) ** 2).sum(axis=1)
        rx_sum = (np.abs(rx_weights) ** 2).sum(axis=1)
        total += (tx_sum * rx_sum).sum(axis=0)
    np.testing.assert_allclose(beamformer.noise_gain.reshape(-1), total, rtol=1e-5)


def test_receive_apodization_limits_the_aperture_per_axis():
    points = np.array([[0.0, 0.0, 4.0e-3], [2.0e-3, -1.0e-3, 4.0e-3]])
    whole = receive_apodization_3d(ARRAY, points, BeamformingConfig())
    assert np.all(whole == 1.0)
    limited = receive_apodization_3d(ARRAY, points, BeamformingConfig(f_number=2.0))
    elements = ARRAY.element_positions()
    expected = np.all(np.abs(elements[:, None, :2] - points[None, :, :2]) <= 1.0e-3, axis=-1)
    np.testing.assert_array_equal(limited > 0.0, expected)
    hann = receive_apodization_3d(ARRAY, points, BeamformingConfig(window="hann"))
    assert hann.max() <= 1.0 and hann.min() >= 0.0 and np.any((hann > 0) & (hann < 1))


def test_sparse_operator_holds_the_beamformed_images_inside_its_support():
    bank, model = _smooth_bank(0), RayBank.homogeneous(ARRAY, ROI, C_REF)
    rng = np.random.default_rng(5)
    sources = rng.uniform((-1.5e-3, -1.5e-3, 13.5e-3), (1.5e-3, 1.5e-3, 16.5e-3), size=(12, 3))
    support = OperatorSupportConfig(half_lateral=1.0e-3, half_elevation=0.8e-3, half_axial=0.7e-3)
    operator = psf_operator_3d(bank, model, FREQS, PIXELS, sources, SEQUENCE, support=support)
    assert sparse.isspmatrix_csr(operator) and operator.dtype == np.complex64
    beamformer = make_beamformer_3d(PIXELS, model, FREQS, SEQUENCE)
    spectra = np.stack(
        [channel_spectra_3d(bank, FREQS, VolumeScatterers(s[None], np.ones(1)), SEQUENCE)
         for s in sources]
    )
    dense = beamform_3d(beamformer, spectra).reshape(sources.shape[0], -1).T
    pixels = PIXELS.coords().reshape(-1, 3)
    half = np.array([1.0e-3, 0.8e-3, 0.7e-3])
    inside = np.all(np.abs(pixels[:, None, :] - sources[None, :, :]) <= half, axis=-1)
    assert operator.nnz == inside.sum()
    stored = operator.toarray()
    scale = np.abs(dense).max()
    np.testing.assert_allclose(stored[inside], dense[inside], atol=1e-5 * scale)
    assert np.all(stored[~inside] == 0.0)
    power = pd_operator(operator)
    assert sparse.issparse(power)
    np.testing.assert_allclose(power.toarray(), np.abs(stored) ** 2, rtol=1e-5)


def test_3d_frequency_weighting_and_transmit_apertures():
    np.testing.assert_allclose(
        image_spectrum(ARRAY, FREQS, 3) / image_spectrum(ARRAY, FREQS, 2), np.sqrt(FREQS)
    )
    grid_of_tilts = PlaneWaveSequence(
        (-10.0, -10.0, 10.0, 10.0, 0.0), 500.0, 1, (-10.0, 10.0, -10.0, 10.0, 0.0)
    )
    for axis in (0, 1):
        centre, width = transmit_sine_aperture(grid_of_tilts, axis)
        assert centre == pytest.approx(0.0, abs=1e-15)
        assert width == pytest.approx(1.5 * 2 * np.sin(np.radians(10.0)), rel=1e-6)


def test_transverse_lengths_of_a_square_array_are_equal_on_axis():
    square = MatrixTransducer(8, 8, 1.0e-3, 0.9e-3, 2.0e6, 0.6)
    single = PlaneWaveSequence((0.0,), 500.0, 1)
    points = np.array([[0.0, 0.0, 15.0e-3]])
    lateral, elevation = transverse_correlation_lengths_3d(
        square, single, BeamformingConfig(), points, FREQS, C_REF
    )
    assert lateral[0] == pytest.approx(elevation[0], rel=1e-12)
    # One plane wave, boxcar aperture: about lambda z / D at the mean wavelength.
    assert lateral[0] == pytest.approx(C_REF / 2.0e6 * 15.0 / 8.0, rel=0.15)
    assert axial_correlation_length(square, FREQS, C_REF, n_dims=3) < axial_correlation_length(
        square, FREQS, C_REF, n_dims=2
    ) * 1.1


def test_3d_flow_correlation_uses_the_elevation_length_for_flow_along_y():
    points = np.array([[0.0, 0.0, 15.0e-3]] * 2)
    velocity = np.array([[0.0, 0.0, 0.0], [0.0, 2.0e-2, 0.0]])
    correlation = cell_flow_correlation_3d(
        velocity, points, ARRAY, SEQUENCE, BeamformingConfig(), FREQS, C_REF
    )
    assert correlation.shape == (2, SEQUENCE.n_frames)
    np.testing.assert_allclose(np.abs(correlation[0]), 1.0)
    _, elevation = transverse_correlation_lengths_3d(
        ARRAY, SEQUENCE, BeamformingConfig(), points[:1], FREQS, C_REF
    )
    lag = 1.0 / SEQUENCE.frame_rate
    assert np.abs(correlation[1, 1]) ** 2 == pytest.approx(
        np.exp(-np.pi * (2.0e-2 * lag / elevation[0]) ** 2), rel=1e-5
    )
    with pytest.raises(ValueError):
        cell_flow_correlation_3d(velocity[:, :2], points, ARRAY, SEQUENCE, BeamformingConfig(),
                                 FREQS, C_REF)


def test_independent_frames_from_a_sparse_operator_equal_the_dense_result():
    rng = np.random.default_rng(6)
    dense = rng.uniform(size=(5, 8)) * (rng.uniform(size=(5, 8)) > 0.5)
    correlation = np.exp(-np.outer(rng.uniform(0.1, 1.0, 8), np.arange(12))).astype(np.complex64)
    cbv = rng.uniform(0.01, 0.05, 8)
    np.testing.assert_allclose(
        pixel_independent_frames(sparse.csr_matrix(dense), cbv, correlation),
        pixel_independent_frames(dense, cbv, correlation),
        rtol=1e-6,
    )


def test_a_support_covering_every_source_gives_the_full_beamformed_operator():
    # One tile (the dense fast path) must hold exactly what synthesis plus beamforming give.
    bank, model = _smooth_bank(1), RayBank.homogeneous(ARRAY, ROI, C_REF)
    rng = np.random.default_rng(6)
    sources = rng.uniform((-1.5e-3, -1.5e-3, 13.5e-3), (1.5e-3, 1.5e-3, 16.5e-3), size=(9, 3))
    support = OperatorSupportConfig(half_lateral=1.0e-2, half_elevation=1.0e-2, half_axial=1.0e-2)
    operator = psf_operator_3d(bank, model, FREQS, PIXELS, sources, SEQUENCE, support=support)
    assert operator.nnz == PIXELS.n_voxels * sources.shape[0]
    beamformer = make_beamformer_3d(PIXELS, model, FREQS, SEQUENCE)
    spectra = np.stack(
        [channel_spectra_3d(bank, FREQS, VolumeScatterers(s[None], np.ones(1)), SEQUENCE)
         for s in sources]
    )
    dense = beamform_3d(beamformer, spectra).reshape(sources.shape[0], -1).T
    np.testing.assert_allclose(
        operator.toarray(), dense, atol=1e-5 * np.abs(dense).max()
    )


def test_a_tabulated_medium_gives_the_operator_of_the_bank_it_tabulates():
    # The full-wave path (D-038) hands the operator Green's functions at the sources only.
    bank, model = _smooth_bank(2), RayBank.homogeneous(ARRAY, ROI, C_REF)
    sources = PIXELS.coords().reshape(-1, 3)
    table = TabulatedGreens3D(ARRAY, C_REF, FREQS, sources,
                              medium_greens_3d(bank, sources, FREQS).astype(np.complex64))
    support = OperatorSupportConfig(half_lateral=1.0e-3, half_elevation=1.0e-3, half_axial=1.0e-3)
    expected = psf_operator_3d(bank, model, FREQS, PIXELS, sources, SEQUENCE, support=support)
    operator = psf_operator_3d(table, model, FREQS, PIXELS, sources, SEQUENCE, support=support)
    np.testing.assert_allclose(operator.toarray(), expected.toarray(),
                               atol=1e-5 * abs(expected).max())
    with pytest.raises(ValueError, match="not among the tabulated"):
        medium_greens_3d(table, sources[:2] + 1e-4, FREQS)
    with pytest.raises(ValueError, match="not among the tabulated"):
        medium_greens_3d(table, sources[:2], FREQS[:2] + 1.0)
