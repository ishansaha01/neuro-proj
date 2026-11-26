"""fus.reference3d and the matrix transducer / two-tilt sequence types (ROADMAP D-024)."""

from __future__ import annotations

import numpy as np
import pytest

from neurosim.fus.reference3d import reference_greens_3d
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence

C_REF = 1540.0
ARRAY = MatrixTransducer(n_x=4, n_y=3, pitch=0.77e-3, element_size=0.7e-3,
                         center_frequency=2.0e6, fractional_bandwidth=0.6)
POINTS = np.array([[0.0, 0.0, 10.0e-3], [2.0e-3, -1.0e-3, 25.0e-3], [-4.0e-3, 3.0e-3, 40.0e-3]])


def test_matrix_elements_are_centred_and_numbered_x_fastest():
    positions = ARRAY.element_positions()
    assert positions.shape == (12, 3)
    np.testing.assert_allclose(positions.mean(axis=0), 0.0, atol=1e-18)
    np.testing.assert_allclose(positions[1] - positions[0], [ARRAY.pitch, 0.0, 0.0])
    np.testing.assert_allclose(positions[ARRAY.n_x] - positions[0], [0.0, ARRAY.pitch, 0.0])
    assert ARRAY.aperture == pytest.approx(4 * 0.77e-3)


def test_matrix_rejects_elements_wider_than_the_pitch():
    with pytest.raises(ValueError, match="element_size"):
        MatrixTransducer(2, 2, 0.5e-3, 0.6e-3, 2.0e6, 0.6)


def test_sequence_directions_are_unit_and_reduce_to_2d_without_elevation_tilts():
    flat = PlaneWaveSequence(angles_deg=(-10.0, 0.0, 10.0), frame_rate=500.0, n_frames=10)
    directions = flat.directions()
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)
    np.testing.assert_allclose(directions[:, 1], 0.0)
    np.testing.assert_allclose(directions[:, 0], np.sin(np.radians([-10.0, 0.0, 10.0])))
    tilted = PlaneWaveSequence((5.0,), 500.0, 10, elevation_angles_deg=(-7.0,))
    assert tilted.directions()[0, 1] == pytest.approx(np.sin(np.radians(-7.0)))
    with pytest.raises(ValueError, match="one per"):
        PlaneWaveSequence((0.0, 5.0), 500.0, 10, elevation_angles_deg=(1.0,))


def test_point_element_green_function_is_the_spherical_wave():
    point_array = MatrixTransducer(1, 1, 1.0e-3, 1.0e-3, 2.0e6, 0.6)
    freqs = np.array([1.5e6, 2.0e6])
    greens = reference_greens_3d(point_array, POINTS, freqs, C_REF, n_sub=1)
    r = np.linalg.norm(POINTS, axis=1)
    k = 2.0 * np.pi * freqs / C_REF
    expected = np.exp(1j * k[:, None] * r[None, :]) / (4.0 * np.pi * r[None, :])
    np.testing.assert_allclose(greens[:, 0, :], expected, rtol=1e-12)


def test_uniform_frequency_recurrence_matches_direct_exponentials():
    uniform = np.linspace(1.0e6, 3.0e6, 9)
    perturbed = uniform.copy()
    perturbed[4] += 1.0  # breaks uniformity: the direct route is used
    fast = reference_greens_3d(ARRAY, POINTS, uniform, C_REF)
    direct = reference_greens_3d(ARRAY, POINTS, perturbed, C_REF)
    keep = [0, 1, 2, 3, 5, 6, 7, 8]
    np.testing.assert_allclose(fast[keep], direct[keep], rtol=1e-10)


def test_output_shape_follows_the_field_points_and_rejects_points_behind_the_array():
    grid_points = np.zeros((2, 3, 3)) + [0.0, 0.0, 5.0e-3]
    assert reference_greens_3d(ARRAY, grid_points, np.array([2.0e6]), C_REF).shape == (1, 12, 2, 3)
    with pytest.raises(ValueError, match="z > 0"):
        reference_greens_3d(ARRAY, np.array([[0.0, 0.0, -1.0e-3]]), np.array([2.0e6]), C_REF)
