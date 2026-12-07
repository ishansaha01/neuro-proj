"""3D full-wave Green's functions (`fus.backends.fullwave3d`): plan geometry, recording order,
the shifted and mirrored reference, and the k-space reference speed of the solver wrapper.
The physics against k-Wave is in E-FUS-038 and E-FUS-039."""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest

from neurosim.common.constants import C_REF, RHO_WATER
from neurosim.common.grid import Grid2D, Grid3D
from neurosim.fus.backends.config import KWaveConfig
from neurosim.fus.backends.fullwave3d import _in_mask_order, build_plan_3d, fullwave_greens_3d
from neurosim.fus.backends.fullwave_plan import phase_error_bound
from neurosim.fus.backends.fullwave_solver import simulate
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.greens3d import N_SUB
from neurosim.fus.reference3d import reference_greens_3d
from neurosim.fus.types import MatrixTransducer

SPACING = 0.25e-3  # [m]
FREQS = np.linspace(0.3e6, 0.7e6, 5)  # [Hz]
WATER = Material(sound_speed=C_REF, density=RHO_WATER)
KWAVE = KWaveConfig(cfl=0.3, reverberation_tail=2.0e-6)


def _array(n_x: int = 2, n_y: int = 3, cells: int = 6) -> MatrixTransducer:
    pitch = cells * SPACING
    return MatrixTransducer(n_x=n_x, n_y=n_y, pitch=pitch, element_size=0.9 * pitch,
                            center_frequency=0.5e6, fractional_bandwidth=0.8)


def _medium(half: int = 24, depth: int = 41) -> object:
    grid = Grid3D((2 * half + 1, 2 * half + 1, depth), SPACING, (-half * SPACING,) * 2 + (0.0,))
    return slab_volume(grid, WATER, WATER, 1.0e-3, 0.0, alpha_power=1.5)


def _points() -> np.ndarray:
    """Points on nodes, on both sides of every element, at three depths [m], (27, 3)."""
    axis = np.array([-12, 0, 12]) * SPACING
    x, y, z = np.meshgrid(axis, axis, np.array([20, 28, 36]) * SPACING, indexing="ij")
    return np.stack((x.ravel(), y.ravel(), z.ravel()), axis=-1)


def test_footprints_are_symmetric_about_the_element_centres():
    array = _array()
    plan = build_plan_3d(_medium(), array, _points(), FREQS, KWAVE)
    origin = np.asarray(plan.grid.origin)
    centres = array.element_positions()
    for axis, footprints in enumerate((plan.footprints_x, plan.footprints_y)):
        middle = origin[axis] + SPACING * footprints.mean(axis=1)
        np.testing.assert_allclose(middle, centres[:, axis], atol=1e-12)
    # 0.9 of a 6-cell pitch is 5.4 cells: the 5 nodes within 2.7 cells of an on-node centre.
    assert plan.footprints_x.shape == (array.n_elements, 5)


def test_points_snap_to_their_nodes_and_two_points_on_one_node_are_refused():
    points = _points() + np.array([0.3, -0.2, 0.1]) * SPACING
    plan = build_plan_3d(_medium(), _array(), points, FREQS, KWAVE)
    np.testing.assert_allclose(np.asarray(plan.grid.origin) + SPACING * plan.nodes,
                               _points(), atol=1e-12)
    assert plan.snap_distance == pytest.approx(SPACING * np.sqrt(0.14))
    crowded = np.concatenate((_points(), _points()[:1] + 0.1 * SPACING))
    with pytest.raises(ValueError, match="same grid node"):
        build_plan_3d(_medium(), _array(), crowded, FREQS, KWAVE)


def test_a_pitch_that_is_not_a_whole_number_of_cells_is_refused():
    array = dataclasses.replace(_array(), pitch=5.5 * SPACING, element_size=5.0 * SPACING)
    with pytest.raises(ValueError, match="whole number of medium grid cells"):
        build_plan_3d(_medium(), array, _points(), FREQS, KWAVE)


def test_recording_rows_are_found_for_nodes_in_any_order():
    rng = np.random.default_rng(0)
    shape = (7, 5, 6)
    flat = rng.choice(np.prod(shape), size=20, replace=False)
    nodes = np.stack(np.unravel_index(flat, shape), axis=-1)
    recorded = np.sort(flat)  # a recording holds the masked points in C order
    np.testing.assert_array_equal(recorded[_in_mask_order(nodes, shape)], flat)


def test_the_reference_is_shifted_and_mirrored_to_every_element():
    """A medium whose field is the reference field must give the free-space Green's function.

    The stand-in field depends on the lateral distances from the element centre and on the
    depth, as the field of a symmetric element in a homogeneous medium does. The reference
    array holds it as seen from the reference element; the medium spectra hold it for every
    element directly. The assembly must map one onto the other (B = 1)."""
    array = _array()
    points = _points()
    plan = build_plan_3d(_medium(), array, points, FREQS, KWAVE)
    half_footprint = 0.5 * (plan.footprints_x.shape[1] - 1)

    def field(dx: np.ndarray, dy: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """(nf, *broadcast shape of the arguments); distances in grid cells."""
        lateral = np.exp(1j * (0.3 * dx + 0.17 * dy**2 + 0.05 * depth))
        return (1.0 + 1e-6 * FREQS).reshape((-1,) + (1,) * lateral.ndim) * lateral[None]

    sx = np.abs(plan.shifts - half_footprint)
    reference = field(sx[:, None, None], sx[None, :, None], plan.depths[None, None, :])
    centre_x = plan.footprints_x.mean(axis=1)[:, None]
    centre_y = plan.footprints_y.mean(axis=1)[:, None]
    medium = field(np.abs(plan.nodes[None, :, 0] - centre_x),
                   np.abs(plan.nodes[None, :, 1] - centre_y), plan.nodes[None, :, 2])
    greens = fullwave_greens_3d(plan, array, points, FREQS, medium, reference, KWAVE)
    expected = reference_greens_3d(array, points, FREQS, C_REF, N_SUB)
    np.testing.assert_allclose(greens, expected, rtol=1e-5)


def test_a_time_step_beyond_the_stability_limit_of_a_low_reference_speed_is_refused():
    """With the reference at C_REF and a 3000 m/s layer, k-Wave's limit in 2D is CFL 0.47 of
    the fastest speed: 2 / (C_REF k_max) arcsin(C_REF / 3000), k_max = pi sqrt(2) / dx."""
    grid = Grid2D.from_extent((-3.0e-3, 3.0e-3), (0.0, 6.0e-3), SPACING)
    speed = np.full(grid.shape, C_REF)
    speed[10:14] = 3000.0
    mask = np.zeros(grid.shape, dtype=bool)
    mask[0, 12] = True
    cfg = dataclasses.replace(KWAVE, kspace_reference_speed=C_REF)

    def run(cfl: float) -> np.ndarray:
        return simulate(sound_speed=speed, density=np.full(grid.shape, RHO_WATER),
                        attenuation=np.zeros(grid.shape), alpha_power=1.5, spacing=SPACING,
                        dt=cfl * SPACING / 3000.0, n_steps=5, source_mask=mask,
                        source_signals=np.ones((1, 5)), sensor_mask=mask, pml=(5, 5), cfg=cfg)

    with pytest.raises(ValueError, match="stability limit"):
        run(0.5)
    assert np.all(np.isfinite(run(0.3)))


def test_the_phase_error_bound_vanishes_at_the_reference_speed_and_grows_away_from_it():
    plan = types.SimpleNamespace(medium_speed_range=(C_REF, C_REF), dt=1e-8, longest_path=0.04)
    assert phase_error_bound(plan, 2e6, C_REF) == pytest.approx(0.0, abs=1e-12)
    head = types.SimpleNamespace(medium_speed_range=(1480.0, 3440.0), dt=1.3e-8,
                                 longest_path=0.04)
    assert phase_error_bound(head, 3e6, C_REF) < 0.2 * phase_error_bound(head, 3e6)
