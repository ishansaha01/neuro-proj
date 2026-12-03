"""fus.backends.bent_ray3d, the RayBank contract and the 3D helpers it relies on (ROADMAP D-024)."""

from __future__ import annotations

import dataclasses

import numba
import numpy as np
import pytest

from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D
from neurosim.common.units import db_cm_mhz_to_np_m
from neurosim.fus.backends.bent_ray3d import (
    bent_ray3d_bank,
    trace_bent_rays3d,
    volume_maps,
)
from neurosim.fus.backends.bent_ray_paths import (
    flux_transmission_squared,
    interface_transmission_squared,
    layer_normals,
)
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.geometry import check_volume_geometry
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.types import MatrixTransducer, RayBank

SPACING = 0.5e-3  # [m]
GRID = Grid3D((25, 25, 33), SPACING, (-6.0e-3, -6.0e-3, 0.0))
ARRAY = MatrixTransducer(n_x=3, n_y=2, pitch=2.0e-3, element_size=1.5e-3,
                         center_frequency=2.0e6, fractional_bandwidth=0.6)
ROI = Grid3D((4, 3, 5), 1.0e-3, (-1.5e-3, -1.0e-3, 9.0e-3))
SOFT = Material(1560.0, 1040.0, attenuation=0.5)
BONE = Material(2800.0, 1900.0, attenuation=4.0)
CFG = BentRayConfig()


def _homogeneous(material: Material = SOFT):
    return slab_volume(GRID, material, material, 0.0, 0.0, alpha_power=1.1)


def _flat_slab():
    """Slab faces on cell faces, 4.75 and 8.75 mm deep."""
    return slab_volume(GRID, SOFT, BONE, 9.5 * SPACING, 8 * SPACING, alpha_power=1.1)


def _random_bank(rng: np.random.Generator) -> RayBank:
    shape = (ARRAY.n_elements, *ROI.shape)
    return RayBank(
        roi=ROI,
        delay_residual=(rng.normal(size=shape) * 1e-6).astype(np.float32),
        amplitude=rng.uniform(0.1, 1.0, size=shape).astype(np.float32),
        alpha0_path=rng.uniform(0.0, 0.02, size=shape).astype(np.float32),
        alpha_power=1.1,
        c_ref=C_REF,
        transducer=ARRAY,
        backend="test",
    )


def test_homogeneous_ray_bank_is_one_at_every_frequency():
    bank = RayBank.homogeneous(ARRAY, ROI, C_REF)
    spectra = bank.spectra(np.array([1.0e6, 2.0e6]))
    assert spectra.shape == (2, ARRAY.n_elements, *ROI.shape)
    assert spectra.dtype == np.complex64
    assert np.all(spectra == 1.0)


def test_ray_bank_spectra_follow_the_formula_for_all_and_chosen_elements():
    bank = _random_bank(np.random.default_rng(0))
    freqs = np.array([1.0e6, 1.7e6, 3.0e6])
    expected = (
        bank.amplitude.astype(np.float64)[None]
        * np.exp(
            2j * np.pi * freqs[:, None, None, None, None] * bank.delay_residual[None]
            - db_cm_mhz_to_np_m(1.0, freqs, 1.1)[:, None, None, None, None]
            * bank.alpha0_path[None]
        )
    )
    np.testing.assert_allclose(bank.spectra(freqs), expected, rtol=1e-6, atol=1e-7)
    chosen = np.array([4, 1])
    np.testing.assert_array_equal(bank.spectra(freqs, chosen), bank.spectra(freqs)[:, chosen])


def test_ray_bank_rejects_float64_and_wrong_shapes():
    bank = _random_bank(np.random.default_rng(1))
    with pytest.raises(ValueError, match="float32"):
        dataclasses.replace(bank, amplitude=bank.amplitude.astype(np.float64))
    with pytest.raises(ValueError, match="shape"):
        dataclasses.replace(bank, alpha0_path=bank.alpha0_path[:, :2])


def test_layer_normals_in_3d_follow_flat_and_tilted_faces():
    flat = layer_normals(1.0 / _flat_slab().sound_speed.astype(np.float64), SPACING, 1.0e-3)
    assert flat.shape == (*GRID.shape, 3)
    near = flat[:, :, 8:20]  # around and inside the slab
    np.testing.assert_allclose(np.abs(near[..., 2]), 1.0, atol=1e-9)
    np.testing.assert_allclose(near[..., :2], 0.0, atol=1e-9)

    normal = np.array([np.sin(0.3), -0.2, 1.0])
    normal /= np.linalg.norm(normal)
    tilted = slab_volume(GRID, SOFT, BONE, 6.0e-3, 30.0e-3, 1.1, normal=tuple(normal))
    normals = layer_normals(1.0 / tilted.sound_speed.astype(np.float64), SPACING, 1.0e-3)
    centre = normals[10:15, 10:15, :]
    alignment = np.abs(centre @ normal)[np.linalg.norm(centre, axis=-1) > 0]
    assert alignment.size > 0 and alignment.min() > 0.99

    homogeneous = _homogeneous().sound_speed.astype(np.float64)
    assert not layer_normals(1.0 / homogeneous, SPACING, 1.0e-3).any()


def test_slab_volume_classifies_voxels_along_the_normal():
    normal = (0.6, 0.0, 0.8)
    medium = slab_volume(GRID, SOFT, BONE, 4.0e-3, 2.0e-3, 1.1, normal=normal)
    distance = GRID.coords() @ np.asarray(normal)
    inside = (distance >= 4.0e-3) & (distance < 6.0e-3)
    np.testing.assert_array_equal(medium.sound_speed == BONE.sound_speed, inside)
    assert medium.blood_velocity.shape == (3, *GRID.shape)
    with pytest.raises(ValueError, match="unit vector"):
        slab_volume(GRID, SOFT, BONE, 4.0e-3, 2.0e-3, 1.1, normal=(1.0, 1.0, 0.0))


def test_compiled_transmission_equals_the_array_version():
    rng = np.random.default_rng(2)
    speed = (rng.uniform(1400, 3000, 50), rng.uniform(1400, 3000, 50))
    density = (rng.uniform(900, 2000, 50), rng.uniform(900, 2000, 50))
    tangential = rng.uniform(0.0, 1.0 / 1400.0, 50)
    oblique, _ = interface_transmission_squared(speed, density, tangential, 0.1)
    scalar = [
        flux_transmission_squared(speed[0][i], speed[1][i], density[0][i], density[1][i],
                                  tangential[i], 0.1)
        for i in range(50)
    ]
    np.testing.assert_array_equal(oblique, scalar)


def test_rays_in_a_homogeneous_medium_are_straight_with_unit_amplitude():
    medium = _homogeneous()
    sources = np.array([[0.0, 0.0, 0.0], [-3.1e-3, 2.2e-3, 0.0]])
    points = np.array([[0.0, 0.0, 12.0e-3], [4.0e-3, -3.0e-3, 10.0e-3], [-1.3e-3, 0.7e-3, 3.3e-3]])
    rays = trace_bent_rays3d(medium, volume_maps(medium, CFG.layer_normal_scale), sources,
                             points, CFG)
    distance = np.linalg.norm(points[None] - sources[:, None], axis=-1)
    np.testing.assert_allclose(rays.path_length, distance)
    np.testing.assert_allclose(rays.travel_time, distance / SOFT.sound_speed, rtol=1e-12)
    np.testing.assert_allclose(rays.alpha0_path, distance * SOFT.attenuation, rtol=1e-9)
    np.testing.assert_allclose(rays.spreading, 1.0, rtol=1e-12)
    np.testing.assert_allclose(rays.transmission, 1.0)
    np.testing.assert_allclose(rays.window, 1.0)
    assert not rays.forced.any()


def test_normal_incidence_through_a_flat_slab_gives_the_layered_amplitude():
    medium = _flat_slab()
    point = np.array([[0.0, 0.0, 14.0e-3]])
    rays = trace_bent_rays3d(medium, volume_maps(medium, CFG.layer_normal_scale),
                             np.zeros((1, 3)), point, CFG)
    soft_z, bone_z = SOFT.sound_speed * SOFT.density, BONE.sound_speed * BONE.density
    interface = 4.0 * soft_z * bone_z / (soft_z + bone_z) ** 2  # flux coefficient squared
    assert rays.transmission[0, 0] == pytest.approx(interface, rel=1e-9)
    # Paraxial point-source spreading: S = c_soft L / integral c ds.
    thickness, depth = 8 * SPACING, 14.0e-3
    integral = SOFT.sound_speed * (depth - thickness) + BONE.sound_speed * thickness
    assert rays.spreading[0, 0] == pytest.approx(SOFT.sound_speed * depth / integral, rel=0.01)


def test_bank_is_deterministic_and_independent_of_the_thread_count():
    medium = _flat_slab()
    first = bent_ray3d_bank(medium, ARRAY, ROI, CFG)
    previous = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        second = bent_ray3d_bank(medium, ARRAY, ROI, CFG)
    finally:
        numba.set_num_threads(previous)
    for name in ("delay_residual", "amplitude", "alpha0_path"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert first.backend == "bent_ray" and first.c_ref == C_REF
    assert first.meta["fraction_forced_closure"] == 0.0


def test_bank_batches_give_the_same_values_as_one_batch():
    medium = _flat_slab()
    whole = bent_ray3d_bank(medium, ARRAY, ROI, CFG)
    one_by_one = bent_ray3d_bank(
        medium, ARRAY, ROI, dataclasses.replace(CFG, max_batch_bytes=1)
    )
    assert one_by_one.meta["batch_elements"] == 1
    for name in ("delay_residual", "amplitude", "alpha0_path"):
        np.testing.assert_array_equal(getattr(whole, name), getattr(one_by_one, name))


def test_geometry_checks_reject_points_outside_or_behind_the_array():
    medium = _homogeneous()
    with pytest.raises(ValueError, match="ROI"):
        check_volume_geometry(medium, ARRAY, Grid3D((2, 2, 2), 1e-3, (5.5e-3, 0.0, 5.0e-3)))
    with pytest.raises(ValueError, match="front"):
        check_volume_geometry(medium, ARRAY, Grid3D((2, 2, 2), 1e-3, (0.0, 0.0, 0.0)))
    wide = MatrixTransducer(n_x=8, n_y=1, pitch=2.0e-3, element_size=1.0e-3,
                            center_frequency=2.0e6, fractional_bandwidth=0.6)
    with pytest.raises(ValueError, match="element"):
        check_volume_geometry(medium, wide, ROI)
    with pytest.raises(ValueError, match="inside"):
        trace_bent_rays3d(medium, volume_maps(medium, 1e-3), np.zeros((1, 3)),
                          np.array([[0.0, 0.0, 20.0e-3]]), CFG)
