"""data.volume: grids, sequence, CT maps and the 3D nominal noise level (the run itself is
exercised end to end by scripts/run_sim3d.py on a small config)."""

from __future__ import annotations

import numpy as np
import pytest

from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D
from neurosim.ct.config import CtConfig
from neurosim.ct.acoustics import nominal_hu_mapping
from neurosim.data.ct_prior import ct_medium_maps
from neurosim.data.timecourse import regional_change
from neurosim.data.volume import (
    VolumeRunConfig,
    VoxelGridConfig,
    medium_grid_3d,
    roi_grid,
    sequence_3d,
)
from neurosim.fus.config import default_matrix_transducer
from neurosim.fus.noise import nominal_blood_echo_power_3d
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import MatrixTransducer, RayBank


def test_voxels_are_centred_on_the_probe_axis_and_the_roi_holds_them_with_a_margin():
    cfg = VolumeRunConfig(voxels=VoxelGridConfig((5, 3, 4), 1.0e-3, 12.0e-3))
    voxels, roi = cfg.voxels.grid(), roi_grid(cfg)
    x, y, z = voxels.axes()
    assert x[0] == -x[-1] and y[0] == -y[-1] and z[0] == 12.0e-3
    rx, ry, rz = roi.axes()
    assert np.isclose(rx[0], x[0] - 1e-3) and np.isclose(rz[-1], z[-1] + 1e-3)
    assert roi.shape == (7, 5, 6)


def test_medium_grid_starts_at_the_array_face_and_covers_the_aperture_and_the_roi():
    cfg = VolumeRunConfig()
    transducer = default_matrix_transducer()
    grid = medium_grid_3d(cfg, transducer)
    x, y, z = grid.axes()
    assert z[0] == 0.0 and z[-1] >= roi_grid(cfg).axes()[2][-1] + cfg.medium_margin - 1e-12
    assert x[-1] >= 0.5 * transducer.n_x * transducer.pitch and np.isclose(x[0], -x[-1])
    assert np.allclose(x, y)


def test_sequence_fires_every_pair_of_tilts():
    sequence = sequence_3d(VolumeRunConfig(tilts_deg=(-5.0, 5.0)))
    pairs = set(zip(sequence.angles_deg, sequence.elevation_angles_deg))
    assert pairs == {(-5.0, -5.0), (-5.0, 5.0), (5.0, -5.0), (5.0, 5.0)}


def test_ct_maps_of_a_volume_follow_the_plane_rules():
    ct = CtConfig()
    hu = np.array([-1000.0, 0.0, 400.0, 1500.0], dtype=np.float32).reshape(1, 2, 2)
    maps = ct_medium_maps(hu, nominal_hu_mapping(ct), 1.0, 300.0, n_velocity=3)
    assert maps["blood_velocity"].shape == (3, 1, 2, 2)
    np.testing.assert_array_equal(maps["labels"].ravel() > 0, [False, False, True, True])
    assert np.all(maps["porosity"][maps["labels"] == 0] == 0.0)


def test_nominal_3d_echo_power_grows_with_the_roi_volume():
    transducer = MatrixTransducer(4, 4, 1.0e-3, 0.9e-3, 2.0e6, 0.6)
    freqs = band_frequencies(transducer, 20, 20.0)
    sequence = sequence_3d(VolumeRunConfig(tilts_deg=(0.0,)))
    small = RayBank.homogeneous(transducer, Grid3D((3, 3, 3), 1e-3, (-1e-3, -1e-3, 10e-3)), C_REF)
    large = RayBank.homogeneous(transducer, Grid3D((3, 3, 5), 1e-3, (-1e-3, -1e-3, 9e-3)), C_REF)
    p_small = nominal_blood_echo_power_3d(small, freqs, sequence, 0.03)
    p_large = nominal_blood_echo_power_3d(large, freqs, sequence, 0.03)
    assert p_small > 0.0
    # Same ROI centre, so the same unit echo: the power scales with the volume.
    assert p_large / p_small == pytest.approx(5.0 / 3.0, rel=1e-9)


def test_regional_change_works_on_volumes():
    weights = np.zeros((2, 2, 2))
    weights[0, 0, 0] = 1.0
    series = np.ones((3, 2, 2, 2))
    series[2, 0, 0, 0] = 1.5
    change = regional_change(series, weights, np.array([True, True, False]))
    np.testing.assert_allclose(change, [0.0, 0.0, 0.5])


def test_ct_volume_medium_reads_the_whole_head_ct_at_the_medium_nodes():
    from neurosim.common.grid import ProbeFrame
    from neurosim.common.seeding import SeedTree
    from neurosim.ct.types import CtVolume
    from neurosim.data.volume import ct_volume_medium

    head_grid = Grid3D((21, 21, 21), 1e-3, (-10e-3, -10e-3, -10e-3))
    z = head_grid.coords()[..., 2]
    hu = np.where(z > 2e-3, 1200.0, 0.0).astype(np.float32)  # bone above z = 2 mm
    ct = CtVolume(hu=hu, grid=head_grid)
    # Probe at z = 8 mm looking down -z: probe depth d is head z = 8 mm - d.
    frame = ProbeFrame((0.0, 0.0, 8e-3), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
    grid = Grid3D((3, 3, 11), 1e-3, (-1e-3, -1e-3, 0.0))
    medium, hu_on_grid, meta = ct_volume_medium(ct, frame, grid, VolumeRunConfig(), SeedTree(0))
    depth = grid.axes()[2]
    bone = depth < 5.5e-3  # head z > 2.5 mm, clear of the interpolated edge
    soft = depth > 6.5e-3
    assert np.all(hu_on_grid[:, :, bone] == 1200.0) and np.all(hu_on_grid[:, :, soft] == 0.0)
    assert np.all(medium.labels[:, :, bone] > 0) and np.all(medium.labels[:, :, soft] == 0)
    assert medium.sound_speed[1, 1, 0] > medium.sound_speed[1, 1, -1]
    assert meta["ct_shape"] == [21, 21, 21]
    outside = Grid3D((3, 3, 30), 1e-3, (-1e-3, -1e-3, 0.0))
    with pytest.raises(ValueError, match="outside the CT"):
        ct_volume_medium(ct, frame, outside, VolumeRunConfig(), SeedTree(0))
