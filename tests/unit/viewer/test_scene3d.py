"""viewer.scene3d: isosurfaces, plane-wave arrival times and the 3D scene payload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.grid import Grid3D, ProbeFrame
from neurosim.common.seeding import SeedTree
from neurosim.fus.types import MatrixTransducer
from neurosim.head.config import HeadConfig
from neurosim.head.generate import generate_head
from neurosim.head.plane import default_frame, sample_frame
from neurosim.head.types import Tissue
from neurosim.viewer.export import decode_array
from neurosim.viewer.scene3d import (
    build_scene3d_payload,
    element_squares,
    frame_fits,
    plane_wave_arrival,
    surface_nets,
)

CONFIGS = Path(__file__).resolve().parents[3] / "configs"


def _sphere(radius: float, n: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surface nets of `radius - |x|` on an n^3 grid centred on the origin (grid units)."""
    centre = 0.5 * (n - 1)
    axis = np.arange(n) - centre
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    vertices, faces = surface_nets(radius - np.sqrt(x**2 + y**2 + z**2), 0.0)
    return vertices - centre, faces, axis


def test_surface_nets_sphere_is_closed_round_and_wound_outwards():
    radius = 10.0
    vertices, faces, _ = _sphere(radius)
    # Closed: every edge belongs to exactly two triangles.
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert set(counts.tolist()) == {2}
    # On the sphere to a small fraction of a voxel.
    assert np.max(np.abs(np.linalg.norm(vertices, axis=1) - radius)) < 0.1
    # Outward normals: the divergence-theorem volume is positive and close to 4/3 pi r^3.
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    assert volume == pytest.approx(4.0 / 3.0 * np.pi * radius**3, rel=0.03)


def test_surface_nets_normals_point_from_inside_to_outside_for_each_axis():
    vertices, faces, _ = _sphere(8.0, n=30)
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    centroids = (a + b + c) / 3.0
    assert np.all(np.einsum("ij,ij->i", normals, centroids) > 0.0)


def test_surface_nets_without_a_crossing_has_no_faces():
    vertices, faces = surface_nets(np.zeros((4, 5, 6)), 0.5)
    assert vertices.shape == (0, 3) and faces.shape == (0, 3)


def _small_transducer() -> MatrixTransducer:
    return MatrixTransducer(
        n_x=3, n_y=2, pitch=2.0e-3, element_size=1.8e-3, center_frequency=2.0e6,
        fractional_bandwidth=0.6,
    )


def test_plane_wave_arrival_in_a_homogeneous_medium_is_the_nearest_element_distance():
    grid = Grid3D((13, 11, 15), 0.5e-3, (-3.0e-3, -2.5e-3, 0.0))
    speed = 1540.0
    transducer = _small_transducer()
    arrival = plane_wave_arrival(np.full(grid.shape, speed, np.float32), grid, transducer)
    points = grid.coords()[..., None, :]
    nearest = np.linalg.norm(points - transducer.element_positions(), axis=-1).min(-1)
    np.testing.assert_allclose(arrival, nearest / speed, rtol=0.0, atol=1.0e-12)


@pytest.fixture(scope="module")
def small_scene():
    """The small test head (2 mm box) and a 0.5 mm probe-frame box under its default probe."""
    cfg = from_dict(HeadConfig, load_yaml(CONFIGS / "head_small.yaml"))
    head = generate_head(cfg, SeedTree(0))
    frame = default_frame(head, cfg)
    grid = Grid3D((11, 11, 51), 0.5e-3, (-2.5e-3, -2.5e-3, 0.0))
    assert frame_fits(head, frame, grid)
    return head, sample_frame(head, frame, grid, head.materials)


def test_scene3d_payload_is_json_with_valid_meshes_and_a_skull_delay_only_below_the_skull(
    small_scene,
):
    head, medium = small_scene
    payload = build_scene3d_payload(head, medium, _small_transducer(), 4, {"seed": 0})
    json.dumps(payload)
    keys = [surface["key"] for surface in payload["surfaces"]]
    assert keys == ["scalp", "skull_outer", "skull_inner", "brain", "activation"]
    meshes = [*payload["surfaces"], payload["elements"]]
    meshes += [w[side] for w in payload["wavefronts"] for side in ("skull", "clean")]
    lower = np.asarray(payload["head_box_mm"]["lower"]) - head.grid.spacing * 1e3
    upper = np.asarray(payload["head_box_mm"]["upper"]) + head.grid.spacing * 1e3
    for mesh in meshes:
        vertices = decode_array(mesh["vertices"])
        faces = decode_array(mesh["faces"])
        assert vertices.dtype == np.float32 and faces.dtype == np.uint32
        assert faces.size > 0 and faces.max() < vertices.shape[0]
        # Every mesh is in the head frame, inside the head volume.
        assert np.all(vertices >= lower) and np.all(vertices <= upper)
    assert decode_array(payload["elements"]["faces"]).shape == (2 * 6, 3)
    times = [w["time_us"] for w in payload["wavefronts"]]
    assert np.all(np.diff(times) > 0)
    delay = np.asarray(payload["axis_profile"]["delay_ns"])
    labels = medium.labels[5, 5]
    above = labels < Tissue.SKULL_OUTER
    below = labels >= Tissue.CSF
    assert np.all(delay[above] == 0.0)
    # Faster bone: the wave through the skull arrives earlier below it.
    assert np.all(delay[below] < 0.0)


def test_element_squares_lie_on_the_array_face_with_the_element_size():
    head_frame = ProbeFrame(
        origin=(0.01, 0.0, 0.0), u_lateral=(0.0, 1.0, 0.0), u_elevation=(0.0, 0.0, 1.0),
        u_depth=(1.0, 0.0, 0.0),
    )
    transducer = _small_transducer()
    mesh = element_squares(transducer, head_frame)
    vertices = decode_array(mesh["vertices"]).astype(np.float64) / 1e3
    # The array face is the plane x = 10 mm in this head frame.
    np.testing.assert_allclose(vertices[:, 0], 0.01, atol=1e-9)
    side = np.linalg.norm(vertices[1] - vertices[0])
    assert side == pytest.approx(transducer.element_size, rel=1e-6)


def test_model_slice_holds_the_imaging_plane_of_the_head_and_the_wave(small_scene):
    from neurosim.viewer.scene3d import model_slice

    head, medium = small_scene
    transducer = _small_transducer()
    arrival = np.zeros(medium.grid.shape) + medium.grid.coords()[..., 2] / 1540.0
    result = model_slice(head, medium.frame, transducer, medium.grid, arrival, arrival, None)
    n_z, n_x = result["shape"]
    labels = decode_array(result["labels"])
    assert labels.shape == (n_z, n_x)
    # Depth runs down the rows: the top row is outside the head (gel), deeper rows are not.
    assert labels[0, n_x // 2] == Tissue.BACKGROUND and labels[-1, n_x // 2] > Tissue.CSF
    times = decode_array(result["arrival_us"]["skull"])
    inside = np.isfinite(times)
    # NaN outside the wave grid (5 mm wide here, the slice 32 mm), finite inside it.
    assert inside.any() and not inside.all()
    assert "ct_hu" not in result and len(result["elements_x_mm"]) == transducer.n_x
