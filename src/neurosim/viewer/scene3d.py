"""Interactive 3D scene of a head, the matrix probe and a transmitted wave (ROADMAP D-024).

Everything the page draws is computed here; the page (`scene3d.html`) only renders triangles.
`scripts/export_scene3d.py` builds the page for one head. Every mesh is in the head frame
[mm], so the page draws the whole head, the probe on its scalp and the wave below it together.

- **Head surfaces** (scalp, outer and inner skull surface, brain, activated region) are
  isosurfaces of the whole head volume: the zero level of the signed-distance field of each
  surface (`HeadVolume.sdf`, `head.types.SURFACES`), and half the peak of the activation.
- **The probe**: one square per element, of the element size, on the array face.
- **The transmitted wave.** A plane wave fired at 0 degrees by every element at once reaches
  a point at the earliest arrival over all elements, `T(x) = min_e T_e(x)` (Huygens), with
  `T_e` the first-arrival time of element `e` from the 3D eikonal solver
  (`fus.backends.eikonal3d`), on a box in the probe frame (`head.plane.sample_frame`). It is
  computed through the real head and through the same head with the skull given grey-matter
  properties (`head.ablations.remove_skull`, the paired clean medium of D-010). Wavefronts
  are the isosurfaces `T = t` at evenly spaced times.
- **Isosurfaces** use naive surface nets (Gibson 1998, "Constrained elastic surface nets",
  MERL TR-99-24, without the relaxation step): one vertex per grid cell that the surface
  crosses, at the mean of the cell's edge crossings, and one quad per crossed grid edge
  joining the four cells around it.

This is a display of the head and of first-arrival times only: no amplitudes, no echoes, no
blood signal (those need the 3D scene of Phase 6 step 6).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from neurosim.common.grid import (
    Grid3D,
    ProbeFrame,
    frame_points,
    frame_to_world,
    sample_volume,
)
from neurosim.ct.types import CtVolume
from neurosim.common.palette import (
    GREEN,
    INK,
    MAGNITUDE_COLORS,
    MUTED_INK,
    ORANGE,
    TISSUE_COLORS,
    VIOLET,
)
from neurosim.data.timecourse import task_blocks
from neurosim.data.types import (
    BEAMFORMER_DESCRIPTIONS,
    BEAMFORMER_ROLES,
    BEAMFORMER_TITLES,
    BEAMFORMERS,
    TRUTH,
    TRUTH_DESCRIPTION,
    TRUTH_ROLE,
    TRUTH_TITLE,
)
from neurosim.data.volume import blood_to_noise
from neurosim.fus.backends.eikonal3d import solve_eikonal3d
from neurosim.fus.types import MatrixTransducer
from neurosim.head.ablations import remove_skull
from neurosim.head.plane import sample_frame
from neurosim.head.types import SURFACES, HeadVolume, Tissue, VolumeMedium
from neurosim.data.noise_lab import LabParams
from neurosim.viewer.export import SERIES_COLORS, encode_array, quantize

SCENE3D_TEMPLATE_PATH = Path(__file__).with_name("scene3d.html")
# The eight corners of a cell as offsets from its lowest corner, and its twelve edges.
_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
_EDGES = [
    (a, b)
    for a in range(8)
    for b in range(a + 1, 8)
    if np.abs(_CORNERS[a] - _CORNERS[b]).sum() == 1
]
# Sources solved at once by the eikonal kernel: bounds its output at batch * nodes * 8 bytes
# (64 * 4.5e5 * 8 = 0.23 GB on the default grid of `scripts/export_scene3d.py`).
_EIKONAL_BATCH = 64
_SWEEP_TOLERANCE = 1.0e-6
_MAX_SWEEPS = 400
_M_TO_MM = 1.0e3
_S_TO_US = 1.0e6


def surface_nets(values: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Isosurface `values = level` of a 3D array by naive surface nets (module docstring).

    Args:
        values: samples on a regular grid, shape (n0, n1, n2), at least 2 per axis.
        level: the iso-value; "inside" is `values > level`.

    Returns:
        (vertices, faces): vertex positions in fractional grid indices, float64, shape
        (n_vertices, 3), and triangles as vertex indices, int64, shape (n_faces, 3), wound
        so that their normals (right-hand rule) point from inside to outside.
    """
    values = np.asarray(values, dtype=np.float64)
    inside = values > level
    cell_shape = tuple(n - 1 for n in values.shape)

    def corner(offset: np.ndarray) -> slice:
        return tuple(slice(o, o + n) for o, n in zip(offset, cell_shape))

    corner_values = [values[corner(c)] for c in _CORNERS]
    corner_inside = [inside[corner(c)] for c in _CORNERS]
    total = np.zeros((*cell_shape, 3))
    count = np.zeros(cell_shape)
    for a, b in _EDGES:
        crossed = corner_inside[a] != corner_inside[b]
        if not crossed.any():
            continue
        va, vb = corner_values[a][crossed], corner_values[b][crossed]
        t = (level - va) / (vb - va)
        total[crossed] += _CORNERS[a] + t[:, None] * (_CORNERS[b] - _CORNERS[a])
        count[crossed] += 1
    active = count > 0
    vertex_id = np.full(cell_shape, -1, dtype=np.int64)
    vertex_id[active] = np.arange(int(active.sum()))
    cell_index = np.argwhere(active)
    vertices = cell_index + total[active] / count[active][:, None]

    faces = []
    n = values.shape
    for axis in range(3):
        b, c = [a for a in range(3) if a != axis]
        # Grid edges from node p to p + e_axis with both other indices in [1, n - 2], so
        # that the four cells around the edge exist.
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis], high[axis] = slice(0, n[axis] - 1), slice(1, n[axis])
        for other in (b, c):
            low[other] = high[other] = slice(1, n[other] - 1)
        start_inside, end_inside = inside[tuple(low)], inside[tuple(high)]
        crossed = start_inside != end_inside
        if not crossed.any():
            continue
        p = np.argwhere(crossed)
        p[:, b] += 1
        p[:, c] += 1
        e_b = np.eye(3, dtype=np.int64)[b]
        e_c = np.eye(3, dtype=np.int64)[c]
        quad = [vertex_id[tuple((p - shift).T)] for shift in (0 * e_b, e_b, e_b + e_c, e_c)]
        quad = np.stack(quad, axis=1)
        # Orientation: the quad (p, p - e_b, p - e_b - e_c, p - e_c) winds as (0, e_b,
        # e_b + e_c, e_c), so its normal is e_b x e_c: +axis when (axis, b, c) is cyclic,
        # -axis otherwise. Outward is +axis where the edge leaves the inside, so the quad
        # is reversed exactly where its winding and the outward direction disagree.
        cyclic = (b - axis) % 3 == 1
        leaving = start_inside[crossed]
        flip = ~leaving if cyclic else leaving
        quad[flip] = quad[flip][:, ::-1]
        faces.append(quad[:, [0, 1, 2]])
        faces.append(quad[:, [0, 2, 3]])
    if not faces:
        return vertices, np.zeros((0, 3), dtype=np.int64)
    return vertices, np.concatenate(faces)


def plane_wave_arrival(
    sound_speed: np.ndarray, grid: Grid3D, transducer: MatrixTransducer
) -> np.ndarray:
    """First arrival [s] of a 0-degree plane wave fired by every element at once.

    `T(x) = min over elements of T_e(x)`, with `T_e` from `solve_eikonal3d` on `grid` (the
    probe frame; the elements lie on z = 0, which must be inside the grid).

    Returns float64, shape `grid.shape`.
    """
    slowness = 1.0 / sound_speed.astype(np.float64)
    points = grid.coords()
    sources = transducer.element_positions()
    arrival = np.full(grid.shape, np.inf)
    for start in range(0, sources.shape[0], _EIKONAL_BATCH):
        batch = sources[start : start + _EIKONAL_BATCH]
        field = solve_eikonal3d(slowness, grid, batch, _SWEEP_TOLERANCE, _MAX_SWEEPS)
        for s, source in enumerate(batch):
            distance = np.linalg.norm(points - source, axis=-1)
            time = field.excess_time[s] + field.source_slowness[s] * distance
            np.minimum(arrival, time, out=arrival)
    return arrival


def _encode_mesh(vertices_m: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """A mesh with vertices in the head frame [m], encoded for the page in mm."""
    return {
        "vertices": encode_array((vertices_m * _M_TO_MM).astype(np.float32)),
        "faces": encode_array(faces.astype(np.uint32)),
    }


def _mesh(
    values: np.ndarray, level: float, grid: Grid3D, frame: ProbeFrame | None = None
) -> dict[str, Any]:
    """Isosurface of samples on `grid` (in the probe frame `frame`, or the head frame if
    None), encoded with vertices in the head frame."""
    vertices, faces = surface_nets(values, level)
    positions = np.asarray(grid.origin) + vertices * grid.spacing
    if frame is not None:
        positions = frame_to_world(frame, positions)
    return _encode_mesh(positions, faces)


def element_squares(transducer: MatrixTransducer, frame: ProbeFrame) -> dict[str, Any]:
    """One square of side `element_size` per element on the array face (probe z = 0), as
    two triangles each, encoded with vertices in the head frame."""
    centres = transducer.element_positions()
    half = 0.5 * transducer.element_size
    offsets = np.array([[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0],
                        [-half, half, 0.0]])
    corners = (centres[:, None, :] + offsets[None]).reshape(-1, 3)
    first = 4 * np.arange(centres.shape[0])[:, None]
    faces = (first + np.array([0, 1, 2, 0, 2, 3])).reshape(-1, 3)
    return _encode_mesh(frame_to_world(frame, corners), faces)


# Head surfaces: (key, title, surface in SURFACES, colour, opacity). The inner skull surface
# is the outer surface of the CSF; it is hidden at first, behind the outer surface.
_HEAD_SURFACES = (
    ("scalp", "scalp", "scalp_outer", TISSUE_COLORS[Tissue.SCALP], 0.18),
    ("skull_outer", "skull (outer surface)", "skull_outer", "#e8e2d0", 1.0),
    ("skull_inner", "skull (inner surface)", "skull_inner", "#d8d0bb", 1.0),
    ("brain", "brain", "brain_outer", TISSUE_COLORS[Tissue.GREY], 0.35),
)


def head_surfaces(head: HeadVolume) -> list[dict[str, Any]]:
    """The head's surfaces (module docstring), in the order they are listed on the page."""
    surfaces = [
        {"key": key, "title": title, "color": colour, "opacity": opacity,
         **_mesh(-head.sdf[SURFACES.index(surface)], 0.0, head.grid)}
        for key, title, surface, colour, opacity in _HEAD_SURFACES
    ]
    activation = head.activation.astype(np.float64)
    if activation.max() > 0.0:
        surfaces.append(
            # The top of the magnitude ramp, as activation maps are drawn in 2D.
            {"key": "activation", "title": "activated region", "color": MAGNITUDE_COLORS[-1],
             "opacity": 0.9, **_mesh(activation, 0.5 * float(activation.max()), head.grid)}
        )
    return surfaces


# The slice of `model_slice`: lateral half-width, depth range and pixel size [m], chosen
# to hold the array (25 mm), the skull and the voxel cube of the default 3D run.
_SLICE_HALF_WIDTH = 16.0e-3
_SLICE_DEPTH = 31.0e-3
_SLICE_SPACING = 0.2e-3
# Speeds and blood fractions stored for the page, at 8 bits [m/s] and [-].
_SPEED_RANGE = (1400.0, 3600.0)


def model_slice(
    head: HeadVolume,
    frame: ProbeFrame,
    transducer: MatrixTransducer,
    wave_grid: Grid3D,
    arrival_skull: np.ndarray,
    arrival_clean: np.ndarray,
    ct: CtVolume | None,
) -> dict[str, Any]:
    """One slice of the model for the page: the probe's y = 0 plane (the imaging plane),
    lateral x by depth z, with what the simulator holds there.

    Tissue labels, sound speed, baseline blood volume and the task's activation pattern
    come from the head sampled on the slice (`head.plane.sample_frame`, as every medium of
    the run); the CT numbers from the whole-head CT interpolated there; the first-arrival
    times of the plane wave, through the real head and with the skull removed, from the 3D
    arrival fields on `wave_grid` (NaN outside it). The element centres are those of the
    row nearest y = 0.

    Returns arrays indexed [iz, ix] (depth rows, lateral columns), encoded for the page.
    """
    n_x = int(round(2 * _SLICE_HALF_WIDTH / _SLICE_SPACING)) + 1
    n_z = int(round(_SLICE_DEPTH / _SLICE_SPACING)) + 1
    grid = Grid3D((n_x, 1, n_z), _SLICE_SPACING, (-_SLICE_HALF_WIDTH, 0.0, 0.0))
    sampled = sample_frame(head, frame, grid, getattr(head, "materials", None))
    points = grid.coords()

    def plane(values: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(values[:, 0, :].T)

    arrivals = {}
    for name, arrival in (("skull", arrival_skull), ("clean", arrival_clean)):
        values = sample_volume(arrival, wave_grid, points, order=1, fill=np.nan)
        arrivals[name] = encode_array((plane(values) * _S_TO_US).astype(np.float32))
    elements = transducer.element_positions()
    row = np.abs(elements[:, 1]) == np.abs(elements[:, 1]).min()
    payload = {
        "shape": [n_z, n_x],
        "spacing_mm": _SLICE_SPACING * _M_TO_MM,
        "x0_mm": -_SLICE_HALF_WIDTH * _M_TO_MM,
        "tissues": [tissue.name.lower().replace("_", " ") for tissue in Tissue],
        "tissue_colors": list(TISSUE_COLORS),
        "labels": encode_array(plane(sampled.labels).astype(np.uint8)),
        "sound_speed": quantize(plane(sampled.sound_speed), *_SPEED_RANGE),
        "cbv": quantize(plane(sampled.cbv_baseline), 0.0, float(sampled.cbv_baseline.max())),
        "activation": quantize(plane(sampled.activation), 0.0, 1.0),
        "arrival_us": arrivals,
        "elements_x_mm": sorted({round(float(x) * _M_TO_MM, 4) for x in elements[row, 0]}),
        "element_size_mm": transducer.element_size * _M_TO_MM,
    }
    if ct is not None:
        hu = sample_volume(ct.hu, ct.grid, frame_points(frame, grid), order=1, fill=-1000.0)
        payload["ct_hu"] = quantize(plane(hu), *_CT_DISPLAY_RANGE_HU)
    return payload


def build_scene3d_payload(
    head: HeadVolume,
    medium: VolumeMedium,
    transducer: MatrixTransducer,
    n_wavefronts: int,
    provenance: dict[str, Any],
    ct: CtVolume | None = None,
) -> dict[str, Any]:
    """Everything the 3D page draws, as JSON-ready values; meshes in the head frame [mm].

    head: the head volume (whole head or a box); its surfaces are drawn.
    medium: the head sampled on a probe-frame grid (`sample_frame`) that holds the array
        face (z = 0); the wave is computed on it.
    transducer: the matrix probe, at `medium.frame`.
    n_wavefronts: number of wavefront times, evenly spaced up to the latest arrival on the
        array axis.
    provenance: text shown in the page header.
    ct: the whole-head CT, shown on the model slice (`model_slice`); None leaves it out.
    """
    grid, frame = medium.grid, medium.frame
    with_skull = plane_wave_arrival(medium.sound_speed, grid, transducer)
    clean = remove_skull(medium)
    without_skull = plane_wave_arrival(clean.sound_speed, grid, transducer)
    centre = tuple(n // 2 for n in grid.shape[:2])
    latest = float(min(with_skull[centre].max(), without_skull[centre].max()))
    times = np.linspace(latest / n_wavefronts, latest, n_wavefronts)
    wavefronts = [
        {
            "time_us": float(t * _S_TO_US),
            "skull": _mesh(-with_skull, -float(t), grid, frame),
            "clean": _mesh(-without_skull, -float(t), grid, frame),
        }
        for t in times
    ]
    head_axes = head.grid.axes()
    lower = np.array([a[0] for a in head_axes])
    upper = np.array([a[-1] for a in head_axes])
    return {
        "provenance": provenance,
        "head_box_mm": {"lower": (lower * _M_TO_MM).tolist(), "upper": (upper * _M_TO_MM).tolist()},
        "probe": {
            "origin_mm": [v * _M_TO_MM for v in frame.origin],
            "axes": frame.axes().tolist(),
            "n_elements": [transducer.n_x, transducer.n_y],
        },
        "scene_grid": {"shape": list(grid.shape), "spacing_mm": grid.spacing * _M_TO_MM},
        "head_spacing_mm": head.grid.spacing * _M_TO_MM,
        "elements": element_squares(transducer, frame),
        "surfaces": head_surfaces(head),
        "wavefronts": wavefronts,
        "wave_colors": {"skull": ORANGE, "clean": VIOLET},
        "axis_profile": {
            "depth_mm": (grid.axes()[2] * _M_TO_MM).tolist(),
            "delay_ns": ((with_skull[centre] - without_skull[centre]) * 1.0e9).tolist(),
        },
        "palette": {"ink": INK, "muted_ink": MUTED_INK},
        "model_slice": model_slice(
            head, frame, transducer, grid, with_skull, without_skull, ct
        ),
    }


# Range of CT numbers stored for the page [HU]: air to dense cortical bone, at 8 bits
# (a step of 11.8 HU).
_CT_DISPLAY_RANGE_HU = (-1000.0, 2000.0)


def ct_skull_surface(
    ct_hu: np.ndarray, grid: Grid3D, frame: ProbeFrame | None, bone_threshold_hu: float
) -> dict[str, Any]:
    """The skull as the CT sees it: the isosurface at the bone threshold of CT numbers [HU]
    on `grid` (in the probe frame `frame`, or the head frame if None), for comparison with
    the true skull surfaces."""
    return {
        "key": "ct_skull", "title": "skull from CT (estimate)", "color": GREEN,
        "opacity": 0.5, **_mesh(ct_hu, bone_threshold_hu, grid, frame),
    }


def _quantized_series(values: np.ndarray) -> dict[str, Any]:
    """A series of volumes at 8 bits over [0, its 99.9th percentile] (`viewer.export.quantize`)."""
    return quantize(values, 0.0, float(np.percentile(values, 99.9)))


def imaging_payload(
    frame: ProbeFrame,
    voxels: Grid3D,
    activation: np.ndarray,
    time: np.ndarray,
    label: np.ndarray,
    cbv: np.ndarray,
    power_doppler: dict[str, np.ndarray],
    noise_floor: dict[str, np.ndarray],
    courses: dict[str, np.ndarray],
) -> dict[str, Any]:
    """The fUS image series for the page: voxel centres in the head frame [mm], the voxel
    cube's corners and axes, the activated region, and per series (true CBV, then each
    beamformer's power Doppler in units of its noise floor, `data.volume.blood_to_noise`)
    the volumes at 8 bits, with the
    activated region's time course.

    activation: task response pattern on the voxels in [0, 1], (nx, ny, nz).
    cbv, power_doppler: shape (n_images, *voxels.shape); noise_floor: (n_voxels,) per key.
    """
    centres = frame_to_world(frame, voxels.coords().reshape(-1, 3)) * _M_TO_MM
    lower = np.asarray(voxels.origin) - 0.5 * voxels.spacing
    upper = lower + np.asarray(voxels.shape) * voxels.spacing
    corners = np.array(
        [[(lower, upper)[i][0], (lower, upper)[j][1], (lower, upper)[k][2]]
         for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    )
    series = [{"key": TRUTH, "title": TRUTH_TITLE, "role": TRUTH_ROLE, "color": INK,
               "description": TRUTH_DESCRIPTION, **_quantized_series(cbv)}]
    for key in BEAMFORMERS:
        blood = blood_to_noise(power_doppler[key], noise_floor[key])
        series.append({"key": key, "title": BEAMFORMER_TITLES[key], "color": SERIES_COLORS[key],
                       "role": BEAMFORMER_ROLES[key], "description": BEAMFORMER_DESCRIPTIONS[key],
                       **_quantized_series(np.maximum(blood, 0.0))})
    for entry in series:
        entry["course"] = courses[entry["key"]].tolist()
    return {
        "shape": list(voxels.shape),
        "spacing_mm": voxels.spacing * _M_TO_MM,
        "centres_mm": encode_array(centres.astype(np.float32)),
        # Probe-frame voxel-centre coordinates along x, y and depth [mm], for the axes.
        "axes_mm": [(axis * _M_TO_MM).tolist() for axis in voxels.axes()],
        "cube_corners_mm": (frame_to_world(frame, corners) * _M_TO_MM).tolist(),
        "activation": quantize(activation.astype(np.float32), 0.0, 1.0),
        "time": time.tolist(),
        "label": label.astype(int).tolist(),
        "blocks": task_blocks(time, label),
        "series": series,
    }


def ct_payload(ct_hu: np.ndarray, grid: Grid3D, bone_threshold_hu: float) -> dict[str, Any]:
    """The whole-head CT for the page's slice viewer: CT numbers [HU] on the head grid at 8
    bits over `_CT_DISPLAY_RANGE_HU`, with the grid in the head frame [mm]."""
    return {
        "shape": list(grid.shape),
        "spacing_mm": grid.spacing * _M_TO_MM,
        "origin_mm": [v * _M_TO_MM for v in grid.origin],
        "bone_threshold_hu": bone_threshold_hu,
        **quantize(ct_hu, *_CT_DISPLAY_RANGE_HU),
    }


# Sliders of the noise lab: (setting of `data.noise_lab.LabParams`, label, min, max, step,
# unit). Display ranges: wide enough to explore each effect from off to dominant.
_LAB_SLIDERS = (
    ("snr_offset_db", "electronic SNR change", -20.0, 40.0, 1.0, "dB"),
    ("ensemble_duration_scale", "acquisition time per image (× 0.4 s)", 0.25, 2.5, 0.25, "×"),
    ("frame_rate_scale", "frame rate (× 500 Hz)", 0.25, 5.0, 0.25, "×"),
    ("averaging", "average over images", 1, 20, 1, "images"),
    ("response_strength", "task response strength", 0.0, 0.6, 0.01, "fraction"),
    ("response_delay", "extra response delay", -3.0, 6.0, 0.5, "s"),
    ("block_jitter", "block-to-block variability", 0.0, 1.0, 0.05, "log sd"),
    ("cardiac_amplitude", "heartbeat pulsation", 0.0, 0.1, 0.005, "fraction"),
    ("respiration_amplitude", "breathing pulsation", 0.0, 0.1, 0.005, "fraction"),
    ("spontaneous_amplitude", "spontaneous fluctuations", 0.0, 0.3, 0.01, "fraction"),
    ("spontaneous_time", "their correlation time", 2.0, 40.0, 1.0, "s"),
    ("motion_rms", "head/probe motion", 0.0, 2.0, 0.05, "mm rms"),
    ("motion_time", "motion correlation time", 0.5, 20.0, 0.5, "s"),
)


def noise_lab_payload(
    arrays: dict[str, np.ndarray],
    onsets: tuple[float, ...],
    peak_fractional_change: float,
    ensemble_duration: float,
    voxels: Grid3D,
) -> dict[str, Any] | None:
    """What the page's noise lab needs (`data.noise_lab`), from a run bundle's arrays: the
    basis images of the truth and of every series, their noise floors and independent
    frames, the task design, and the sliders with their defaults and descriptions. None for
    a run saved before the lab existed."""
    if "lab/noise_frames" not in arrays:
        return None
    names = sorted(k.split("/")[2] for k in arrays if k.startswith("lab/truth/"))
    defaults = LabParams()
    docs = {f.name: f.metadata.get("doc", "") for f in dataclasses.fields(LabParams)}
    return {
        "names": names,
        "truth": {n: encode_array(arrays[f"lab/truth/{n}"].astype(np.float32)) for n in names},
        "series": {
            key: {
                "bases": {n: encode_array(arrays[f"lab/{key}/{n}"].astype(np.float32))
                          for n in names},
                "floor": encode_array(arrays[f"noise_floor/{key}"].astype(np.float32)),
                "frames": encode_array(arrays[f"effective_frames/{key}"].astype(np.float32)),
            }
            for key in BEAMFORMERS
        },
        "noise_frames": float(arrays["lab/noise_frames"]),
        "times": arrays["time"].astype(float).tolist(),
        "label": arrays["label"].astype(int).tolist(),
        "response_shape": (arrays["amplitude"] / peak_fractional_change).astype(float).tolist(),
        "onsets": list(onsets),
        "ensemble_duration": ensemble_duration,
        "voxel_mm": voxels.spacing * _M_TO_MM,
        "shape": list(voxels.shape),
        "brain_mask": encode_array(np.asarray(arrays["brain_mask"], dtype=np.uint8)),
        "sliders": [
            {"key": key, "label": label, "min": low, "max": high, "step": step, "unit": unit,
             "default": getattr(defaults, key), "doc": docs[key]}
            for key, label, low, high, step, unit in _LAB_SLIDERS
        ],
        "measurement_noise_doc": docs["measurement_noise"],
        "fixed": {"cardiac_rate": defaults.cardiac_rate,
                  "respiration_rate": defaults.respiration_rate},
    }


def frame_fits(head: HeadVolume, frame: ProbeFrame, grid: Grid3D) -> bool:
    """True if every voxel of a probe-frame grid lies inside the head volume."""
    index = head.grid.world_to_index(frame_points(frame, grid))
    return bool(np.all(index >= -0.5) and np.all(index <= np.asarray(head.grid.shape) - 0.5))


__all__ = [
    "SCENE3D_TEMPLATE_PATH",
    "build_scene3d_payload",
    "ct_payload",
    "ct_skull_surface",
    "imaging_payload",
    "model_slice",
    "noise_lab_payload",
    "element_squares",
    "frame_fits",
    "head_surfaces",
    "plane_wave_arrival",
    "surface_nets",
]
