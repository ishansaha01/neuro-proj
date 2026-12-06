"""Full-wave Green's functions of a 3D medium at given points (ROADMAP D-038; 2D: `fullwave`).

Method, as the 2D backend (`fullwave`, module docstring): one k-Wave simulation per element,
the nodes of the element's footprint on the z = 0 plane driven with one broadband pulse, the
pressure recorded at the grid nodes nearest the requested points and converted to spectra at
exactly the requested frequencies. The ratio to the same simulation in the homogeneous
lossless reference medium,

    B[f, e, p] = P_medium(f, node(p); e) / P_ref(f, node(p); e),

cancels the pulse, the solver's source scaling and time staggering and the directivity of
the discretised element. The Green's function at the exact point is then

    G[f, e, p] = G_ref(f, e, p) * B[f, e, p],

with `G_ref` the free-space element function that the ray model multiplies too
(`fus.greens3d.medium_greens_3d`), so the full-wave and ray-model Green's functions differ in
B alone. Snapping a point to its node (at most half a cell per axis) moves B, which varies
slowly in space, and not `G_ref`, whose phase turns fast.

Reference. The reference medium is translation invariant and a square element is mirror
symmetric in x and y, so the field of any element at node (i, j, k) is the field of one
reference element at depth k and the lateral offsets `fullwave_plan.reference_shifts` along x
and along y. The reference simulation records every needed (x shift, y shift) at every needed
depth; the depths are split over several simulations so that each recording stays within
`KWaveConfig.max_recording_bytes`.

Source normalisation as in 2D: both simulations inject the same mass source, the drive of
every source node multiplied by `c(node) / C_REF`.

The pieces are independent simulations, so that they can run as an array of jobs:
`reference_spectra_3d` (one simulation per depth group) and `element_spectra_3d` (one per
element); `fullwave_greens_3d` combines them. Accuracy limits are the solver's, as in 2D
(`fullwave_plan.phase_error_bound` applies to `FullWavePlan3D` too).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from neurosim.common.constants import C_REF, RHO_WATER
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.config import KWaveConfig
from neurosim.fus.backends.fullwave import check_reference_level, tail_level_db
from neurosim.fus.backends.fullwave_plan import (
    axis_footprints,
    reference_shifts,
    whole_pitch_cells,
)
from neurosim.fus.backends.fullwave_solver import check_absorption_model, pml_sizes, simulate
from neurosim.fus.backends.geometry import checked_frequencies
from neurosim.fus.backends.spectra import gaussian_pulse, spectra_at
from neurosim.fus.greens3d import N_SUB
from neurosim.fus.reference3d import reference_greens_3d
from neurosim.fus.types import MatrixTransducer
from neurosim.head.types import VolumeMedium

# Distance from a grid plane within which the array face counts as on it [cells].
_NODE_TOLERANCE = 1e-6
# Frequencies combined at a time in `fullwave_greens_3d` (bounds its complex128 work arrays at
# this many times n_elements * n_points values). Numerical setting.
_FREQUENCY_CHUNK = 8


@dataclass(frozen=True)
class FullWavePlan3D:
    """Everything the 3D full-wave computation fixes before simulating.

    Attributes:
        grid: the medium grid (nx, ny, nz); its z = 0 plane is the array face.
        footprints_x, footprints_y: grid nodes driven by each element along x and y, shape
            (n_elements, n_footprint) each; the element drives their outer product at z = 0.
        nodes: grid node used for every requested point, int, shape (n_points, 3).
        snap_distance: largest distance between a point and its node [m].
        dt: time step [s].
        n_steps: number of time steps.
        pulse: drive pulse samples, shape (n_pulse,).
        pml: absorbing-layer thickness of the medium simulations along (x, y, z) [points].
        shifts: sorted distinct lateral shifts of the reference field, shape (n_shifts,).
        depths: sorted distinct depth nodes of the points, shape (n_depths,).
        depth_groups: indices into `depths` recorded by each reference simulation.
        reference_shape: grid of the reference simulations (nx, ny, nz).
        reference_pml: its absorbing-layer thickness [points].
        reference_first: x and y node of the reference element's first footprint node.
        top_frequency: highest frequency [Hz].
        points_per_wavelength: grid points per shortest wavelength [dimensionless].
        longest_path: largest element-to-point distance [m].
        medium_speed_range: (lowest, highest) sound speed of the medium [m/s].
    """

    grid: Grid3D
    footprints_x: np.ndarray
    footprints_y: np.ndarray
    nodes: np.ndarray
    snap_distance: float
    dt: float
    n_steps: int
    pulse: np.ndarray
    pml: tuple[int, int, int]
    shifts: np.ndarray
    depths: np.ndarray
    depth_groups: tuple[tuple[int, ...], ...]
    reference_shape: tuple[int, int, int]
    reference_pml: tuple[int, int, int]
    reference_first: int
    top_frequency: float
    points_per_wavelength: float
    longest_path: float
    medium_speed_range: tuple[float, float]

    @property
    def padded_points(self) -> int:
        """Grid points of one medium simulation, absorbing layer included."""
        return math.prod(n + 2 * p for n, p in zip(self.grid.shape, self.pml))

    @property
    def reference_padded_points(self) -> int:
        """Grid points of one reference simulation, absorbing layer included."""
        return math.prod(n + 2 * p for n, p in zip(self.reference_shape, self.reference_pml))


def _depth_groups(n_per_depth: int, n_depths: int, bytes_per_point: int, budget: int):
    """Split the reference depths into simulations whose recordings fit the memory budget."""
    per_depth = n_per_depth * bytes_per_point
    if per_depth > budget:
        raise ValueError(
            f"one reference depth needs {per_depth} bytes of recording, more than "
            f"kwave.max_recording_bytes = {budget}"
        )
    size = budget // per_depth
    return tuple(tuple(range(start, min(start + size, n_depths)))
                 for start in range(0, n_depths, size))


def build_plan_3d(
    medium: VolumeMedium,
    transducer: MatrixTransducer,
    points: np.ndarray,
    freqs: np.ndarray,
    cfg: KWaveConfig,
) -> FullWavePlan3D:
    """Validate the inputs and fix the discretisation of a 3D full-wave computation.

    Args:
        medium: the medium on a grid whose z = 0 plane is the array face; the element
            pitch must be a whole number of cells and the element centres on nodes or
            half-way between them.
        transducer: the matrix array.
        points: where the Green's functions are wanted [m], shape (n_points, 3), z > 0.
        freqs: frequencies [Hz], shape (nf,), ascending.
        cfg: backend settings.

    Raises:
        ValueError: for a grid too coarse for the top frequency, an array or points that do
            not fit the grid, two points on one node, an absorption model the solver cannot
            run, or a recording over the memory budget.
    """
    freqs = checked_frequencies(freqs)
    check_absorption_model(medium.attenuation, medium.alpha_power, cfg)
    grid = medium.grid
    spacing = grid.spacing
    origin = np.asarray(grid.origin, dtype=np.float64)
    face = -origin[2] / spacing
    if abs(face) > _NODE_TOLERANCE:
        raise ValueError(f"the array face z = 0 must be the first grid plane; it is at {face:.6g}")

    speed_range = (float(medium.sound_speed.min()), float(medium.sound_speed.max()))
    slowest, fastest = min(speed_range[0], C_REF), max(speed_range[1], C_REF)
    points_per_wavelength = float(slowest / (freqs[-1] * spacing))
    if points_per_wavelength < cfg.min_points_per_wavelength:
        raise ValueError(
            f"the grid ({spacing:.3g} m) gives {points_per_wavelength:.2f} points per wavelength "
            f"at {freqs[-1]:.3g} Hz and {slowest:.0f} m/s; kwave.min_points_per_wavelength = "
            f"{cfg.min_points_per_wavelength}"
        )

    whole_pitch_cells(transducer.pitch, spacing)
    centres = transducer.element_positions()
    half_width = 0.5 * transducer.element_size / spacing
    footprints_x = axis_footprints((centres[:, 0] - origin[0]) / spacing, half_width)
    footprints_y = axis_footprints((centres[:, 1] - origin[1]) / spacing, half_width)
    for axis, footprints in enumerate((footprints_x, footprints_y)):
        if footprints.min() < 0 or footprints.max() >= grid.shape[axis]:
            raise ValueError("an element footprint falls outside the medium grid")

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    exact = (points - origin) / spacing
    nodes = np.rint(exact).astype(np.int64)
    if np.any(nodes < 0) or np.any(nodes >= np.asarray(grid.shape)) or nodes[:, 2].min() < 1:
        raise ValueError("every point must snap to a grid node in front of the array face")
    if np.unique(np.ravel_multi_index(nodes.T, grid.shape)).size != nodes.shape[0]:
        raise ValueError("two points snap to the same grid node: the points are too close")
    snap = float(spacing * np.linalg.norm(exact - nodes, axis=1).max())

    dt = cfg.cfl * spacing / fastest
    pulse = gaussian_pulse(freqs, dt, cfg.pulse_edge_level_db, cfg.pulse_max_cycles)
    longest_path = float(np.linalg.norm(points[None, :, :] - centres[:, None, :], axis=-1).max())
    n_steps = math.ceil((pulse.size * dt + longest_path / slowest + cfg.reverberation_tail) / dt)

    shifts = np.unique(np.concatenate([
        reference_shifts(nodes[:, 0], footprint) for footprint in footprints_x
    ] + [reference_shifts(nodes[:, 1], footprint) for footprint in footprints_y]))
    depths = np.unique(nodes[:, 2])
    bytes_per_point = n_steps * np.dtype(cfg.dtype).itemsize
    if nodes.shape[0] * bytes_per_point > cfg.max_recording_bytes:
        raise ValueError(
            f"one medium simulation records {nodes.shape[0]} points x {n_steps} steps, more "
            f"than kwave.max_recording_bytes = {cfg.max_recording_bytes}"
        )
    n_footprint = footprints_x.shape[1]
    lateral = 2 * cfg.reference_margin + max(int(shifts.max()), n_footprint - 1) + 1
    smallest_axis = 2 * cfg.pml_size + 1  # k-Wave needs every axis longer than twice the layer
    reference_shape = (
        max(lateral, smallest_axis),
        max(lateral, smallest_axis),
        max(int(depths.max()) + 1 + cfg.reference_margin, smallest_axis),
    )
    return FullWavePlan3D(
        grid=grid,
        footprints_x=footprints_x,
        footprints_y=footprints_y,
        nodes=nodes,
        snap_distance=snap,
        dt=dt,
        n_steps=n_steps,
        pulse=pulse,
        pml=pml_sizes(grid.shape, cfg),
        shifts=shifts,
        depths=depths,
        depth_groups=_depth_groups(shifts.size**2, depths.size, bytes_per_point,
                                   cfg.max_recording_bytes),
        reference_shape=reference_shape,
        reference_pml=pml_sizes(reference_shape, cfg),
        reference_first=cfg.reference_margin,
        top_frequency=float(freqs[-1]),
        points_per_wavelength=points_per_wavelength,
        longest_path=longest_path,
        medium_speed_range=speed_range,
    )


def _in_mask_order(nodes: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Position of every node's row in a recording whose rows are in C order of the mask."""
    flat = np.ravel_multi_index(nodes.T, shape)
    return np.argsort(np.argsort(flat))


def element_spectra_3d(
    medium: VolumeMedium, plan: FullWavePlan3D, element: int, freqs: np.ndarray, cfg: KWaveConfig
) -> tuple[np.ndarray, float]:
    """Simulate one transmitting element in the medium.

    Args:
        medium: the medium of `plan`.
        plan: from `build_plan_3d`.
        element: element index (x fastest, as `MatrixTransducer`).
        freqs: frequencies [Hz], shape (nf,).
        cfg: backend settings.

    Returns:
        pressure spectra at the points' nodes, complex128, shape (nf, n_points), in units of
        the source amplitude times seconds; and the tail level of the recording [dB].
    """
    footprint = np.ix_(plan.footprints_x[element], plan.footprints_y[element], [0])
    source_mask = np.zeros(plan.grid.shape, dtype=bool)
    source_mask[footprint] = True
    # The same mass source as in the reference run (module docstring); rows in C order.
    drive = plan.pulse[None, :] * (medium.sound_speed[footprint].ravel() / C_REF)[:, None]
    sensor_mask = np.zeros(plan.grid.shape, dtype=bool)
    sensor_mask[tuple(plan.nodes.T)] = True
    recording = simulate(
        sound_speed=medium.sound_speed,
        density=medium.density,
        attenuation=medium.attenuation,
        alpha_power=float(medium.alpha_power),
        spacing=plan.grid.spacing,
        dt=plan.dt,
        n_steps=plan.n_steps,
        source_mask=source_mask,
        source_signals=drive,
        sensor_mask=sensor_mask,
        pml=plan.pml,
        cfg=cfg,
    )
    recording = np.asarray(recording, dtype=np.float64)
    spectra = spectra_at(recording, plan.dt, np.asarray(freqs, dtype=np.float64))
    return spectra[:, _in_mask_order(plan.nodes, plan.grid.shape)], tail_level_db(recording)


def reference_spectra_3d(
    plan: FullWavePlan3D, freqs: np.ndarray, alpha_power: float, cfg: KWaveConfig
) -> np.ndarray:
    """Simulate the reference element in the homogeneous lossless reference medium.

    Args:
        plan: from `build_plan_3d`.
        freqs: frequencies [Hz], shape (nf,).
        alpha_power: the medium's power-law exponent (unused by a lossless run; passed
            through for the solver's checks).
        cfg: backend settings.

    Returns:
        pressure spectra at x shift, y shift and depth, complex128, shape
        (nf, n_shifts, n_shifts, n_depths) (`plan.shifts`, `plan.depths`).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    shape = plan.reference_shape
    first = plan.reference_first
    n_footprint = plan.footprints_x.shape[1]
    footprint = np.arange(first, first + n_footprint)
    source_mask = np.zeros(shape, dtype=bool)
    source_mask[np.ix_(footprint, footprint, [0])] = True
    # The pressure field of a mass source in a homogeneous medium does not depend on the
    # density, so any value serves; water is used.
    homogeneous = {
        "sound_speed": np.full(shape, C_REF),
        "density": np.full(shape, RHO_WATER),
        "attenuation": np.zeros(shape),
    }
    lateral = first + plan.shifts
    out = np.empty((freqs.size, plan.shifts.size, plan.shifts.size, plan.depths.size),
                   dtype=np.complex128)
    for group in plan.depth_groups:
        sensor_mask = np.zeros(shape, dtype=bool)
        sensor_mask[np.ix_(lateral, lateral, plan.depths[list(group)])] = True
        recording = simulate(
            **homogeneous,
            alpha_power=alpha_power,
            spacing=plan.grid.spacing,
            dt=plan.dt,
            n_steps=plan.n_steps,
            source_mask=source_mask,
            source_signals=np.full((n_footprint**2, 1), 1.0) * plan.pulse[None, :],
            sensor_mask=sensor_mask,
            pml=plan.reference_pml,
            cfg=cfg,
        )
        spectra = spectra_at(np.asarray(recording, dtype=np.float64), plan.dt, freqs)
        # The mask is an outer product, so C order is (x shift, y shift, depth).
        out[..., list(group)] = spectra.reshape(freqs.size, plan.shifts.size,
                                                plan.shifts.size, len(group))
    return out


def fullwave_greens_3d(
    plan: FullWavePlan3D,
    transducer: MatrixTransducer,
    points: np.ndarray,
    freqs: np.ndarray,
    medium_spectra: np.ndarray,
    reference: np.ndarray,
    cfg: KWaveConfig,
    elements: np.ndarray | None = None,
) -> np.ndarray:
    """Full-wave Green's functions from elements to every point (module docstring).

    Args:
        plan: from `build_plan_3d` with these points and frequencies.
        transducer: the array of the plan.
        points: the plan's points [m], shape (n_points, 3).
        freqs: frequencies [Hz], shape (nf,), uniformly spaced.
        medium_spectra: `element_spectra_3d` of the elements, shape (nf, n_used, n_points).
        reference: `reference_spectra_3d`, shape (nf, n_shifts, n_shifts, n_depths).
        cfg: backend settings (`min_reference_level_db`).
        elements: indices of the elements in `medium_spectra`, shape (n_used,); None = all.

    Returns:
        complex64, shape (nf, n_used, n_points) [1/m, 3D Green's function].
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    used = np.arange(transducer.n_elements) if elements is None else np.asarray(elements)
    shift_x = np.stack([reference_shifts(plan.nodes[:, 0], footprint)
                        for footprint in plan.footprints_x[used]])
    shift_y = np.stack([reference_shifts(plan.nodes[:, 1], footprint)
                        for footprint in plan.footprints_y[used]])
    at_x = np.searchsorted(plan.shifts, shift_x)
    at_y = np.searchsorted(plan.shifts, shift_y)
    at_depth = np.broadcast_to(np.searchsorted(plan.depths, plan.nodes[:, 2]), at_x.shape)
    greens = np.empty((freqs.size, used.size, points.shape[0]), dtype=np.complex64)
    for start in range(0, freqs.size, _FREQUENCY_CHUNK):
        chunk = slice(start, min(start + _FREQUENCY_CHUNK, freqs.size))
        denominator = reference[chunk][:, at_x, at_y, at_depth]
        check_reference_level(denominator, freqs[chunk], cfg)
        free_space = reference_greens_3d(transducer, points, freqs[chunk], C_REF, N_SUB)[:, used]
        greens[chunk] = free_space * medium_spectra[chunk] / denominator
    return greens


__all__ = [
    "FullWavePlan3D",
    "build_plan_3d",
    "element_spectra_3d",
    "fullwave_greens_3d",
    "reference_spectra_3d",
]
