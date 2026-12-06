"""Bent-ray backend in 3D: refracted first arrivals and their ray parameters (ROADMAP D-024).

The 3D counterpart of `bent_ray.py`. For the first-arrival ray from an element centre to a
field point, with L the straight-line distance between them,

    B = W * S * T * exp(-A(f)) * exp(+i w (tau - L / c_ref))

    tau  = integral ds / c(s)  along the refracted ray           travel time [s]
    A(f) = integral alpha(s, f) ds  along the refracted ray      absorption [Np]
    T    = product over interfaces of 2 sqrt(Y1 Y2) / (Y1 + Y2),  Y = rho c / cos(theta)
    S    = sqrt( rho_r c_r c_e L^2 / (rho_e  K  M) )
    K    = cos(theta_e) cos(theta_r) * integral c ds / cos(theta)^2
    M    = integral c ds
    W    = smoothstep( (90 deg - theta_max) / taper )

B is relative to the 3D reference Green's function `exp(i k r) / (4 pi r)`
(`fus.reference3d`), and the bank stores only the three frequency-independent values
`tau - L / c_ref`, `W S T` and `integral alpha0 ds` per element and ROI node (`RayBank`).

The ray. The eikonal equation is solved on the medium grid for a batch of elements
(`eikonal3d.py`), and every ray is traced back from its field point along `-grad T` with
the method, constants and integrands of the 2D tracer (`bent_ray_paths.py`): midpoint steps
of `BentRayConfig.step_fraction` cells, `grad T = grad T0 + grad u` with `grad u` from central
differences interpolated trilinearly, capture and forced closure near the source, trilinear
slowness and alpha0, nearest-neighbour sound speed, density and layer normal, the
three-sample median of sound speed and density, and the interface coefficient with the
smaller of the two lagged tangential slownesses (`flux_transmission_squared`, the same
compiled function). The layer normal is the principal axis of the 3D structure tensor
(`layer_normals`), and the angle between ray and layers is `cos(theta) = |g . n|`.

Spreading. The amplitude of a point source seen through a ray tube in locally plane-parallel
layers. For take-off solid angle `dOmega` at the element the tube has, at the field point,
the cross-section

    dS / dOmega = (K / c_e) (M / c_e),

the product of the in-plane factor `K / c_e` (the J of the 2D model: `dX / dtheta_e` times
the end cosines, with `X(p) = sum d_i tan(theta_i)` and `sin(theta_i) = p c_i`) and the
out-of-plane factor `X / sin(theta_e) = M / c_e` (the tube's width across the plane of
incidence per unit azimuth). Conservation of the energy flux `|A|^2 dS / (rho c)` along the
tube from the mass source of the package docstring, where `|G| = 1 / (4 pi r)` near the
element, gives `|B|^2 = T^2 (rho_r c_r / (rho_e c_e)) L^2 / (dS / dOmega)`, which is S^2 T^2
above. In a homogeneous medium `K = M = c L` and S = 1 at any sound speed, as the 3D
Green's function requires; at normal incidence `K = M`, the paraxial spreading of a point
source in layers (Cerveny 2001, Seismic Ray Theory, sec. 4.10).

The spreading of ROADMAP D-024 was the transport equation along the ray with the
Laplacian of the grid travel time. It is not used (decision D-026): the error of the
first-order eikonal solution has a kink along rays that follow a grid axis or diagonal,
which includes every ray straight below an element, and its Laplacian there is wrong by
an amount that does not shrink with the grid spacing (13 % below a 6.5 mm slab at 0.5, 0.25
and 0.125 mm, which gives about 1 dB of amplitude).

Approximations: those of `bent_ray.py`. Geometric optics of the first arrival only; the
spreading and the interface angles assume plane-parallel layers along each ray, so focusing
and defocusing by the curvature of the skull are not modelled; no multiple reflections, no
shear waves, point-like elements. Checks: E-FUS-029 (homogeneous media), E-FUS-030 (a flat
slab, against the layered point-source amplitude), E-FUS-036 (travel time below a tilted
slab).

Implementation: numba kernels (ROADMAP D-025), parallel over field points; every ray is
traced independently, so the results do not depend on the thread count.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numba import njit, prange

from neurosim.common.config import to_dict
from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D, sample_volume
from neurosim.fus.backends.bent_ray import grazing_window
from neurosim.fus.backends.bent_ray_paths import (
    _ANGLE_LAG_CELLS,
    _CAPTURE_CELLS,
    _PATH_LENGTH_MARGIN,
    _TINY,
    flux_transmission_squared,
    layer_normals,
)
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.eikonal3d import EikonalField3D, solve_eikonal3d
from neurosim.fus.backends.geometry import check_medium, check_volume_geometry, inside_volume
from neurosim.fus.types import MatrixTransducer, RayBank
from neurosim.head.types import VolumeMedium

SOLVER = "factored first-order eikonal, plane sweeps; rays traced along -grad T (numba)"
# Working memory per grid node and source of one batch [bytes]: the solver's field of the
# source and its copy into the batch array.
_BYTES_PER_NODE_SOURCE = 16
# Columns of `VolumeMaps.pixels`: sound speed, density, the three components of the normal.
_PIXEL_COLUMNS = 5


@dataclass(frozen=True)
class VolumeMaps:
    """What the 3D ray integrals read from a volume medium.

    Attributes:
        grid: the medium grid.
        integrands: slowness [s/m] and alpha0 [dB/(cm MHz^y)] at the nodes, float64,
            shape (nx, ny, nz, 2); read with trilinear interpolation.
        pixels: per voxel (flat C order): sound speed [m/s], density [kg/m^3] and the
            (x, y, z) components of the unit layer normal (zero where it has none),
            float64, shape (nx * ny * nz, 5); read with nearest-neighbour lookup.
        max_sound_speed: highest sound speed of the medium [m/s].
    """

    grid: Grid3D
    integrands: np.ndarray
    pixels: np.ndarray
    max_sound_speed: float


def volume_maps(medium: VolumeMedium, layer_normal_scale: float) -> VolumeMaps:
    """Prepare the lookup tables of a volume medium.

    Args:
        medium: the medium; sound_speed [m/s], density [kg/m^3], attenuation
            [dB/(cm MHz^y)] of shape (nx, ny, nz).
        layer_normal_scale: integration scale of the layer normals [m].
    """
    check_medium(medium)
    speed = medium.sound_speed.astype(np.float64)
    slowness = 1.0 / speed
    normals = layer_normals(slowness, medium.grid.spacing, layer_normal_scale)
    pixels = np.concatenate(
        (speed[..., None], medium.density.astype(np.float64)[..., None], normals), axis=-1
    ).reshape(-1, _PIXEL_COLUMNS)
    integrands = np.stack((slowness, medium.attenuation.astype(np.float64)), axis=-1)
    return VolumeMaps(medium.grid, integrands, pixels, float(speed.max()))


@dataclass(frozen=True)
class BentRayIntegrals3D:
    """Frequency-independent quantities of every source-to-point refracted ray in 3D.

    Every array has shape (n_sources, n_points), float64 unless stated.

    Attributes:
        path_length: straight-line distance L [m].
        travel_time: integral of ds / c along the refracted ray [s].
        eikonal_time: first-arrival time read from the eikonal grid [s] (first order; a
            check on `travel_time`).
        alpha0_path: integral of alpha0 ds [dB/(cm MHz^y) * m].
        transmission: interface transmission T with the angle of incidence [dimensionless].
        spreading: point-source spreading S (module docstring) [dimensionless].
        window: grazing window W [dimensionless, 0 to 1].
        forced: True where a ray had to be closed with a straight segment (bool).
        n_sweeps: plane sweeps of the eikonal solver, the largest over the sources.
    """

    path_length: np.ndarray
    travel_time: np.ndarray
    eikonal_time: np.ndarray
    alpha0_path: np.ndarray
    transmission: np.ndarray
    spreading: np.ndarray
    window: np.ndarray
    forced: np.ndarray
    n_sweeps: int

    @property
    def amplitude(self) -> np.ndarray:
        """W S T [dimensionless], shape (n_sources, n_points)."""
        return self.window * self.spreading * self.transmission


@njit(inline="always")
def _cell(position, origin, spacing, n):  # pragma: no cover - compiled
    """Lower node index and weight of the trilinear cell along one axis (clipped)."""
    index = min(max((position - origin) / spacing, 0.0), n - 1.0)
    lower = min(int(index), n - 2)
    return lower, index - lower


@njit(inline="always")
def _node_gradient(u, i, j, k, axis, spacing):  # pragma: no cover - compiled
    """Derivative of u along `axis` at a node: central inside, one-sided at the edges (as
    `numpy.gradient`)."""
    n = u.shape[axis]
    index = (i, j, k)[axis]
    lower = max(index - 1, 0)
    upper = min(index + 1, n - 1)
    if axis == 0:
        return (u[upper, j, k] - u[lower, j, k]) / ((upper - lower) * spacing)
    if axis == 1:
        return (u[i, upper, k] - u[i, lower, k]) / ((upper - lower) * spacing)
    return (u[i, j, upper] - u[i, j, lower]) / ((upper - lower) * spacing)


@njit
def _read(u, source, source_slowness, integrands, origin, spacing, x, y, z,
          out_direction, out_integrands):  # pragma: no cover - compiled
    """At point (x, y, z): the unit vector along grad T (into `out_direction`), the
    trilinear slowness and alpha0 (into `out_integrands`), and the flat index of the
    nearest voxel (returned)."""
    nx, ny, nz = u.shape
    i0, wx = _cell(x, origin[0], spacing, nx)
    j0, wy = _cell(y, origin[1], spacing, ny)
    k0, wz = _cell(z, origin[2], spacing, nz)
    gx = 0.0
    gy = 0.0
    gz = 0.0
    slowness = 0.0
    alpha0 = 0.0
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                weight = ((wx if di else 1.0 - wx) * (wy if dj else 1.0 - wy)
                          * (wz if dk else 1.0 - wz))
                i, j, k = i0 + di, j0 + dj, k0 + dk
                gx += weight * _node_gradient(u, i, j, k, 0, spacing)
                gy += weight * _node_gradient(u, i, j, k, 1, spacing)
                gz += weight * _node_gradient(u, i, j, k, 2, spacing)
                slowness += weight * integrands[i, j, k, 0]
                alpha0 += weight * integrands[i, j, k, 1]
    dx = x - source[0]
    dy = y - source[1]
    dz = z - source[2]
    distance = max(math.sqrt(dx * dx + dy * dy + dz * dz), _TINY)
    gx += source_slowness * dx / distance
    gy += source_slowness * dy / distance
    gz += source_slowness * dz / distance
    norm = max(math.sqrt(gx * gx + gy * gy + gz * gz), _TINY)
    out_direction[0] = gx / norm
    out_direction[1] = gy / norm
    out_direction[2] = gz / norm
    out_integrands[0] = slowness
    out_integrands[1] = alpha0
    i = min(max(int(math.floor((x - origin[0]) / spacing + 0.5)), 0), nx - 1)
    j = min(max(int(math.floor((y - origin[1]) / spacing + 0.5)), 0), ny - 1)
    k = min(max(int(math.floor((z - origin[2]) / spacing + 0.5)), 0), nz - 1)
    return (i * ny + j) * nz + k


@njit(inline="always")
def _median3(first, second, third):  # pragma: no cover - compiled
    """Median of three numbers."""
    return max(min(first, second), min(max(first, second), third))


@njit(inline="always")
def _advance(u, source, source_slowness, integrands, origin, spacing, lowest, highest, step,
             capture, steps_left, forced, position, direction, lead, midpoint,
             values):  # pragma: no cover - compiled
    """One midpoint step of a ray from `position` back towards `source`, in place.

    On entry `direction` is the unit vector along grad T at `position`. Reads grad T, the
    slowness and alpha0 at the step's midpoint (into `midpoint`, `direction`, `values`),
    moves `position` against `direction`, and returns the step length [m], the flat index
    of the voxel nearest the midpoint, whether the ray is now closed by force, and whether
    it was already parked on the source. Within `capture` of the source, or once
    `steps_left` has run out, the ray heads straight for the source (`lead`)."""
    ox = position[0] - source[0]
    oy = position[1] - source[1]
    oz = position[2] - source[2]
    distance = math.sqrt(ox * ox + oy * oy + oz * oz)
    if steps_left <= 0 and distance > capture:
        forced = True
    homing = distance <= capture or forced
    parked = distance == 0.0
    length = min(step, distance) if homing else step
    if homing and not parked:
        lead[0], lead[1], lead[2] = ox / distance, oy / distance, oz / distance
    else:
        lead[0], lead[1], lead[2] = direction[0], direction[1], direction[2]
    for axis in range(3):
        midpoint[axis] = min(max(position[axis] - 0.5 * length * lead[axis], lowest[axis]),
                             highest[axis])
    nearest = _read(u, source, source_slowness, integrands, origin, spacing,
                    midpoint[0], midpoint[1], midpoint[2], direction, values)
    if homing:
        direction[0], direction[1], direction[2] = lead[0], lead[1], lead[2]
    if homing and distance <= step:
        position[0], position[1], position[2] = source[0], source[1], source[2]
    else:
        for axis in range(3):
            position[axis] = min(max(position[axis] - length * direction[axis],
                                     lowest[axis]), highest[axis])
    return length, nearest, forced, parked


@njit
def _trace_one(u, source, source_slowness, integrands, pixels, origin, spacing, lowest,
               highest, point, grid_time, max_speed, step, capture, lag, contrast,
               speed_history, density_history, tangential_history, out):  # pragma: no cover
    """Trace one ray from `point` back to `source` and write its integrals into `out`:
    travel time, alpha0 path, T^2, K, M, end cosines, smallest cosine, forced (0 or 1)."""
    ring = speed_history.shape[0]
    direction = np.empty(3)
    lead = np.empty(3)
    values = np.empty(2)
    px, py, pz = point[0], point[1], point[2]
    nearest = _read(u, source, source_slowness, integrands, origin, spacing,
                    px, py, pz, direction, values)
    speed_last = pixels[nearest, 0]
    density_last = pixels[nearest, 1]
    speed_before, density_before = speed_last, density_last
    # Slowness along the layers at the field point, where its voxel has a normal.
    cx = direction[1] * pixels[nearest, 4] - direction[2] * pixels[nearest, 3]
    cy = direction[2] * pixels[nearest, 2] - direction[0] * pixels[nearest, 4]
    cz = direction[0] * pixels[nearest, 3] - direction[1] * pixels[nearest, 2]
    start_tangential = math.sqrt(cx * cx + cy * cy + cz * cz) / speed_last
    for m in range(ring):
        speed_history[m] = speed_last
        density_history[m] = density_last
        tangential_history[m] = start_tangential
    normal = np.zeros(3)
    has_normal = False
    travel_time = 0.0
    alpha0_path = 0.0
    speed_path = 0.0
    spread_path = 0.0
    pending_path = 0.0
    cosine_at_point = 1.0
    cosine_last = 1.0
    min_cosine = 1.0
    transmission_squared = 1.0
    forced = False
    steps_left = math.ceil(_PATH_LENGTH_MARGIN * max_speed * grid_time / step)
    parked_steps = 0
    sample = 0
    position = np.array((px, py, pz))
    midpoint = np.empty(3)
    while parked_steps < lag + 2:
        length, nearest, forced, parked = _advance(
            u, source, source_slowness, integrands, origin, spacing, lowest, highest, step,
            capture, steps_left, forced, position, direction, lead, midpoint, values)

        # Accumulate this sample (bent_ray_paths._accumulate_sample, one ray).
        speed = pixels[nearest, 0]
        density = pixels[nearest, 1]
        own_normal = (pixels[nearest, 2] != 0.0 or pixels[nearest, 3] != 0.0
                      or pixels[nearest, 4] != 0.0)
        if own_normal:
            normal[0], normal[1], normal[2] = (pixels[nearest, 2], pixels[nearest, 3],
                                               pixels[nearest, 4])
        cx = direction[1] * normal[2] - direction[2] * normal[1]
        cy = direction[2] * normal[0] - direction[0] * normal[2]
        cz = direction[0] * normal[1] - direction[1] * normal[0]
        sine = math.sqrt(cx * cx + cy * cy + cz * cz)
        cosine_squared = max(1.0 - sine * sine, 0.0)
        cosine = math.sqrt(cosine_squared)
        travel_time += length * values[0]
        alpha0_path += length * values[1]
        speed_path += length * speed
        first = own_normal and not has_normal
        has_normal = has_normal or own_normal
        weight = 1.0 / max(cosine_squared, _TINY)
        if first:
            spread_path += pending_path * weight
            cosine_at_point = cosine
        if has_normal:
            pending_path = 0.0
            spread_path += length * speed * weight
        else:
            pending_path += length * speed
        cosine_last = cosine
        min_cosine = min(min_cosine, cosine)

        tangential_history[sample % ring] = sine / speed
        speed_history[(sample - 1) % ring] = _median3(speed_before, speed_last, speed)
        density_history[(sample - 1) % ring] = _median3(density_before, density_last, density)
        speed_before, density_before = speed_last, density_last
        speed_last, density_last = speed, density
        second = sample - 1 - lag
        tangential = min(tangential_history[(second - 1 - lag) % ring],
                         tangential_history[(second + lag) % ring])
        transmission_squared *= flux_transmission_squared(
            speed_history[(second - 1) % ring], speed_history[second % ring],
            density_history[(second - 1) % ring], density_history[second % ring],
            tangential, contrast)

        sample += 1
        steps_left -= 1
        if parked:
            parked_steps += 1
    out[0] = travel_time
    out[1] = alpha0_path
    out[2] = transmission_squared
    out[3] = cosine_at_point * cosine_last * (spread_path + pending_path)
    out[4] = speed_path
    out[5] = min_cosine
    out[6] = 1.0 if forced else 0.0


@njit(parallel=True, cache=True)
def _trace_batch(excess, sources, source_slowness, integrands, pixels, origin, spacing,
                 lowest, highest, points, grid_time, max_speed, step, capture, lag,
                 contrast):  # pragma: no cover - compiled
    """`_trace_one` for every (source, point) pair, in parallel over points; returns the
    seven integrals, shape (7, n_sources, n_points)."""
    n_sources = sources.shape[0]
    n_points = points.shape[0]
    ring = 2 * lag + 3
    out = np.empty((7, n_sources, n_points))
    for p in prange(n_points):
        speed_history = np.empty(ring)
        density_history = np.empty(ring)
        tangential_history = np.empty(ring)
        values = np.empty(7)
        for s in range(n_sources):
            _trace_one(excess[s], sources[s], source_slowness[s], integrands, pixels, origin,
                       spacing, lowest, highest, points[p], grid_time[s, p], max_speed,
                       step, capture, lag, contrast, speed_history, density_history,
                       tangential_history, values)
            for q in range(7):
                out[q, s, p] = values[q]
    return out


def _nearest(values: np.ndarray, grid: Grid3D, xyz: np.ndarray) -> np.ndarray:
    """Value of the voxel nearest to each point (x, y, z) [m]; float64, shape (n,)."""
    return sample_volume(values, grid, xyz, order=0).astype(np.float64)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """`numerator / denominator`, 0 where the denominator is not positive."""
    return np.divide(
        numerator, denominator, out=np.zeros(denominator.shape), where=denominator > 0.0
    )


def grid_bounds(grid: Grid3D) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest node positions (x, y, z) [m] of the grid, the box rays stay in."""
    lowest = np.asarray(grid.origin, dtype=np.float64)
    return lowest, lowest + grid.spacing * (np.asarray(grid.shape) - 1)


def ray_steps(grid: Grid3D, cfg: BentRayConfig) -> tuple[float, float, int]:
    """The ray step [m], the capture distance around the source [m] and the interface lag
    [steps] of the tracer on this grid."""
    step = cfg.step_fraction * grid.spacing
    return step, _CAPTURE_CELLS * grid.spacing, math.ceil(_ANGLE_LAG_CELLS * grid.spacing / step)


def batch_size(grid: Grid3D, n_sources: int, cfg: BentRayConfig) -> int:
    """Sources solved together within `cfg.max_batch_bytes` (at least one)."""
    per_source = _BYTES_PER_NODE_SOURCE * grid.n_voxels
    return int(np.clip(cfg.max_batch_bytes // per_source, 1, n_sources))


def trace_bent_rays3d(
    medium: VolumeMedium,
    maps: VolumeMaps,
    sources: np.ndarray,
    points: np.ndarray,
    cfg: BentRayConfig,
    keep_field: Callable[[EikonalField3D], None] | None = None,
) -> BentRayIntegrals3D:
    """Find the refracted ray from every source to every point, in one eikonal batch.

    Args:
        medium: the volume medium the maps were made from (density and sound speed at the
            end points).
        maps: lookup tables of the medium (`volume_maps`).
        sources: source (element centre) positions (x, y, z) [m], shape (n_sources, 3).
        points: field points (x, y, z) [m], shape (n_points, 3).
        cfg: settings of the backend.
        keep_field: called with the batch's eikonal fields, which define its rays
            (`frozen_ray3d`); None = discard them.

    Returns:
        `BentRayIntegrals3D` with arrays of shape (n_sources, n_points).

    Raises:
        ValueError: if a source or a field point lies outside the medium grid.
        RuntimeError: if the eikonal sweeps do not converge (`cfg.max_sweeps`).
    """
    grid = maps.grid
    sources = np.ascontiguousarray(sources, dtype=np.float64).reshape(-1, 3)
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    if not (np.all(inside_volume(grid, points)) and np.all(inside_volume(grid, sources))):
        raise ValueError("every source and every field point must lie inside the medium grid")
    slowness = np.ascontiguousarray(maps.integrands[..., 0])
    field = solve_eikonal3d(slowness, grid, sources, cfg.sweep_tolerance, cfg.max_sweeps)
    if keep_field is not None:
        keep_field(field)
    eikonal_time = np.stack([field.travel_time(s, points) for s in range(sources.shape[0])])
    lowest, highest = grid_bounds(grid)
    step, capture, lag = ray_steps(grid, cfg)
    traced = _trace_batch(
        field.excess_time, sources, field.source_slowness, maps.integrands, maps.pixels,
        lowest, grid.spacing, lowest, highest, points, eikonal_time, maps.max_sound_speed,
        step, capture, lag, cfg.interface_contrast,
    )
    travel_time, alpha0_path, transmission_squared, tube_in_plane, tube_across = traced[:5]
    min_cosine, forced = traced[5], traced[6] > 0.5

    path_length = np.linalg.norm(points[None, :, :] - sources[:, None, :], axis=-1)
    density_ratio = (
        _nearest(medium.density, grid, points)[None, :]
        / _nearest(medium.density, grid, sources)[:, None]
    )
    speed_at_points = _nearest(medium.sound_speed, grid, points)[None, :]
    speed_at_sources = _nearest(medium.sound_speed, grid, sources)[:, None]
    # S^2 = rho_r c_r c_e L^2 / (rho_e K M); zero for a point at its source.
    spreading = np.sqrt(
        _safe_ratio(
            density_ratio * speed_at_points * speed_at_sources * path_length**2,
            tube_in_plane * tube_across,
        )
    )
    return BentRayIntegrals3D(
        path_length=path_length,
        travel_time=travel_time,
        eikonal_time=eikonal_time,
        alpha0_path=alpha0_path,
        transmission=np.sqrt(transmission_squared),
        spreading=spreading,
        window=grazing_window(min_cosine, cfg.grazing_taper_deg),
        forced=forced,
        n_sweeps=int(field.n_sweeps.max()),
    )


def bent_ray3d_bank(
    medium: VolumeMedium,
    transducer: MatrixTransducer,
    roi: Grid3D,
    cfg: BentRayConfig,
    keep_field: Callable[[slice, EikonalField3D], None] | None = None,
) -> RayBank:
    """Ray-parameter bank of the 3D bent-ray model (module docstring).

    The elements are solved in batches of `batch_size`; each batch's eikonal fields are
    discarded once its rays are traced (unless `keep_field` keeps them), so only the three
    float32 values per element and ROI node are kept.

    Args:
        medium: the volume medium (probe frame); sound_speed [m/s], density [kg/m^3],
            attenuation [dB/(cm MHz^y)] of shape (nx, ny, nz), and alpha_power.
        transducer: the matrix array (element centres at z = 0).
        roi: grid the bank is stored on, inside the medium grid, z > 0.
        cfg: settings of the backend.
        keep_field: called with each batch's elements (a slice of the element index) and
            eikonal fields; None = discard them.

    Returns:
        `RayBank` with backend "bent_ray". `meta` holds the solver, the grid spacing and
        ray step [m], the number of eikonal sweeps, the fraction of element-node pairs
        tapered as post-critical (W < 1/2), the fraction of rays closed by force, and the
        difference between the traced and the grid travel times [s] as an accuracy
        estimate.
    """
    check_volume_geometry(medium, transducer, roi)
    maps = volume_maps(medium, cfg.layer_normal_scale)
    elements = transducer.element_positions()
    points = roi.coords().reshape(-1, 3)
    shape = (transducer.n_elements, points.shape[0])
    residual = np.empty(shape, dtype=np.float32)
    amplitude = np.empty(shape, dtype=np.float32)
    alpha0_path = np.empty(shape, dtype=np.float32)
    n_sweeps = 0
    post_critical = forced = 0
    squared_difference = max_difference = 0.0
    batch = batch_size(medium.grid, transducer.n_elements, cfg)
    for first in range(0, transducer.n_elements, batch):
        chunk = slice(first, first + batch)
        keep = None if keep_field is None else partial(keep_field, chunk)
        rays = trace_bent_rays3d(medium, maps, elements[chunk], points, cfg, keep)
        residual[chunk] = rays.travel_time - rays.path_length / C_REF
        amplitude[chunk] = rays.amplitude
        alpha0_path[chunk] = rays.alpha0_path
        n_sweeps = max(n_sweeps, rays.n_sweeps)
        post_critical += int(np.count_nonzero(rays.window < 0.5))
        forced += int(np.count_nonzero(rays.forced))
        difference = rays.travel_time - rays.eikonal_time
        squared_difference += float(np.sum(difference**2))
        max_difference = max(max_difference, float(np.max(np.abs(difference))))
    n_pairs = shape[0] * shape[1]
    meta = {
        "config": to_dict(cfg),
        "solver": SOLVER,
        "grid_spacing_m": medium.grid.spacing,
        "ray_step_m": cfg.step_fraction * medium.grid.spacing,
        "batch_elements": batch,
        "eikonal_sweeps": n_sweeps,
        "fraction_post_critical": post_critical / n_pairs,
        "fraction_forced_closure": forced / n_pairs,
        "travel_time_accuracy": {
            "estimate": "refracted-path integral minus first-order eikonal grid value",
            "rms_s": math.sqrt(squared_difference / n_pairs),
            "max_abs_s": max_difference,
        },
    }
    return RayBank(
        roi=roi,
        delay_residual=residual.reshape(transducer.n_elements, *roi.shape),
        amplitude=amplitude.reshape(transducer.n_elements, *roi.shape),
        alpha0_path=alpha0_path.reshape(transducer.n_elements, *roi.shape),
        alpha_power=medium.alpha_power,
        c_ref=C_REF,
        transducer=transducer,
        backend="bent_ray",
        meta=meta,
    )
