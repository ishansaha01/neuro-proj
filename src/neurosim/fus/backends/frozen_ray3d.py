"""Travel times along frozen rays, and their gradient with respect to the slowness (D-035).

The bent-ray backend (`bent_ray3d`) finds every ray from the eikonal field of its medium
and integrates the medium's slowness along it:

    tau = sum over steps of  length * s(midpoint),   s trilinear in the node values.

The steps' positions depend only on the eikonal field, so once the fields of one medium are
kept (`freeze_rays`), the same rays can integrate any other slowness map (`travel_times`),
and travel time is then linear in the node slownesses. Its adjoint spreads one weight per
ray back along the same steps (`travel_time_gradient`): for weights `g`, the gradient of
`sum g * tau` with respect to every node's slowness. Both walk the rays with the tracer's own
step (`bent_ray3d._advance`), so with the freezing medium's slowness the travel times are
the bank's.

By Fermat's principle the first-order change of travel time is the slowness change
integrated along the unperturbed ray, so frozen-ray times are exact to first order in the
change of slowness and always at least the true first-arrival times (the true rays are the
fastest). Experiment 3 of docs/PLAN-skull-speed.md measured the error for the hidden part
of the skull's speed: 105 ns RMS when the rays are frozen at the CT-visible skull, 42 ns
halfway; the refinement updates the rays as it goes.

Memory: the fields of every element are kept, `8 * n_elements * n_nodes` bytes (1.6 GB for
the demo's 1024 elements on 57 x 57 x 62 nodes). The gradient sums over `_GRADIENT_CHUNKS`
fixed chunks of field points, each with its own copy of the grid, in a fixed order, so the
result does not depend on the thread count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange

from neurosim.common.grid import Grid3D
from neurosim.fus.backends.bent_ray3d import (
    _advance,
    _cell,
    _read,
    bent_ray3d_bank,
    grid_bounds,
    ray_steps,
    volume_maps,
)
from neurosim.fus.backends.bent_ray_paths import _PATH_LENGTH_MARGIN
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.eikonal3d import EikonalField3D
from neurosim.fus.types import MatrixTransducer, RayBank
from neurosim.head.types import VolumeMedium

# Chunks of field points whose gradients are summed separately (numerical setting: it
# changes the memory, `8 * _GRADIENT_CHUNKS * n_nodes` bytes, and the rounding, not the
# result).
_GRADIENT_CHUNKS = 64


@dataclass(frozen=True)
class FrozenRays:
    """The rays of one medium from every element to every ROI node, kept to integrate
    other slowness maps along them.

    Attributes:
        grid: the medium grid.
        sources: element centres (x, y, z) [m], shape (n_elements, 3).
        points: ROI nodes (x, y, z) [m], shape (n_points, 3), C order of the ROI.
        excess_time: eikonal fields `T - s0 r` of the freezing medium [s], float64,
            shape (n_elements, nx, ny, nz).
        source_slowness: slowness at each element [s/m], shape (n_elements,).
        grid_time: eikonal travel time of each pair [s], shape (n_elements, n_points); it
            sets the step budget of each ray, as in the tracer.
        integrands: the freezing medium's `VolumeMaps.integrands` (the tracer reads them
            along with the direction; frozen travel times do not use them).
        max_sound_speed: highest sound speed of the freezing medium [m/s].
        cfg: the backend settings the rays were traced with.
    """

    grid: Grid3D
    sources: np.ndarray
    points: np.ndarray
    excess_time: np.ndarray
    source_slowness: np.ndarray
    grid_time: np.ndarray
    integrands: np.ndarray
    max_sound_speed: float
    cfg: BentRayConfig

    @property
    def path_length(self) -> np.ndarray:
        """Straight-line distance of each pair [m], shape (n_elements, n_points)."""
        return np.linalg.norm(self.points[None, :, :] - self.sources[:, None, :], axis=-1)


def freeze_rays(
    medium: VolumeMedium, transducer: MatrixTransducer, roi: Grid3D, cfg: BentRayConfig
) -> tuple[FrozenRays, RayBank]:
    """The bent-ray bank of `medium` (`bent_ray3d_bank`) and its rays, kept.

    Args:
        medium: the medium the rays are frozen in (probe frame).
        transducer: the matrix array.
        roi: grid of the bank.
        cfg: settings of the backend.

    Returns:
        (rays, bank): the bank is exactly `bent_ray3d_bank(medium, transducer, roi, cfg)`.
    """
    grid = medium.grid
    points = np.ascontiguousarray(roi.coords().reshape(-1, 3), dtype=np.float64)
    n_elements = transducer.n_elements
    excess = np.empty((n_elements, *grid.shape))
    source_slowness = np.empty(n_elements)
    grid_time = np.empty((n_elements, points.shape[0]))

    def keep(chunk: slice, field: EikonalField3D) -> None:
        excess[chunk] = field.excess_time
        source_slowness[chunk] = field.source_slowness
        grid_time[chunk] = [field.travel_time(s, points) for s in range(len(field.sources))]

    bank = bent_ray3d_bank(medium, transducer, roi, cfg, keep)
    maps = volume_maps(medium, cfg.layer_normal_scale)
    rays = FrozenRays(
        grid=grid,
        sources=np.ascontiguousarray(transducer.element_positions(), dtype=np.float64),
        points=points,
        excess_time=excess,
        source_slowness=source_slowness,
        grid_time=grid_time,
        integrands=maps.integrands,
        max_sound_speed=maps.max_sound_speed,
        cfg=cfg,
    )
    return rays, bank


@njit
def _walk(u, source, source_slowness, integrands, origin, spacing, lowest, highest, point,
          grid_time, max_speed, step, capture, lag, slowness, weight, gradient,
          accumulate):  # pragma: no cover - compiled
    """Walk one frozen ray from `point` to `source` with the tracer's steps; return the
    integral of `slowness` (nx, ny, nz) [s/m] along it [s]. With `accumulate`, add
    `weight` times the integral's derivative with respect to each node's slowness into
    `gradient`."""
    nx, ny, nz = slowness.shape
    direction = np.empty(3)
    lead = np.empty(3)
    values = np.empty(2)
    midpoint = np.empty(3)
    position = point.copy()
    _read(u, source, source_slowness, integrands, origin, spacing, point[0], point[1],
          point[2], direction, values)
    steps_left = math.ceil(_PATH_LENGTH_MARGIN * max_speed * grid_time / step)
    forced = False
    parked_steps = 0
    total = 0.0
    while parked_steps < lag + 2:
        length, _, forced, parked = _advance(
            u, source, source_slowness, integrands, origin, spacing, lowest, highest, step,
            capture, steps_left, forced, position, direction, lead, midpoint, values)
        i0, wx = _cell(midpoint[0], origin[0], spacing, nx)
        j0, wy = _cell(midpoint[1], origin[1], spacing, ny)
        k0, wz = _cell(midpoint[2], origin[2], spacing, nz)
        interpolated = 0.0
        for di in range(2):
            for dj in range(2):
                for dk in range(2):
                    corner = ((wx if di else 1.0 - wx) * (wy if dj else 1.0 - wy)
                              * (wz if dk else 1.0 - wz))
                    interpolated += corner * slowness[i0 + di, j0 + dj, k0 + dk]
                    if accumulate:
                        gradient[i0 + di, j0 + dj, k0 + dk] += weight * length * corner
        total += length * interpolated
        steps_left -= 1
        if parked:
            parked_steps += 1
    return total


@njit(parallel=True, cache=True)
def _walk_all(excess, sources, source_slowness, integrands, origin, spacing, lowest, highest,
              points, grid_time, max_speed, step, capture, lag, slowness, weights,
              accumulate, n_chunks):  # pragma: no cover - compiled
    """`_walk` for every (source, point) pair, in parallel over fixed chunks of points.
    Returns the travel times (n_sources, n_points) and the summed gradient (nx, ny, nz),
    zero unless `accumulate`."""
    n_sources = sources.shape[0]
    n_points = points.shape[0]
    times = np.empty((n_sources, n_points))
    per_chunk = (n_points + n_chunks - 1) // n_chunks
    nx, ny, nz = slowness.shape
    copies = n_chunks if accumulate else 1
    partial = np.zeros((copies, nx, ny, nz))
    stride = 1 if accumulate else 0  # every chunk shares one unused copy without gradient
    for chunk in prange(n_chunks):
        gradient = partial[chunk * stride]
        for p in range(chunk * per_chunk, min((chunk + 1) * per_chunk, n_points)):
            for s in range(n_sources):
                times[s, p] = _walk(
                    excess[s], sources[s], source_slowness[s], integrands, origin, spacing,
                    lowest, highest, points[p], grid_time[s, p], max_speed, step, capture,
                    lag, slowness, weights[s, p], gradient, accumulate)
    total = np.zeros((nx, ny, nz))
    for chunk in range(copies):
        total += partial[chunk]
    return times, total


def _walk_rays(
    rays: FrozenRays, slowness: np.ndarray, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Run `_walk_all` over every ray; `weights` None = travel times only."""
    if slowness.shape != rays.grid.shape:
        raise ValueError(f"slowness has shape {slowness.shape}, the grid {rays.grid.shape}")
    accumulate = weights is not None
    if weights is None:
        weights = np.zeros(rays.grid_time.shape)
    elif weights.shape != rays.grid_time.shape:
        raise ValueError(f"weights have shape {weights.shape}, the rays {rays.grid_time.shape}")
    lowest, highest = grid_bounds(rays.grid)
    step, capture, lag = ray_steps(rays.grid, rays.cfg)
    return _walk_all(
        rays.excess_time, rays.sources, rays.source_slowness, rays.integrands, lowest,
        rays.grid.spacing, lowest, highest, rays.points, rays.grid_time, rays.max_sound_speed,
        step, capture, lag, np.ascontiguousarray(slowness, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64), accumulate, _GRADIENT_CHUNKS,
    )


def travel_times(rays: FrozenRays, slowness: np.ndarray) -> np.ndarray:
    """Integral of `slowness` [s/m] (node values on the medium grid, (nx, ny, nz)) along
    every frozen ray: travel times [s], shape (n_elements, n_points)."""
    return _walk_rays(rays, slowness, None)[0]


def travel_time_gradient(rays: FrozenRays, weights: np.ndarray) -> np.ndarray:
    """Gradient of `sum(weights * travel_times(rays, s))` with respect to the node
    slownesses `s` (independent of `s`: travel times are linear in it).

    weights: one per ray [any unit], shape (n_elements, n_points). Returns the gradient
    [weights' unit * s / (s/m)], shape (nx, ny, nz)."""
    return _walk_rays(rays, np.zeros(rays.grid.shape), weights)[1]


def frozen_bank(rays: FrozenRays, bank: RayBank, slowness: np.ndarray) -> RayBank:
    """`bank` (the freezing medium's) with the delays of `slowness` along the frozen rays;
    amplitudes and absorption are the bank's. Backend "frozen_ray"."""
    residual = travel_times(rays, slowness) - rays.path_length / bank.c_ref
    return replace(
        bank,
        delay_residual=residual.reshape(bank.delay_residual.shape).astype(np.float32),
        backend="frozen_ray",
        meta={**bank.meta, "frozen_ray": True},
    )


__all__ = ["FrozenRays", "freeze_rays", "frozen_bank", "travel_time_gradient", "travel_times"]
