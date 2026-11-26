"""First-arrival travel times of point sources on a 3D grid: a factored eikonal solver.

The 3D counterpart of `eikonal.py` (ROADMAP D-024), with the same method:

Factoring. The solver works with the excess `u = T - T0` over the analytic field of a
homogeneous medium, `T0 = s0 r`, so the scheme is exact wherever the straight path from
the source is homogeneous (Fomel, Luo & Zhao 2009, J. Comput. Phys. 228:6440-6455;
additive form as in Luo & Qian 2012, J. Comput. Phys. 231:4742-4755).

Update. A node C is updated from the 3 x 3 patch of nodes on the grid plane behind it
(the plane one step back along the marching axis). On the patch `T` is piecewise linear
over eight right triangles that fan out from the axis neighbour A, and by Huygens'
principle

    T_C = min over points P of the patch of  T(P) + s |C - P|,

with `s` the slowness of the grid cell between P's triangle and C. The function under the
minimum is convex on each triangle, so its minimum is either the stationary point inside a
face or the minimum along one of the triangle edges, both in closed form:

- edge from P0 to P1 with `|C - P(t)|^2 = h^2 (a t^2 + c)` and `T` going from `T0` to
  `T0 + d`: the stationary point is `t* = -d sqrt(c) / sqrt(a (S^2 a - d^2))`, with
  `S = s h`, clipped to [0, 1] (if `S^2 a <= d^2` the minimum is at an end);
- face with in-plane gradient `g` (per cell): the stationary point is `p = -g / w`, with
  `w = sqrt(S^2 - |g|^2)`, and the value there is `T_A + w`, used only when `p` lies inside
  the triangle.

The vertex A itself is the edge-slowness step `T_A + s_edge h`, as in 2D. Neighbour values
are corrected for the curvature of `T0` exactly as in `eikonal.py`,

    T~_N = u_N - grad T0(C) . (x_C - x_N),

which turns the update of `T` into the update of `u`. The slowness of a face or edge is
the mean of the eight nodes of its cell, so the scheme integrates the trilinear slowness map
that the ray integrals sample.

Ordering. The grid is swept plane by plane in six directions (+z, +x, +y, -x, -y, -z). A
sweep settles every ray inside the square pyramid of its marching direction (up to the
54.7 degree corner diagonals), and the six pyramids cover all directions; rays that turn
from one pyramid to another need further sweeps. Values only decrease, starting from the
upper bound `r * max(slowness)`, and the iteration stops when six consecutive sweeps leave
every node unchanged.

Nodes within 1.8 cells of a source (beyond the sqrt(3) half-diagonal of a cube cell) are set
from the straight path and kept fixed. Accuracy is first order in the grid spacing
(E-FUS-026, E-FUS-028).

Implementation. The update is a numba kernel (ROADMAP D-024, timing gate of 25 Nov 2026).
Sources are independent, so they are solved in parallel, one per thread, each with its own
plane sweeps. Within a plane every node reads only the plane behind it, so the result does
not depend on the order of the nodes or on the thread count. On the Apple M5 Pro with 15
threads one sweep costs about 11 ns per node and source (a 0.25 mm slab grid of 4.0e5
nodes, 150 sources, 19 sweeps), against about 600 ns for the same update written as numpy
array operations, with outputs equal to 3e-12 ns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from neurosim.common.grid import Grid3D, sample_volume

# Nodes within this many cells of a source are initialised from the straight path and
# kept fixed: every cell that holds the source has all eight corners within sqrt(3) cells.
_FROZEN_RADIUS_CELLS = 1.8
# Stands in for a zero distance from the source when dividing [m].
_TINY_DISTANCE = 1.0e-300
# Value of a missing face (stationary point outside its triangle): larger than any time [s].
_FAR = 1.0e30
# The six sweeps of one cycle: axis the sweep marches along, and its direction.
_SWEEP_AXIS = np.array([2, 0, 1, 0, 1, 2])
_SWEEP_DIRECTION = np.array([1, 1, 1, -1, -1, -1])


@dataclass(frozen=True)
class EikonalField3D:
    """First-arrival times of a batch of point sources on one 3D grid.

    Attributes:
        grid: the grid of the slowness map.
        sources: source positions (x, y, z) [m], shape (n_sources, 3).
        source_slowness: slowness at each source [s/m], shape (n_sources,).
        excess_time: `T - s0 r` [s], float64, shape (n_sources, nx, ny, nz).
        n_sweeps: plane sweeps run per source, the final six idle ones included,
            int, shape (n_sources,).
    """

    grid: Grid3D
    sources: np.ndarray
    source_slowness: np.ndarray
    excess_time: np.ndarray
    n_sweeps: np.ndarray

    def travel_time(self, source: int, points: np.ndarray) -> np.ndarray:
        """First-arrival times [s] from source `source` to `points` (x, y, z) [m], shape
        (..., 3), inside the grid: `s0 r` plus the trilinear interpolant of `excess_time`."""
        reference = self.source_slowness[source] * np.linalg.norm(
            points - self.sources[source], axis=-1
        )
        return reference + sample_volume(self.excess_time[source], self.grid, points)


@njit(inline="always")
def _edge_minimum(start: float, end: float, step: float, a: float, c: float) -> float:
    """Minimum over t in [0, 1] of `(1 - t) start + t end + step sqrt(a t^2 + c)`.

    Convex in t; the stationary point is clipped to the edge. Written as a convex
    combination so that a weight of exactly 0 or 1 leaves the other end out exactly.
    """
    difference = end - start
    discriminant = step * step * a - difference * difference
    if discriminant > 0.0:
        t = -difference * math.sqrt(c) / math.sqrt(a * discriminant)
        t = min(max(t, 0.0), 1.0)
    else:
        t = 1.0 if difference < 0.0 else 0.0
    return (1.0 - t) * start + t * end + step * math.sqrt(a * t * t + c)


@njit(inline="always")
def _face_minimum(corner: float, along: float, across: float, step: float) -> float:
    """Interior minimum on the triangle A (0, 0), E (1, 0), D (1, 1) of the patch, with
    `along = T_E - T_A` and `across = T_D - T_E`: `T_A + w` if the stationary point
    `-(along, across) / w` lies inside the triangle, `_FAR` otherwise."""
    w_squared = step * step - along * along - across * across
    if w_squared <= 0.0:
        return _FAR
    w = math.sqrt(w_squared)
    p_along = -along / w
    p_across = -across / w
    if 0.0 <= p_across <= p_along <= 1.0:
        return corner + w
    return _FAR


@njit(cache=True)
def _solve_one(slowness, cell, spacing, origin, source, source_slowness, min_improvement,
               max_sweeps, sweep_axis, sweep_direction):  # pragma: no cover - compiled
    """Excess time of one source on the flattened grid, and the number of sweeps run."""
    nx, ny, nz = slowness.shape
    flat_slowness = slowness.ravel()
    flat_cell = cell.ravel()
    excess = np.empty(nx * ny * nz)
    frozen = np.zeros(nx * ny * nz, np.bool_)
    slowest = slowness.max()
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                dx = origin[0] + i * spacing - source[0]
                dy = origin[1] + j * spacing - source[1]
                dz = origin[2] + k * spacing - source[2]
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                node = (i * ny + j) * nz + k
                if r <= _FROZEN_RADIUS_CELLS * spacing:
                    frozen[node] = True
                    excess[node] = 0.5 * r * (flat_slowness[node] - source_slowness)
                else:
                    excess[node] = r * (slowest - source_slowness)

    shape = (nx, ny, nz)
    stride = (ny * nz, nz, 1)
    cell_stride = ((ny - 1) * (nz - 1), nz - 1, 1)
    idle = 0
    n_sweeps = 0
    while idle < 6 and n_sweeps < max_sweeps:
        march = sweep_axis[n_sweeps % 6]
        direction = sweep_direction[n_sweeps % 6]
        axis_1 = 1 if march == 0 else 0
        axis_2 = 1 if march == 2 else 2
        n_march, n_1, n_2 = shape[march], shape[axis_1], shape[axis_2]
        s_m, s_1, s_2 = stride[march], stride[axis_1], stride[axis_2]
        c_m, c_1, c_2 = cell_stride[march], cell_stride[axis_1], cell_stride[axis_2]
        o_m = origin[march] - source[march]
        o_1 = origin[axis_1] - source[axis_1]
        o_2 = origin[axis_2] - source[axis_2]
        gradient_scale = spacing * source_slowness
        updated = False
        for step in range(1, n_march):
            plane = step if direction > 0 else n_march - 1 - step
            behind = plane - direction
            between = min(plane, behind)
            offset_m = o_m + plane * spacing
            for i1 in range(n_1):
                offset_1 = o_1 + i1 * spacing
                for i2 in range(n_2):
                    node = plane * s_m + i1 * s_1 + i2 * s_2
                    if frozen[node]:
                        continue
                    offset_2 = o_2 + i2 * spacing
                    r = max(math.sqrt(offset_m * offset_m + offset_1 * offset_1
                                      + offset_2 * offset_2), _TINY_DISTANCE)
                    # h * grad T0 at C, along the march and the two plane axes.
                    g_m = gradient_scale * direction * offset_m / r
                    g_1 = gradient_scale * offset_1 / r
                    g_2 = gradient_scale * offset_2 / r
                    base = behind * s_m + i1 * s_1 + i2 * s_2
                    centre = excess[base] - g_m
                    best = centre + 0.5 * spacing * (
                        flat_slowness[between * s_m + i1 * s_1 + i2 * s_2]
                        + flat_slowness[(between + 1) * s_m + i1 * s_1 + i2 * s_2]
                    )
                    for d1 in (-1, 1):
                        if i1 + d1 < 0 or i1 + d1 >= n_1:
                            continue
                        edge_1 = excess[base + d1 * s_1] - g_m + d1 * g_1
                        cell_1 = i1 + min(d1, 0)
                        for d2 in (-1, 1):
                            if i2 + d2 < 0 or i2 + d2 >= n_2:
                                continue
                            cell_2 = i2 + min(d2, 0)
                            step_cell = spacing * flat_cell[between * c_m + cell_1 * c_1
                                                            + cell_2 * c_2]
                            edge_2 = excess[base + d2 * s_2] - g_m + d2 * g_2
                            diagonal = (excess[base + d1 * s_1 + d2 * s_2] - g_m
                                        + d1 * g_1 + d2 * g_2)
                            best = min(best, _edge_minimum(centre, edge_1, step_cell, 1.0, 1.0))
                            best = min(best, _edge_minimum(centre, edge_2, step_cell, 1.0, 1.0))
                            best = min(best, _edge_minimum(centre, diagonal, step_cell, 2.0, 1.0))
                            best = min(best, _edge_minimum(edge_1, diagonal, step_cell, 1.0, 2.0))
                            best = min(best, _edge_minimum(edge_2, diagonal, step_cell, 1.0, 2.0))
                            best = min(best, _face_minimum(centre, edge_1 - centre,
                                                           diagonal - edge_1, step_cell))
                            best = min(best, _face_minimum(centre, edge_2 - centre,
                                                           diagonal - edge_2, step_cell))
                    if best < excess[node] - min_improvement:
                        excess[node] = best
                        updated = True
        idle = 0 if updated else idle + 1
        n_sweeps += 1
    return excess.reshape((nx, ny, nz)), n_sweeps


@njit(parallel=True, cache=True)
def _solve_batch(slowness, cell, spacing, origin, sources, source_slowness, min_improvement,
                 max_sweeps, sweep_axis, sweep_direction):  # pragma: no cover - compiled
    """`_solve_one` for every source, in parallel over sources."""
    n_sources = sources.shape[0]
    excess = np.empty((n_sources,) + slowness.shape)
    n_sweeps = np.empty(n_sources, np.int64)
    for s in prange(n_sources):
        field, sweeps = _solve_one(slowness, cell, spacing, origin, sources[s],
                                   source_slowness[s], min_improvement, max_sweeps,
                                   sweep_axis, sweep_direction)
        excess[s] = field
        n_sweeps[s] = sweeps
    return excess, n_sweeps


def _cell_means(slowness: np.ndarray) -> np.ndarray:
    """Mean of the eight corner nodes of every cell, shape (nx - 1, ny - 1, nz - 1)."""
    total = np.zeros(tuple(n - 1 for n in slowness.shape))
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                total += slowness[
                    i : slowness.shape[0] - 1 + i,
                    j : slowness.shape[1] - 1 + j,
                    k : slowness.shape[2] - 1 + k,
                ]
    return total / 8.0


def solve_eikonal3d(
    slowness: np.ndarray,
    grid: Grid3D,
    sources: np.ndarray,
    sweep_tolerance: float,
    max_sweeps: int,
) -> EikonalField3D:
    """Solve the eikonal equation in 3D for a batch of point sources (module docstring).

    Args:
        slowness: 1 / sound speed at the grid nodes [s/m], shape `grid.shape`, positive;
            at least 2 nodes along every axis.
        grid: the grid of `slowness` (probe frame: x lateral, y elevation, z depth).
        sources: source positions (x, y, z) [m], shape (n_sources, 3), inside the grid.
        sweep_tolerance: smallest decrease of a node's travel time that counts as an update,
            as a fraction of the time to cross one cell at the highest sound speed.
        max_sweeps: upper bound on the number of plane sweeps per source.

    Returns:
        the converged `EikonalField3D`.

    Raises:
        RuntimeError: if the sweeps of some source have not converged after `max_sweeps`.
    """
    slowness = np.ascontiguousarray(slowness, dtype=np.float64)
    if slowness.shape != grid.shape or min(grid.shape) < 2:
        raise ValueError(f"slowness must have the grid shape {grid.shape}, at least 2 per axis")
    sources = np.ascontiguousarray(sources, dtype=np.float64).reshape(-1, 3)
    source_slowness = sample_volume(slowness, grid, sources).astype(np.float64)
    min_improvement = sweep_tolerance * grid.spacing * float(slowness.min())
    excess, n_sweeps = _solve_batch(
        slowness, _cell_means(slowness), grid.spacing, np.asarray(grid.origin, dtype=np.float64),
        sources, source_slowness, min_improvement, max_sweeps, _SWEEP_AXIS, _SWEEP_DIRECTION,
    )
    if np.any(n_sweeps >= max_sweeps):
        raise RuntimeError(
            f"the 3D eikonal sweeps did not converge in {max_sweeps} sweeps; raise max_sweeps"
        )
    return EikonalField3D(
        grid=grid,
        sources=sources,
        source_slowness=source_slowness,
        excess_time=excess,
        n_sweeps=n_sweeps,
    )
