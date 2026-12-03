"""E-FUS-027: on a medium that does not vary along y, the 3D eikonal equals the 2D one.

When the medium does not depend on the elevation coordinate y and every source lies in the
plane y = 0, every first-arrival ray stays in that plane, so the 3D travel time in the plane
must equal the 2D solution of the same medium. The 2D solver (`fus.backends.eikonal`) is
validated against refracted first arrivals in E-FUS-023, so this cross-checks the 3D solver
against an independent, validated implementation on a strongly refracting medium.

Medium: the flat-slab geometry of E-FUS-023 (soft tissue 1560 m/s, a 6.5 mm slab at
2800 m/s with its top face 7 mm deep, target depth 30 mm) plus a second slab at 2500 m/s that
is tilted by 15 degrees in the xz-plane (a sloping skull, still uniform in y), each on the
0.25 mm acoustic grid. Sources: five positions along the array line, from the centre to the
edge of the 32 x 32 default matrix (12.3 mm).
"""

from __future__ import annotations

import numpy as np

from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid2D, Grid3D
from neurosim.fus.backends.eikonal import solve_eikonal
from neurosim.fus.backends.eikonal3d import solve_eikonal3d
from neurosim.head.materials import MaterialParams

EVAL_ID = "E-FUS-027"
SPACING = 0.25e-3  # [m]
HALF_WIDTH = 16.0e-3  # [m]
HALF_ELEVATION = 3.0e-3  # [m]: the medium is uniform in y, so a thin slab of planes suffices
DEPTH = 32.0e-3  # [m]
SLAB_TOP = 7.0e-3  # [m]
SLAB_THICKNESS = 6.5e-3  # [m]
TILT_DEG = 15.0
SOURCE_X = np.array([0.0, 3.0e-3, 6.0e-3, 9.0e-3, 12.32e-3])  # [m]
FREQUENCY = 2.0e6  # [Hz]
MAX_DIFFERENCE_PERIODS = 1.0 / 100.0


def _slab_speed(x: np.ndarray, z: np.ndarray, speed: float, tilt_deg: float) -> np.ndarray:
    """Sound speed [m/s] of soft tissue with one slab whose faces are tilted by `tilt_deg`."""
    soft = MaterialParams().grey.sound_speed
    depth_along_normal = z * np.cos(np.radians(tilt_deg)) - x * np.sin(np.radians(tilt_deg))
    inside = (depth_along_normal >= SLAB_TOP) & (depth_along_normal < SLAB_TOP + SLAB_THICKNESS)
    return np.where(inside, speed, soft)


@eval_case(
    id=EVAL_ID,
    claim=(
        "for media uniform along y (a flat 2800 m/s slab and a 15-degree tilted 2500 m/s slab in "
        "1560 m/s tissue) and sources in the plane y = 0, the 3D eikonal solver's travel times in "
        "that plane equal the 2D eikonal solver's on the same 0.25 mm grid to within 1/100 period "
        "at 2 MHz"
    ),
    reference=(
        "the 2D factored eikonal solver (fus.backends.eikonal), validated against Fermat "
        "first arrivals in E-FUS-023; by symmetry, first-arrival rays stay in the plane y = 0"
    ),
    metric="max over media, sources and plane nodes of |3D time - 2D time| * 2 MHz [periods]",
    threshold=(
        "< 1/100 period = 5 ns (fixed in advance as an order of magnitude below the lambda/14 "
        "accuracy budget, so the 3D solver adds no error of its own; a development run on the "
        "flat slab had already shown 0.12 ns before this eval was written)"
    ),
)
def test_e_fus_027_eikonal3d_matches_2d() -> None:
    n_x = int(round(2 * HALF_WIDTH / SPACING)) + 1
    n_y = int(round(2 * HALF_ELEVATION / SPACING)) + 1
    n_z = int(round(DEPTH / SPACING)) + 1
    grid3 = Grid3D((n_x, n_y, n_z), SPACING, (-HALF_WIDTH, -HALF_ELEVATION, 0.0))
    grid2 = Grid2D((n_z, n_x), SPACING, (0.0, -HALF_WIDTH))
    x, _, z = grid3.axes()
    sources3 = np.stack((SOURCE_X, np.zeros_like(SOURCE_X), np.zeros_like(SOURCE_X)), axis=-1)
    sources2 = sources3[:, [0, 2]]
    mid = n_y // 2
    values: dict[str, float] = {}
    worst = 0.0
    for name, speed, tilt in (("flat_2800", 2800.0, 0.0), ("tilted_2500", 2500.0, TILT_DEG)):
        speed_xz = _slab_speed(x[:, None], z[None, :], speed, tilt)  # (n_x, n_z)
        slowness3 = np.repeat(1.0 / speed_xz[:, None, :], n_y, axis=1)
        field3 = solve_eikonal3d(slowness3, grid3, sources3, 1.0e-6, 400)
        field2 = solve_eikonal(np.ascontiguousarray((1.0 / speed_xz).T), grid2, sources2, 1.0e-6, 400)
        # Both store the excess over the same s0 r in the plane, so compare excesses directly.
        plane3 = field3.excess_time[:, :, mid, :].transpose(2, 1, 0)  # (n_z, n_x, n_sources)
        difference = float(np.max(np.abs(plane3 - field2.excess_time)) * FREQUENCY)
        values[f"max_difference_periods_{name}"] = difference
        values[f"max_excess_periods_{name}"] = float(np.max(np.abs(field2.excess_time)) * FREQUENCY)
        worst = max(worst, difference)
    values["max_difference_periods"] = worst
    note = (
        "the excess over s0 r is compared because both solvers subtract the same analytic "
        "field; max_excess_periods shows how large the refraction effect itself is"
    )
    report(EVAL_ID, values, passed=worst < MAX_DIFFERENCE_PERIODS, note=note)
