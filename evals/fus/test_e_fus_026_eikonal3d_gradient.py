"""E-FUS-026: the 3D eikonal solver in a linear sound-speed gradient against the analytic time.

In a homogeneous medium the factored solver (`fus.backends.eikonal3d`) is exact by
construction, so that case tests nothing. A medium whose sound speed grows linearly with
depth bends every ray into a circular arc, and its first-arrival time has a closed form:

    T = (1 / g) arccosh(1 + g^2 |x - x_s|^2 / (2 c(z_s) c(z)))

for `c(z) = c0 + g z` (Cerveny, Seismic Ray Theory, 2001, eq. 3.8.23; also Fomel, Luo &
Zhao 2009, J. Comput. Phys. 228:6440, section 4.1). It exercises the update on curved rays
in every direction of the 3D stencil, including rays leaving the source out of the xz-plane.

Set-up: c0 = 1540 m/s (`C_REF`), g = 20 1/s (1540 to 2340 m/s over 40 mm, stronger than any
smooth gradient of the head model), a box 30 x 30 x 40 mm, sources at the array face (z = 0)
at the centre, at a corner element position of the 32 x 32 default matrix (12.3 mm, 12.3 mm)
and at two mixed positions. Compared at every node from 5 mm depth on.
"""

from __future__ import annotations

import numpy as np

from neurosim.common.constants import C_REF
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.eikonal3d import solve_eikonal3d

EVAL_ID = "E-FUS-026"
GRADIENT = 20.0  # [1/s]
HALF_WIDTH = 15.0e-3  # [m]
DEPTH = 40.0e-3  # [m]
MIN_DEPTH = 5.0e-3  # nodes compared from this depth on [m]
SPACINGS = (0.25e-3, 0.5e-3)  # the production acoustic grid and twice it [m]
SOURCES = np.array(
    [[0.0, 0.0, 0.0], [12.32e-3, 12.32e-3, 0.0], [-6.0e-3, 9.0e-3, 0.0], [10.0e-3, -3.0e-3, 0.0]]
)
FREQUENCY = 2.0e6  # [Hz], the demo centre frequency
MAX_ERROR_PERIODS = 1.0 / 14.0


def _analytic(points: np.ndarray, source: np.ndarray) -> np.ndarray:
    """First-arrival time [s] in c = C_REF + GRADIENT z from `source` to `points` (..., 3)."""
    distance_squared = np.sum((points - source) ** 2, axis=-1)
    c_source = C_REF + GRADIENT * source[2]
    c_point = C_REF + GRADIENT * points[..., 2]
    return np.arccosh(1.0 + GRADIENT**2 * distance_squared / (2.0 * c_source * c_point)) / GRADIENT


def _errors(spacing: float) -> np.ndarray:
    """Solver minus analytic time [s] at every compared node, for every source."""
    n_lateral = int(round(2 * HALF_WIDTH / spacing)) + 1
    grid = Grid3D(
        shape=(n_lateral, n_lateral, int(round(DEPTH / spacing)) + 1),
        spacing=spacing,
        origin=(-HALF_WIDTH, -HALF_WIDTH, 0.0),
    )
    points = grid.coords()
    slowness = 1.0 / (C_REF + GRADIENT * points[..., 2])
    field = solve_eikonal3d(slowness, grid, SOURCES, 1.0e-6, 400)
    compared = points[..., 2] >= MIN_DEPTH
    errors = []
    for s, source in enumerate(SOURCES):
        time = field.travel_time(s, points[compared])
        errors.append(time - _analytic(points[compared], source))
    return np.stack(errors)


@eval_case(
    id=EVAL_ID,
    claim=(
        "in a medium whose sound speed grows linearly with depth (1540 m/s + 20 1/s z), the 3D "
        "eikonal solver's first-arrival time from four array-face sources (centre, matrix corner, "
        "two mixed) to every node from 5 to 40 mm depth of a 30 x 30 mm box equals the analytic "
        "curved-ray time to within lambda/14 at 2 MHz, on the 0.25 mm acoustic grid"
    ),
    reference=(
        "closed-form first-arrival time in a constant-gradient medium, "
        "T = arccosh(1 + g^2 r^2 / (2 c(z_s) c(z))) / g (Cerveny 2001, eq. 3.8.23)"
    ),
    metric="max over sources and nodes of |solver time - analytic time| * 2 MHz [periods]",
    threshold=(
        "< 1/14 = 0.071 period (fixed in advance: the travel-time budget of E-FUS-021 and "
        "E-FUS-023, applied to the worst node)"
    ),
)
def test_e_fus_026_eikonal3d_gradient() -> None:
    fine, coarse = (_errors(spacing) for spacing in SPACINGS)
    worst = float(np.max(np.abs(fine)) * FREQUENCY)
    values = {
        "max_error_periods": worst,
        "rms_error_periods": float(np.sqrt(np.mean(fine**2)) * FREQUENCY),
        "max_error_periods_coarse_grid": float(np.max(np.abs(coarse)) * FREQUENCY),
        "observed_order_max": float(np.log2(np.max(np.abs(coarse)) / np.max(np.abs(fine)))),
        "max_error_ns": float(np.max(np.abs(fine)) * 1.0e9),
    }
    note = (
        f"errors at 0.25 mm / 0.5 mm spacing: max {values['max_error_periods']:.4f} / "
        f"{values['max_error_periods_coarse_grid']:.4f} period; the solver is first order, so "
        "the observed order should be near 1"
    )
    report(EVAL_ID, values, passed=worst < MAX_ERROR_PERIODS, note=note)
