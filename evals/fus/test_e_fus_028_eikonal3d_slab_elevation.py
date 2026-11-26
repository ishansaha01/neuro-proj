"""E-FUS-028: 3D eikonal travel times through a flat slab, for elements offset in elevation.

The case a 2D model cannot represent: elements of the 32 x 32 matrix that sit off the plane
of the target, so the refracted first arrival runs obliquely through the slab in 3D.

Set-up, as in E-FUS-023 but on the matrix: soft tissue 1560 m/s (`MaterialParams.grey`), a
flat slab of the vault thickness (6.5 mm) with its top face 7 mm below the array, at 2500 m/s
and at 2800 m/s; the 0.25 mm acoustic grid; slab faces on cell faces (where the trilinear
slowness map puts the interface). Sources: 13 element positions of the default 32 x 32 matrix
at 0.77 mm pitch (centre, corners, edge midpoints, diagonal and mixed off-axis positions).
Targets: on the array axis at 30 mm depth, and off-axis at (5, -4, 30) mm.

Reference. The first arrival through three homogeneous layers is the least time over paths
of three straight segments, element -> (x1, y1) on the slab top -> (x2, y2) on the slab
bottom -> target, minimised over the four crossing coordinates with scipy (BFGS, numerical
gradient; neither Snell's law nor the planarity of the path is put in by hand) and checked
afterwards against Snell's law in vector form (the horizontal slowness is conserved across
both interfaces). The claim counts the pairs whose refracted ray meets the slab below the
critical angle.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.eikonal3d import solve_eikonal3d
from neurosim.head.config import AnatomyConfig
from neurosim.head.materials import MaterialParams

EVAL_ID = "E-FUS-028"
SPACING = 0.25e-3  # [m]
COARSE_FACTOR = 2
HALF_WIDTH = 15.0e-3  # [m]
DEPTH = 32.0e-3  # [m]
SLAB_TOP = 7.0e-3  # nominal [m]
TARGETS = np.array([[0.0, 0.0, 30.0e-3], [5.0e-3, -4.0e-3, 30.0e-3]])
PITCH = 0.77e-3  # [m], the default matrix (ROADMAP D-024)
EDGE = 15.5 * PITCH  # element centre at the matrix edge [m]
SOURCES = np.array(
    [
        [0.0, 0.0], [EDGE, EDGE], [-EDGE, EDGE], [EDGE, -EDGE], [-EDGE, -EDGE],
        [EDGE, 0.0], [0.0, EDGE], [-EDGE, 0.0], [0.0, -EDGE],
        [6.5 * PITCH, 6.5 * PITCH], [-10.5 * PITCH, 4.5 * PITCH],
        [3.5 * PITCH, -12.5 * PITCH], [-7.5 * PITCH, -7.5 * PITCH],
    ]
)
SOURCES = np.concatenate((SOURCES, np.zeros((SOURCES.shape[0], 1))), axis=1)
SLAB_SPEEDS = (2500.0, 2800.0)  # [m/s]
FREQUENCY = 2.0e6  # [Hz]
MAX_ERROR_PERIODS = 1.0 / 14.0
MAX_SNELL_RESIDUAL = 1.0e-6


def _path_time(crossings: np.ndarray, source, target, top, bottom, speeds) -> float:
    """Time [s] of the path source -> (x1, y1, top) -> (x2, y2, bottom) -> target."""
    p1 = np.array([crossings[0], crossings[1], top])
    p2 = np.array([crossings[2], crossings[3], bottom])
    nodes = (source, p1, p2, target)
    return float(sum(np.linalg.norm(b - a) / c for a, b, c in zip(nodes[:-1], nodes[1:], speeds)))


def _fermat(source, target, top, bottom, speeds) -> tuple[float, float, float]:
    """(first-arrival time [s], incidence angle on the slab [rad], Snell residual)."""
    straight = [source[:2] + (target[:2] - source[:2]) * depth / target[2] for depth in (top, bottom)]
    start = np.concatenate(straight) / target[2]

    def scaled(x: np.ndarray) -> float:
        return _path_time(x * target[2], source, target, top, bottom, speeds) * speeds[0] / target[2]

    result = minimize(scaled, start, method="BFGS", options={"gtol": 1.0e-9})
    crossings = result.x * target[2]
    p1 = np.array([*crossings[:2], top])
    p2 = np.array([*crossings[2:], bottom])
    segments = [p1 - source, p2 - p1, target - p2]
    horizontal_slowness = [seg[:2] / np.linalg.norm(seg) / c for seg, c in zip(segments, speeds)]
    residual = max(
        float(np.linalg.norm(horizontal_slowness[i + 1] - horizontal_slowness[i]) * speeds[0])
        for i in range(2)
    )
    incidence = float(np.arctan2(np.linalg.norm(segments[0][:2]), segments[0][2]))
    return _path_time(crossings, source, target, top, bottom, speeds), incidence, residual


def _grid(spacing: float) -> Grid3D:
    n_lateral = int(round(2 * HALF_WIDTH / spacing)) + 1
    return Grid3D(
        (n_lateral, n_lateral, int(round(DEPTH / spacing)) + 1),
        spacing,
        (-HALF_WIDTH, -HALF_WIDTH, 0.0),
    )


@eval_case(
    id=EVAL_ID,
    claim=(
        "for a flat bone-like slab (6.5 mm, 7 mm below the array, at 2500 and at 2800 m/s, in "
        "1560 m/s tissue) the 3D eikonal solver's first-arrival time from 13 element positions "
        "of the 32 x 32 matrix, most of them offset in elevation, to an on-axis and an off-axis "
        "target at 30 mm depth equals the refracted 3D first-arrival time to within lambda/14 at "
        "2 MHz, for every pair whose refracted ray meets the slab below the critical angle, on "
        "the 0.25 mm acoustic grid"
    ),
    reference=(
        "Fermat's principle in three layers: least time over 3D paths of three straight "
        "segments, minimised numerically over the four crossing coordinates and checked against "
        "Snell's law in vector form"
    ),
    metric="max over slabs and counted pairs of |solver time - first-arrival time| * 2 MHz [periods]",
    threshold=(
        "< 1/14 = 0.071 period (fixed in advance: the budget of E-FUS-021, E-FUS-023 and "
        "E-FUS-026)"
    ),
)
def test_e_fus_028_eikonal3d_slab_elevation() -> None:
    materials = MaterialParams()
    soft = materials.grey.sound_speed
    thickness_nominal = AnatomyConfig().skull_thickness_vault
    values: dict[str, float] = {}
    worst = 0.0
    for slab_speed in SLAB_SPEEDS:
        name = f"{slab_speed:.0f}"
        errors = {}
        for spacing in (SPACING, COARSE_FACTOR * SPACING):
            grid = _grid(spacing)
            top = (round(SLAB_TOP / spacing) - 0.5) * spacing
            bottom = top + round(thickness_nominal / spacing) * spacing
            z = grid.axes()[2]
            speed = np.where((z > top) & (z < bottom), slab_speed, soft)
            slowness = np.broadcast_to(1.0 / speed, grid.shape).copy()
            field = solve_eikonal3d(slowness, grid, SOURCES, 1.0e-6, 400)
            speeds = np.array([soft, slab_speed, soft])
            error = np.empty((SOURCES.shape[0], TARGETS.shape[0]))
            counted = np.empty(error.shape, dtype=bool)
            for s, source in enumerate(SOURCES):
                solver = field.travel_time(s, TARGETS)
                for t, target in enumerate(TARGETS):
                    reference, incidence, residual = _fermat(source, target, top, bottom, speeds)
                    assert residual < MAX_SNELL_RESIDUAL
                    error[s, t] = (solver[t] - reference) * FREQUENCY
                    counted[s, t] = incidence < np.arcsin(soft / slab_speed)
            errors[spacing] = (error, counted)
        fine, counted = errors[SPACING]
        coarse, _ = errors[COARSE_FACTOR * SPACING]
        case_worst = float(np.max(np.abs(fine[counted])))
        worst = max(worst, case_worst)
        values[f"max_abs_error_periods_{name}"] = case_worst
        values[f"max_abs_error_periods_coarse_grid_{name}"] = float(np.max(np.abs(coarse[counted])))
        values[f"pairs_below_critical_{name}"] = int(counted.sum())
        values[f"observed_order_{name}"] = float(
            np.log2(np.max(np.abs(coarse[counted])) / np.max(np.abs(fine[counted])))
        )
    values["max_error_periods"] = worst
    note = (
        "error of the first-order grid value at 0.25 mm and 0.5 mm spacing; the bank's travel "
        "time will be the slowness integral along the traced ray (step 4), as in 2D"
    )
    report(EVAL_ID, values, passed=worst < MAX_ERROR_PERIODS, note=note)
