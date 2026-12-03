"""E-FUS-036: travel time of the traced 3D rays below a tilted slab, against Fermat's principle.

The bank's travel time is not the first-order grid value of the eikonal solver but the
slowness integral along the ray traced back through it (as in 2D, E-FUS-023). Below the
15-degree tilted slab of E-FUS-027 both grid values (2D and 3D) are off by up to 0.081
period at 2 MHz, more than the lambda/14 budget. This eval checks that the production travel
time, on the same medium and for element positions offset in elevation, is within it.

Set-up: soft tissue (`MaterialParams.grey`, 1560 m/s) and a 6.5 mm slab at 2500 m/s whose
faces are tilted by 15 degrees about the y axis (normal (-sin 15, 0, cos 15), upper face
7 mm from the array centre along the normal), the 0.25 mm acoustic grid (and 0.5 mm,
reported for the convergence); the 13 element positions of E-FUS-028; targets (0, 0, 30),
(5, -4, 30) and (-6, 3, 22) mm.

Reference. Fermat's principle in three layers with tilted plane faces: the least time over
paths of three straight segments, element -> point on the upper face -> point on the lower
face -> target, minimised numerically over the four in-face coordinates of the two crossings
(BFGS; neither Snell's law nor the planarity of the path is put in by hand) and checked
afterwards against Snell's law in vector form (the slowness component along the faces is
conserved across both). Counted: the pairs whose refracted ray meets the slab below the
critical angle.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.bent_ray3d import trace_bent_rays3d, volume_maps
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.head.materials import MaterialParams

EVAL_ID = "E-FUS-036"
SPACING = 0.25e-3  # [m]
COARSE_FACTOR = 2
HALF_WIDTH = 16.0e-3  # [m]
DEPTH = 32.0e-3  # [m]
SLAB_TOP = 7.0e-3  # [m], along the normal
SLAB_THICKNESS = 6.5e-3  # [m]
SLAB_SPEED = 2500.0  # [m/s]
TILT_DEG = 15.0
NORMAL = np.array([-np.sin(np.radians(TILT_DEG)), 0.0, np.cos(np.radians(TILT_DEG))])
# Two unit vectors along the faces.
ALONG = np.array(
    [[np.cos(np.radians(TILT_DEG)), 0.0, np.sin(np.radians(TILT_DEG))], [0.0, 1.0, 0.0]]
)
TARGETS = np.array([[0.0, 0.0, 30.0e-3], [5.0e-3, -4.0e-3, 30.0e-3], [-6.0e-3, 3.0e-3, 22.0e-3]])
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
FREQUENCY = 2.0e6  # [Hz]
MAX_ERROR_PERIODS = 1.0 / 14.0
MAX_SNELL_RESIDUAL = 1.0e-6


def _crossing(coordinates: np.ndarray, distance: float) -> np.ndarray:
    """Point of the face at `distance` along the normal with in-face coordinates (a, b) [m]."""
    return distance * NORMAL + coordinates[0] * ALONG[0] + coordinates[1] * ALONG[1]


def _path_time(coordinates: np.ndarray, source, target, faces, speeds) -> float:
    """Time [s] of the path source -> upper face -> lower face -> target."""
    nodes = (
        source,
        _crossing(coordinates[:2], faces[0]),
        _crossing(coordinates[2:], faces[1]),
        target,
    )
    return float(sum(np.linalg.norm(b - a) / c for a, b, c in zip(nodes[:-1], nodes[1:], speeds)))


def _fermat(source, target, faces, speeds) -> tuple[float, float, float]:
    """(first-arrival time [s], incidence angle on the slab [rad], Snell residual)."""
    def in_face(point: np.ndarray, distance: float) -> np.ndarray:
        """In-face coordinates of the point where the straight source-target line meets a face."""
        fraction = (distance - source @ NORMAL) / ((point - source) @ NORMAL)
        crossing = source + fraction * (point - source)
        return ALONG @ crossing

    scale = np.linalg.norm(target - source)
    start = np.concatenate([in_face(target, face) for face in faces]) / scale

    def scaled(x: np.ndarray) -> float:
        return _path_time(x * scale, source, target, faces, speeds) * speeds[0] / scale

    result = minimize(scaled, start, method="BFGS", options={"gtol": 1.0e-9})
    coordinates = result.x * scale
    p1, p2 = _crossing(coordinates[:2], faces[0]), _crossing(coordinates[2:], faces[1])
    segments = [p1 - source, p2 - p1, target - p2]
    along_slowness = [ALONG @ seg / np.linalg.norm(seg) / c for seg, c in zip(segments, speeds)]
    residual = max(
        float(np.linalg.norm(along_slowness[i + 1] - along_slowness[i]) * speeds[0])
        for i in range(2)
    )
    incidence = float(np.arccos(segments[0] @ NORMAL / np.linalg.norm(segments[0])))
    return _path_time(coordinates, source, target, faces, speeds), incidence, residual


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
        "below a 6.5 mm, 2500 m/s slab tilted by 15 degrees in 1560 m/s tissue, the travel "
        "time of the 3D bent-ray model (the slowness integral along the traced ray) from 13 "
        "element positions of the 32 x 32 matrix, most of them offset in elevation, to three "
        "targets at 22 and 30 mm depth equals the refracted first-arrival time to within "
        "lambda/14 at 2 MHz, for every pair whose ray meets the slab below the critical angle, "
        "on the 0.25 mm acoustic grid"
    ),
    reference=(
        "Fermat's principle in three layers with tilted plane faces: least time over 3D paths "
        "of three straight segments, minimised numerically over the four in-face crossing "
        "coordinates and checked against Snell's law in vector form"
    ),
    metric="max over counted pairs of |traced travel time - first-arrival time| * 2 MHz [periods]",
    threshold=(
        "< 1/14 = 0.071 period (fixed in advance: the budget of E-FUS-021, E-FUS-023, E-FUS-026 "
        "and E-FUS-028)"
    ),
)
def test_e_fus_036_bent_ray3d_tilted_slab_time() -> None:
    soft = MaterialParams().grey
    cfg = BentRayConfig()
    speeds = np.array([soft.sound_speed, SLAB_SPEED, soft.sound_speed])
    faces = (SLAB_TOP, SLAB_TOP + SLAB_THICKNESS)
    references = np.empty((SOURCES.shape[0], TARGETS.shape[0]))
    counted = np.empty(references.shape, dtype=bool)
    for s, source in enumerate(SOURCES):
        for t, target in enumerate(TARGETS):
            reference, incidence, residual = _fermat(source, target, faces, speeds)
            assert residual < MAX_SNELL_RESIDUAL
            references[s, t] = reference
            counted[s, t] = incidence < np.arcsin(soft.sound_speed / SLAB_SPEED)
    values: dict[str, float] = {}
    for spacing in (SPACING, COARSE_FACTOR * SPACING):
        medium = slab_volume(
            _grid(spacing),
            Material(soft.sound_speed, soft.density),
            Material(SLAB_SPEED, soft.density),
            SLAB_TOP,
            SLAB_THICKNESS,
            alpha_power=1.1,
            normal=tuple(NORMAL),
        )
        rays = trace_bent_rays3d(
            medium, volume_maps(medium, cfg.layer_normal_scale), SOURCES, TARGETS, cfg
        )
        traced = (rays.travel_time - references) * FREQUENCY
        grid_value = (rays.eikonal_time - references) * FREQUENCY
        suffix = "" if spacing == SPACING else "_coarse_grid"
        values[f"max_abs_error_periods{suffix}"] = float(np.max(np.abs(traced[counted])))
        values[f"rms_error_periods{suffix}"] = float(np.sqrt(np.mean(traced[counted] ** 2)))
        values[f"grid_value_max_abs_error_periods{suffix}"] = float(
            np.max(np.abs(grid_value[counted]))
        )
    values["pairs_below_critical"] = int(counted.sum())
    worst = values["max_abs_error_periods"]
    report(EVAL_ID, values, passed=worst < MAX_ERROR_PERIODS)
