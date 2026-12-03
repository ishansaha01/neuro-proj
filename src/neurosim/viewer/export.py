"""Pack one saved run into the payload of the interactive viewer, and render the page.

The viewer is a display layer: every number it shows is computed here, by the same code the
figures use (`data.timecourse`, `common.palette`), or is a stored array of the run. The page
(`viewer.html`) only decodes, slices, averages over time and draws.

Encoding. Each array is stored little-endian, gzip-compressed (header time fixed at 0, so the
output is byte-identical for identical input) and base64-encoded. Head and plane maps are
quantised to 8 bits over their own range, which bounds the display error by half a step:
(max - min) / 510. Power Doppler and CBV series keep float32.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from neurosim.common.grid import Grid2D, Grid3D, PlaneSpec
from neurosim.common.palette import (
    BLUE,
    GREEN,
    INK,
    MAGNITUDE_COLORS,
    MUTED_INK,
    ORANGE,
    TASK_BAND,
    TISSUE_COLORS,
    VIOLET,
)
from neurosim.data.timecourse import regional_change, rest_images, task_blocks
from neurosim.data.types import (
    BEAMFORMER_TITLES,
    CLEAN_DAS,
    SKULL_CT,
    SKULL_DAS,
    SKULL_TRUE,
    TRUTH,
    TRUTH_TITLE,
    Scene,
    TrialSet,
)
from neurosim.head.plane import sample_plane
from neurosim.head.types import HeadVolume, PlaneMedium, Tissue

TEMPLATE_PATH = Path(__file__).with_name("viewer.html")
PAYLOAD_MARKER = "__NEUROSIM_PAYLOAD__"
# Beamformers in display order, each with its time-course colour.
_BEAMFORMER_ORDER = (CLEAN_DAS, SKULL_DAS, SKULL_CT, SKULL_TRUE)
SERIES_COLORS = {CLEAN_DAS: BLUE, SKULL_DAS: ORANGE, SKULL_CT: GREEN, SKULL_TRUE: VIOLET}
# Head magnitude maps: (field of HeadVolume, title, unit).
_HEAD_FIELDS = (
    ("sound_speed", "sound speed", "m/s"),
    ("density", "density", "kg/m³"),
    ("porosity", "skull porosity", "pore volume fraction"),
    ("cbv_baseline", "baseline CBV", "blood volume fraction"),
    ("activation", "activation pattern", "task response weight"),
)
_M_TO_MM = 1.0e3


def encode_array(values: np.ndarray) -> dict[str, Any]:
    """Encode a uint8, uint32 or float32 array as {shape, dtype, data}; `data` is base64 of
    gzip of the C-order little-endian bytes. uint32 holds mesh vertex indices (`scene3d`)."""
    if values.dtype not in (np.uint8, np.uint32, np.float32):
        raise TypeError(f"only uint8, uint32 and float32 arrays are encoded, got {values.dtype}")
    raw = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<")).tobytes()
    packed = gzip.compress(raw, compresslevel=9, mtime=0)
    return {
        "shape": list(values.shape),
        "dtype": values.dtype.name,
        "data": base64.b64encode(packed).decode("ascii"),
    }


def decode_array(encoded: dict[str, Any]) -> np.ndarray:
    """Inverse of `encode_array` (used by the tests; the page has its own decoder)."""
    raw = gzip.decompress(base64.b64decode(encoded["data"]))
    return np.frombuffer(raw, dtype=np.dtype(encoded["dtype"]).newbyteorder("<")).reshape(
        encoded["shape"]
    )


def quantize(values: np.ndarray, lo: float | None = None, hi: float | None = None) -> dict:
    """Quantise a map to 8 bits over [lo, hi] (default: its own range).

    Returns {lo, hi, q}: `q` is the encoded uint8 array; a value v is stored as
    round(255 (v - lo) / (hi - lo)), clipped to [0, 255], and read back as lo + q (hi - lo) / 255.
    """
    lo = float(np.min(values)) if lo is None else float(lo)
    hi = float(np.max(values)) if hi is None else float(hi)
    span = hi - lo
    if span > 0.0:
        scaled = np.rint((values.astype(np.float64) - lo) * (255.0 / span))
        steps = np.clip(scaled, 0, 255).astype(np.uint8)
    else:
        steps = np.zeros(values.shape, dtype=np.uint8)
    return {"lo": lo, "hi": hi, "q": encode_array(steps)}


def _extent(grid: Grid2D) -> tuple[float, float, float, float]:
    """(z_min, z_max, x_min, x_max) of a plane grid [m], to the outer pixel edges."""
    z, x = grid.axes()
    half = 0.5 * grid.spacing
    return z[0] - half, z[-1] + half, x[0] - half, x[-1] + half


def plane_outline(grid: Grid3D, plane: PlaneSpec, plane_grid: Grid2D) -> np.ndarray:
    """Corners of a plane grid's outer edge in fractional voxel indices of the head grid.

    Returns shape (4, 3): the corners (depth, lateral) = (min, min), (min, max), (max, max),
    (max, min), in that order, so consecutive rows are joined by an edge.
    """
    z_min, z_max, x_min, x_max = _extent(plane_grid)
    corners = [(z_min, x_min), (z_min, x_max), (z_max, x_max), (z_max, x_min)]
    points = np.array(
        [
            np.asarray(plane.origin)
            + lateral * np.asarray(plane.u_lateral)
            + depth * np.asarray(plane.u_depth)
            for depth, lateral in corners
        ]
    )
    return grid.world_to_index(points)


def plane_mismatches(head: HeadVolume, medium: PlaneMedium) -> int:
    """Number of plane pixels where `head`, cut by `head.plane.sample_plane` (the pipeline's own
    sampler), differs from a run's stored plane medium in tissue label, porosity or baseline CBV.

    Zero means the head is the run's head. These three fields are compared because the skull
    effect switches (`head.ablations.apply_skull_effects`) never change them; they change only
    sound speed, density and absorption. Comparison is exact: same code, same seed, same bits.
    """
    cut = sample_plane(head, medium.plane, medium.grid)
    differs = (
        (cut.labels != medium.labels)
        | (cut.porosity != medium.porosity)
        | (cut.cbv_baseline != medium.cbv_baseline)
    )
    return int(np.count_nonzero(differs))


def _grid2d(grid: Grid2D) -> dict[str, Any]:
    return {"shape": list(grid.shape), "spacing": grid.spacing, "origin": list(grid.origin)}


def _head_payload(head: HeadVolume, scene: Scene) -> dict[str, Any]:
    medium_grid = scene.medium_grid
    if medium_grid is None:
        raise ValueError("the run has no medium grid; re-run run_pipeline.py with this code")
    return {
        "grid": {
            "shape": list(head.grid.shape),
            "spacing": head.grid.spacing,
            "origin": list(head.grid.origin),
        },
        "labels": encode_array(head.labels.astype(np.uint8)),
        "tissues": [tissue.name.lower().replace("_", " ") for tissue in Tissue],
        "fields": [
            {"key": key, "title": title, "unit": unit, **quantize(getattr(head, key))}
            for key, title, unit in _HEAD_FIELDS
        ],
        # Outlines of the imaging plane (the simulated medium) and of the fUS pixel grid.
        "outlines": {
            "plane": plane_outline(head.grid, scene.plane, medium_grid).tolist(),
            "pixels": plane_outline(head.grid, scene.plane, scene.pixel_grid).tolist(),
        },
    }


def _plane_payload(
    scene: Scene, medium_true: PlaneMedium, medium_ct: PlaneMedium, stride: int
) -> dict[str, Any]:
    def thin(values: np.ndarray) -> np.ndarray:
        return values[::stride, ::stride]

    speed_lo = min(float(medium_true.sound_speed.min()), float(medium_ct.sound_speed.min()))
    speed_hi = max(float(medium_true.sound_speed.max()), float(medium_ct.sound_speed.max()))
    grid = medium_true.grid
    shown = Grid2D(shape=thin(medium_true.labels).shape, spacing=grid.spacing * stride,
                   origin=grid.origin)
    maps = [
        {"key": "sound_speed_true", "title": "true sound speed", "unit": "m/s",
         **quantize(thin(medium_true.sound_speed), speed_lo, speed_hi)},
        {"key": "sound_speed_ct", "title": "CT-derived sound speed", "unit": "m/s",
         **quantize(thin(medium_ct.sound_speed), speed_lo, speed_hi)},
    ]
    if scene.ct_hu is not None:
        maps.append({"key": "ct_hu", "title": "simulated CT", "unit": "HU",
                     **quantize(thin(scene.ct_hu))})
    return {
        "grid": _grid2d(shown),
        "labels": encode_array(thin(medium_true.labels).astype(np.uint8)),
        "maps": maps,
        "ct_r2": float(scene.meta["ct_sound_speed_r2"]),
    }


def _fus_payload(scene: Scene, trials: TrialSet) -> dict[str, Any]:
    shape = scene.pixel_grid.shape
    rest = rest_images(trials.amplitude)
    blood = {
        key: (trials.power_doppler[key] - scene.noise_floor[key].reshape(shape)).astype(
            np.float32
        )
        for key in _BEAMFORMER_ORDER
    }
    courses = [{"key": TRUTH, "title": TRUTH_TITLE, "color": INK,
                "values": regional_change(trials.cbv, scene.activation, rest).tolist()}]
    courses += [
        {"key": key, "title": BEAMFORMER_TITLES[key], "color": SERIES_COLORS[key],
         "values": regional_change(blood[key], scene.activation, rest).tolist()}
        for key in _BEAMFORMER_ORDER
    ]
    return {
        "grid": _grid2d(scene.pixel_grid),
        "time": trials.time.tolist(),
        "label": trials.label.astype(int).tolist(),
        "amplitude": trials.amplitude.astype(float).tolist(),
        "blocks": task_blocks(trials.time, trials.label),
        "cbv": encode_array(trials.cbv.astype(np.float32)),
        "cbv_baseline": encode_array(scene.cbv_baseline.astype(np.float32)),
        "activation": encode_array(scene.activation.astype(np.float32)),
        "brain_mask": encode_array(scene.brain_mask.astype(np.uint8)),
        "beamformers": [
            {"key": key, "title": BEAMFORMER_TITLES[key], "color": SERIES_COLORS[key],
             "blood": encode_array(blood[key])}
            for key in _BEAMFORMER_ORDER
        ],
        "courses": courses,
        "fidelity": trials.fidelity,
    }


def build_payload(
    head: HeadVolume,
    scene: Scene,
    trials: TrialSet,
    medium_true: PlaneMedium,
    medium_ct: PlaneMedium,
    provenance: dict[str, Any],
    plane_stride: int = 2,
) -> dict[str, Any]:
    """Everything the viewer shows, as JSON-ready values.

    head: the run's ground-truth head (regenerated from the run's config and seed).
    scene, trials: the run (`data.io.load_run`).
    medium_true, medium_ct: the run's plane media (`run_pipeline.py --save-media`).
    provenance: text shown in the page header (seed, commits, config hash, ...).
    plane_stride: keep every n-th pixel of the plane media along each axis.
    """
    if plane_stride < 1:
        raise ValueError(f"plane_stride must be at least 1, got {plane_stride}")
    return {
        "provenance": provenance,
        "palette": {
            "tissue": list(TISSUE_COLORS),
            "magnitude": list(MAGNITUDE_COLORS),
            "ink": INK,
            "muted_ink": MUTED_INK,
            "task_band": TASK_BAND,
        },
        "mm_per_m": _M_TO_MM,
        "head": _head_payload(head, scene),
        "plane": _plane_payload(scene, medium_true, medium_ct, plane_stride),
        "fus": _fus_payload(scene, trials),
    }


def render_html(payload: dict[str, Any], template_path: Path = TEMPLATE_PATH) -> str:
    """A page template (default: the run viewer) with `payload` embedded.

    The payload sits in a JSON script element; "</" is escaped so no string in it can end
    that element early.
    """
    template = template_path.read_text(encoding="utf-8")
    if template.count(PAYLOAD_MARKER) != 1:
        raise ValueError(f"{template_path} must contain {PAYLOAD_MARKER} exactly once")
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return template.replace(PAYLOAD_MARKER, text)
