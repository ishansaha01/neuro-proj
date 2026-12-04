"""The noise lab: re-draw a 3D run's image series under other noise and environment settings,
without simulating the sound again (ROADMAP D-031).

The expected power Doppler image of every series is linear in the blood volume:
`E[PD] = H @ (cbv * cell_volume) + floor` (`data.volume`, `fus.acquire`). So a few basis
images per series, `H` applied to fixed blood patterns, rebuild the expected image of any
blood volume that is a combination of those patterns:

    cbv(x, t) = g(t) * [rest(x) + a(t) task(x) + sum_k s_k(t) pattern_k(x)]

with `rest` the resting blood volume, `task` = rest * activation (the task's patch), and
`pattern_k` = rest * (a smooth random field k) for spontaneous fluctuations away from the
task. The factors `a(t)` (the task response), `g(t)` (cardiac and respiratory pulsation) and
`s_k(t)` (spontaneous fluctuations) are the tunable parts; the ground truth is that same
`cbv(x, t)`. On top of the expected images the lab applies rigid motion of the sensor's view,
the electronic noise and speckle of the statistical tier (`fus.acquire.draw_power_doppler`,
the run's own model), and a trailing average over images.

What each setting stands for (`LabParams`, defaults = the run as simulated):

- response strength, delay and block-to-block variability: the haemodynamic response;
- SNR offset: the electronic noise level, relative to the run's (`NoiseConfig`);
- acquisition time per image (the ensemble's duration): the blood rearranges over time, so
  both its independent frames and the noise frames scale with it (linear while the ensemble
  is long compared with the blood's decorrelation time, as here; `fus.speckle`). It cannot
  exceed the time between images;
- frame rate: more frames in the same time average the electronic noise more, but add no
  independent blood looks (the blood has not moved further), so only the noise frames scale;
  the blood's frames are capped by the noise frames;
- cardiac and respiratory pulsation: a global multiplicative CBV change, averaged over each
  ensemble (the image samples it once per image, so it aliases);
- spontaneous fluctuations: slow (AR(1)) changes of the blood volume in smooth random
  patterns, as in resting-state functional imaging;
- motion: rigid AR(1) displacement of what the sensor sees, the ground truth staying put;
- averaging: trailing mean over the last images (what a causal decoder may use);
- measurement noise off: every image is its expected value (no speckle, no electronic
  noise). No scanner can do this; it is the positive control of the pipeline: the images are
  then an exact linear function of the response, so a linear decoder must recover it, and
  what the reconstruction score still misses is the imaging system's blur and displacement.

The page (`viewer/scene3d.html`) implements the same model in JavaScript, with its own random
numbers; this module is its reference and serves sweeps from Python.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from neurosim.common.config import field
from neurosim.common.seeding import SeedTree
from neurosim.fus.acquire import draw_power_doppler

# Smooth random fields of the spontaneous fluctuations: number and smoothing [voxels].
N_PATTERNS = 3
_PATTERN_SMOOTHING_VOXELS = 2.0


@dataclass(frozen=True)
class LabParams:
    """Noise and environment settings of the lab (module docstring); defaults reproduce the
    run as simulated. Physiological defaults are 0 (off) because the run has none."""

    response_strength: float = field(
        0.2, ge=0.0, doc="peak fractional CBV change of the task patch (the run's default)"
    )
    response_delay: float = field(0.0, doc="extra delay of the response [s]")
    block_jitter: float = field(
        0.0, ge=0.0, doc="log standard deviation of the response gain from block to block"
    )
    snr_offset_db: float = field(
        0.0, doc="change of the electronic signal-to-noise ratio from the run's [dB]"
    )
    ensemble_duration_scale: float = field(
        1.0, gt=0.0,
        doc="acquisition time per image relative to the run's 0.4 s; at most the time between "
        "images over 0.4 s (2.5 at one image per second)",
    )
    frame_rate_scale: float = field(
        1.0, gt=0.0,
        doc="frame rate relative to the run's 500 Hz; about 5 is the most 9 tilted transmits "
        "allow at 30 mm depth (a 40 us round trip per transmit)",
    )
    cardiac_amplitude: float = field(
        0.0, ge=0.0, doc="CBV pulsation with the heartbeat, fraction; assumed, a few percent"
    )
    cardiac_rate: float = field(1.2, gt=0.0, doc="heart rate [Hz]")
    respiration_amplitude: float = field(
        0.0, ge=0.0, doc="CBV change with breathing, fraction; assumed, a few percent"
    )
    respiration_rate: float = field(0.25, gt=0.0, doc="breathing rate [Hz]")
    spontaneous_amplitude: float = field(
        0.0, ge=0.0, doc="rms fractional CBV change of each spontaneous pattern; assumed"
    )
    spontaneous_time: float = field(10.0, gt=0.0, doc="correlation time of those changes [s]")
    motion_rms: float = field(0.0, ge=0.0, doc="rms displacement of the sensor's view [mm]")
    motion_time: float = field(5.0, gt=0.0, doc="correlation time of the motion [s]")
    averaging: int = field(1, ge=1, doc="images in the trailing average")
    measurement_noise: bool = field(
        True, doc="speckle and electronic noise on; off = the positive control (module docstring)"
    )


@dataclass(frozen=True)
class LabRun:
    """One draw of the lab: the true CBV, the true task response a(t) and every series in
    units of its noise floor, all (n_images, n_voxels) except `response` (n_images,)."""

    truth: np.ndarray
    response: np.ndarray
    series: dict[str, np.ndarray]


def spontaneous_patterns(brain_mask: np.ndarray, tree: SeedTree) -> np.ndarray:
    """`N_PATTERNS` smooth random fields on the voxel grid, zero outside the brain, unit rms
    inside it, from the stream `spontaneous_fluctuations`; shape (N_PATTERNS, *grid)."""
    rng = tree.rng("spontaneous_fluctuations")
    mask = np.asarray(brain_mask, dtype=bool)
    patterns = []
    for _ in range(N_PATTERNS):
        field_k = gaussian_filter(rng.standard_normal(mask.shape), _PATTERN_SMOOTHING_VOXELS)
        field_k = np.where(mask, field_k, 0.0)
        rms = math.sqrt(float(np.mean(field_k[mask] ** 2))) if mask.any() else 1.0
        patterns.append(field_k / rms)
    return np.stack(patterns).astype(np.float32)


def blood_patterns(
    cbv_baseline: np.ndarray, activation: np.ndarray, patterns: np.ndarray
) -> dict[str, np.ndarray]:
    """The blood patterns the bases are made of, each flat (n_voxels,): `rest`, `task` and
    `pattern<k>` (module docstring)."""
    rest = np.asarray(cbv_baseline, dtype=np.float64)
    out = {"rest": rest.ravel(), "task": (rest * activation).ravel()}
    for k, pattern in enumerate(patterns):
        out[f"pattern{k}"] = (rest * pattern).ravel()
    return out


def sensor_bases(
    operator: np.ndarray, blood: dict[str, np.ndarray], cell_volume: float
) -> dict[str, np.ndarray]:
    """The expected blood power of each blood pattern through one series' operator:
    `H @ (pattern * cell_volume)`, float32, each (n_voxels,)."""
    return {
        name: (operator.astype(np.float64) @ (pattern * cell_volume)).astype(np.float32)
        for name, pattern in blood.items()
    }


def _ar1(rng: np.random.Generator, n: int, step: float, time_constant: float) -> np.ndarray:
    """Unit-variance AR(1) samples at spacing `step` with correlation time `time_constant`."""
    rho = math.exp(-step / time_constant)
    values = np.empty(n)
    values[0] = rng.standard_normal()
    for i in range(1, n):
        values[i] = rho * values[i - 1] + math.sqrt(1.0 - rho**2) * rng.standard_normal()
    return values


def _ensemble_average(rate: float, duration: float) -> float:
    """Mean of a unit sinusoid of frequency `rate` over a window `duration`, relative to its
    value at the window centre: sin(pi f T) / (pi f T)."""
    x = math.pi * rate * duration
    return math.sin(x) / x if x > 0.0 else 1.0


def trailing_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Mean of each row of a time series with the `width - 1` rows before it (fewer at the
    start, where there are not that many): what a causal observer has at each time.

    values: (n, ...), rows in time order; returns the same shape, float64.
    """
    values = np.asarray(values, dtype=np.float64)
    if width == 1:
        return values
    n = values.shape[0]
    cumulative = np.cumsum(np.concatenate([np.zeros_like(values[:1]), values]), axis=0)
    starts = np.maximum(np.arange(n) - width + 1, 0)
    count = (np.arange(n) + 1 - starts).reshape(n, *([1] * (values.ndim - 1)))
    return (cumulative[np.arange(n) + 1] - cumulative[starts]) / count


def lab_draw(
    truth_blood: dict[str, np.ndarray],
    bases: dict[str, dict[str, np.ndarray]],
    noise_floor: dict[str, np.ndarray],
    effective_frames: dict[str, np.ndarray],
    noise_frames: float,
    times: np.ndarray,
    response_shape: np.ndarray,
    onsets: tuple[float, ...],
    ensemble_duration: float,
    grid_shape: tuple[int, int, int],
    voxel_mm: float,
    params: LabParams,
    rng: np.random.Generator,
) -> LabRun:
    """One draw of every series under `params` (module docstring).

    truth_blood: `blood_patterns` of the run; bases: `sensor_bases` per series key;
    noise_floor, effective_frames: the run's, per key, (n_voxels,); noise_frames: the run's;
    times: image times [s]; response_shape: the run's task response a(t) divided by its
    peak setting, at `times`; onsets: task block onsets [s]; ensemble_duration: the run's
    frames per image / frame rate [s]; grid_shape, voxel_mm: the voxel grid.

    Raises ValueError if the acquisition time per image exceeds the time between images.
    """
    n = times.size
    step = float(times[1] - times[0]) if n > 1 else 1.0
    acquisition = ensemble_duration * params.ensemble_duration_scale
    if acquisition > step + 1e-9:
        raise ValueError(
            f"acquisition time per image {acquisition} s exceeds the time between images "
            f"{step} s"
        )
    shape = np.interp(times - params.response_delay, times, response_shape, left=0.0)
    blocks = np.searchsorted(np.asarray(onsets), times - params.response_delay, side="right")
    gains = np.exp(params.block_jitter * rng.standard_normal(len(onsets) + 1))
    gains[0] = 1.0  # before the first block there is no response to scale
    response = params.response_strength * gains[blocks] * shape
    duration = acquisition
    phases = rng.uniform(0.0, 2.0 * math.pi, 2)
    pulsation = (
        1.0
        + params.cardiac_amplitude * _ensemble_average(params.cardiac_rate, duration)
        * np.sin(2 * math.pi * params.cardiac_rate * times + phases[0])
        + params.respiration_amplitude * _ensemble_average(params.respiration_rate, duration)
        * np.sin(2 * math.pi * params.respiration_rate * times + phases[1])
    )
    pattern_names = sorted(name for name in truth_blood if name.startswith("pattern"))
    spontaneous = params.spontaneous_amplitude * np.stack(
        [_ar1(rng, n, step, params.spontaneous_time) for _ in pattern_names]
    )
    displacement = params.motion_rms * np.stack(
        [_ar1(rng, n, step, params.motion_time) for _ in range(3)], axis=1
    ) / voxel_mm

    def combine(parts: dict[str, np.ndarray]) -> np.ndarray:
        out = parts["rest"][None, :] + response[:, None] * parts["task"][None, :]
        for k, name in enumerate(pattern_names):
            out = out + spontaneous[k][:, None] * parts[name][None, :]
        return pulsation[:, None] * out

    truth = combine(truth_blood)
    snr_factor = 10.0 ** (-params.snr_offset_db / 10.0)
    series = {}
    for key, parts in bases.items():
        expected = combine({name: v.astype(np.float64) for name, v in parts.items()})
        if params.motion_rms > 0.0:
            expected = np.stack([
                shift(image.reshape(grid_shape), offset, order=1, mode="nearest").ravel()
                for image, offset in zip(expected, displacement)
            ])
        floor = noise_floor[key].astype(np.float64) * snr_factor
        frames = noise_frames * params.ensemble_duration_scale * params.frame_rate_scale
        blood_frames = np.clip(
            effective_frames[key] * params.ensemble_duration_scale, 1.0, frames
        )
        if params.measurement_noise:
            images = np.stack([
                draw_power_doppler(image, floor, blood_frames, frames, rng)
                for image in expected
            ])
        else:
            images = expected + floor  # the expected power Doppler image, E[PD] = b + f
        blood_to_noise = (images - floor) / floor
        series[key] = trailing_mean(blood_to_noise, params.averaging)
    return LabRun(truth=truth, response=response, series=series)


__all__ = [
    "N_PATTERNS",
    "LabParams",
    "LabRun",
    "blood_patterns",
    "lab_draw",
    "sensor_bases",
    "spontaneous_patterns",
    "trailing_mean",
]
