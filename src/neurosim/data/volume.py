"""One 3D run: head -> probe frame -> volume media -> ray banks -> 3D operators -> image series.

The 3D counterpart of `data.scene` and `data.trials` (ROADMAP D-024, step 6), at statistical
fidelity only (D-027):

    head -> probe frame (`head.plane.default_frame` moved by `cfg.probe`)
         -> true volume medium (skull-effect switches applied), skull removed, CT-derived
         -> bent-ray banks of the three (`fus.backends.bent_ray3d`) on a ROI around the voxels
         -> beamformer per key of `data.types.BEAMFORMERS` (`fus.beamform3d`)
         -> dense power Doppler operator per key (`fus.operators3d`, support box covering the
            whole voxel grid, so the displaced image of uncorrected beamforming is kept)
         -> noise floor (3D nominal blood echo, `fus.noise`) and independent-frame counts
            (`fus.speckle`, 3D flow correlation) per key
         -> CBV series and statistical power Doppler series (`data.trials`).

Beamformer keys and banks are those of `data.scene.beamformer_banks`: `skull_das`,
`skull_ct` and `skull_true` image the true-skull data, beamformed with the homogeneous, the
CT-derived and the true-skull bank; `clean_das` images the skull-removed data with the
homogeneous bank.

The CT in 3D (ROADMAP D-028): the whole head is scanned once, axial slice by axial slice
(`ct.simulate.simulate_ct`, every slice of the head grid), as a patient's head CT is; the
CT-derived medium interpolates its CT numbers at the medium nodes, and the page shows it.

Seed streams: those of `head.generate.generate_head`, `ct_photon_noise`, `ct_hu_mapping`
(sampled mapping), `cbv` (block gains) and `speckle_statistical`, as in 2D.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from neurosim.common.config import config_hash, field, to_dict
from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D, ProbeFrame, frame_points, sample_volume
from neurosim.common.seeding import SeedTree
from neurosim.ct.config import CtConfig
from neurosim.ct.simulate import simulate_ct
from neurosim.ct.types import CtVolume
from neurosim.data.config import TrialConfig
from neurosim.data.ct_prior import CtPriorConfig, ct_medium_maps, prior_hu_mapping
from neurosim.data.timecourse import regional_change, rest_images
from neurosim.data.trials import image_times, statistical_images, task_amplitude
from neurosim.data.types import BEAMFORMERS, CLEAN_DAS, SKULL_CT, SKULL_DAS, SKULL_TRUE
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.beamform3d import make_beamformer_3d
from neurosim.fus.config import (
    BeamformingConfig,
    DopplerConfig,
    FrequencyGridConfig,
    NoiseConfig,
    OperatorSupportConfig,
    default_matrix_transducer,
)
from neurosim.fus.noise import nominal_blood_echo_power_3d, noise_variance_for_power
from neurosim.fus.operators import pd_operator
from neurosim.fus.operators3d import psf_operator_3d
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.speckle import cell_flow_correlation_3d, pixel_independent_frames
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank
from neurosim.head.ablations import apply_skull_effects, remove_skull
from neurosim.head.cbv import cbv_at, task_labels
from neurosim.head.config import HeadConfig
from neurosim.head.generate import generate_head
from neurosim.head.materials import brain_mask
from neurosim.head.plane import default_frame, sample_frame
from neurosim.head.types import HeadVolume, SkullEffects, Tissue, VolumeMedium

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VoxelGridConfig:
    """The 3D fUS voxel grid in the probe frame, centred on the probe axis."""

    shape: tuple[int, int, int] = field(
        (17, 17, 17), ge=1, doc="voxels along x (lateral), y (elevation), z (depth)"
    )
    spacing: float = field(
        1.0e-3,
        gt=0.0,
        doc="voxel size [m]; 1 mm as the 2D demo's pixels (D-027: the fastest grid that "
        "resolves a cortical activation)",
    )
    first_depth: float = field(
        12.0e-3, gt=0.0, doc="depth of the first voxel centre below the array face [m]"
    )

    def grid(self) -> Grid3D:
        """The voxel grid (probe frame)."""
        nx, ny, _ = self.shape
        half = (-0.5 * (nx - 1) * self.spacing, -0.5 * (ny - 1) * self.spacing)
        return Grid3D(self.shape, self.spacing, (*half, self.first_depth))


@dataclass(frozen=True)
class ProbePose3DConfig:
    """Offsets of the matrix probe from `head.plane.default_frame` (array centred over the
    target, its face 2 mm from the scalp: `head.probe.standoff`)."""

    lateral_shift: float = field(0.0, doc="shift of the array centre along its x axis [m]")
    elevation_shift: float = field(0.0, doc="shift of the array centre along its y axis [m]")
    tilt_lateral_deg: float = field(
        0.0, gt=-30.0, lt=30.0,
        doc="rotation about the array's y axis [degrees]; positive turns depth towards +x",
    )
    tilt_elevation_deg: float = field(
        0.0, gt=-30.0, lt=30.0,
        doc="rotation about the array's x axis [degrees]; positive turns depth towards +y",
    )


def probe_frame(head: HeadVolume, cfg: "VolumeRunConfig") -> ProbeFrame:
    """The probe frame of a 3D run: the default frame moved by `cfg.probe` (shifts first,
    then the two tilts about the shifted centre)."""
    frame = default_frame(head, cfg.head)
    x, y, z = (np.asarray(v, dtype=np.float64) for v in
               (frame.u_lateral, frame.u_elevation, frame.u_depth))
    origin = (np.asarray(frame.origin) + cfg.probe.lateral_shift * x
              + cfg.probe.elevation_shift * y)
    a = math.radians(cfg.probe.tilt_lateral_deg)
    x, z = math.cos(a) * x - math.sin(a) * z, math.cos(a) * z + math.sin(a) * x
    b = math.radians(cfg.probe.tilt_elevation_deg)
    y, z = math.cos(b) * y - math.sin(b) * z, math.cos(b) * z + math.sin(b) * y
    return ProbeFrame(tuple(origin), tuple(x), tuple(y), tuple(z))


def matrix_transducer(cfg: "VolumeRunConfig") -> MatrixTransducer:
    """The run's matrix probe at its operating frequency
    (`fus.config.default_matrix_transducer`)."""
    return default_matrix_transducer(cfg.center_frequency)


@dataclass(frozen=True)
class VolumeRunConfig:
    """Seed-independent description of one 3D run (module docstring)."""

    head: HeadConfig = field(default_factory=HeadConfig, doc="Ground-truth head.")
    ct: CtConfig = field(default_factory=CtConfig, doc="CT scan and HU -> acoustics constants.")
    ct_prior: CtPriorConfig = field(
        default_factory=CtPriorConfig,
        doc="Choice of HU mapping (`hu_mapping`); the slab settings are not used, since the "
        "whole head is scanned.",
    )
    effects: SkullEffects = field(
        default_factory=SkullEffects, doc="Skull-effect switches (ROADMAP D-005)."
    )
    ct_model_delays_only: bool = field(
        False,
        doc="the CT skull model enters by its travel times only (`RayBank.delay_only`): the "
        "CT-corrected beamformer and the CT-predicted operators ignore its amplitudes and "
        "absorption, as the 2D reconstruction does (ROADMAP D-023, D-037). False: the full "
        "CT-derived bank",
    )
    center_frequency: float = field(
        2.0e6, gt=0.0,
        doc="ultrasound operating frequency [Hz]; the probe's geometry is fixed at its 2 MHz "
        "design (higher: finer resolution, more skull loss, grating lobes when steering). "
        "Changing it may need more `frequencies.n_frequencies` (the run checks the window)",
    )
    probe: ProbePose3DConfig = field(
        default_factory=ProbePose3DConfig, doc="probe position and tilt on the scalp"
    )
    tilts_deg: tuple[float, ...] = field(
        (-10.0, 0.0, 10.0),
        doc="plane-wave tilts [degrees], used along x and along y (all pairs are fired)",
    )
    frame_rate: float = field(500.0, gt=0.0, doc="compounded frame rate [Hz], as in 2D")
    n_frames: int = field(200, ge=1, doc="compounded frames per power Doppler image, as in 2D")
    frequencies: FrequencyGridConfig = field(
        default_factory=lambda: FrequencyGridConfig(n_frequencies=100),
        doc="frequency grid; the default ROI needs at least 100 (fus.window)",
    )
    voxels: VoxelGridConfig = field(default_factory=VoxelGridConfig, doc="fUS voxel grid.")
    roi_margin: float = field(
        1.0e-3, gt=0.0, doc="ray-bank ROI reach beyond the outer voxel centres [m]"
    )
    medium_spacing: float = field(
        0.5e-3,
        gt=0.0,
        doc="acoustic grid of the volume media [m]; 0.5 mm, the head's default voxel "
        "(D-027; E-FUS-036 bounds its travel-time error)",
    )
    medium_margin: float = field(
        1.5e-3, ge=0.0, doc="medium beyond the aperture and the ROI [m]"
    )
    beamforming: BeamformingConfig = field(
        default_factory=BeamformingConfig, doc="receive aperture"
    )
    noise: NoiseConfig = field(
        default_factory=lambda: NoiseConfig(electronic_snr_db=20.0),
        doc="electronic noise; 20 dB as the 2D demo (configs/run_demo.yaml)",
    )
    doppler: DopplerConfig = field(
        default_factory=DopplerConfig, doc="effective-frame override of the statistical tier"
    )
    bent_ray: BentRayConfig = field(default_factory=BentRayConfig, doc="3D ray backend")
    trials: TrialConfig = field(default_factory=TrialConfig, doc="image series")

    def __post_init__(self) -> None:
        if self.ct.hu_mapping.alpha_power != self.head.materials.alpha_power:
            raise ValueError("ct.hu_mapping.alpha_power must equal head.materials.alpha_power")
        if self.trials.image_interval < self.n_frames / self.frame_rate:
            raise ValueError("trials.image_interval is shorter than one Doppler ensemble")


@dataclass(frozen=True)
class VolumeScene:
    """The static part of a 3D run; the fields `data.trials.statistical_images` reads have
    the names of `data.types.Scene`. Arrays on the voxel grid are [ix, iy, iz]."""

    frame: ProbeFrame
    pixel_grid: Grid3D
    cell_volume: float
    cbv_baseline: np.ndarray
    activation: np.ndarray
    brain_mask: np.ndarray
    operators: dict[str, np.ndarray]
    noise_floor: dict[str, np.ndarray]
    effective_frames: dict[str, np.ndarray]
    noise_frames: float
    meta: dict[str, Any]


@dataclass(frozen=True)
class VolumeExtras:
    """By-products: the media, the CT numbers on the medium grid, the whole-head CT, and the
    ray banks (`skull`, `clean`, `ct`, `homogeneous`) with the frequencies and transmits, for
    operators beyond the run's four (`dense_pd_operator`)."""

    head: HeadVolume
    medium: VolumeMedium
    medium_ct: VolumeMedium
    ct_hu: np.ndarray
    ct: CtVolume
    transducer: MatrixTransducer
    banks: dict[str, RayBank]
    freqs: np.ndarray
    sequence: PlaneWaveSequence


@dataclass(frozen=True)
class VolumeTrials:
    """The image series of a 3D run (as `data.types.TrialSet`, volumes [n, ix, iy, iz])."""

    time: np.ndarray
    amplitude: np.ndarray
    label: np.ndarray
    cbv: np.ndarray
    power_doppler: dict[str, np.ndarray]


def subject_medium_3d(head: HeadVolume, frame: ProbeFrame, grid: Grid3D,
                      cfg: VolumeRunConfig) -> VolumeMedium:
    """The medium of a subject on `grid`: the head sampled in the probe frame, with the
    skull effects of `cfg` (the true medium the analysis scripts compare against)."""
    return apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)


def sequence_3d(cfg: VolumeRunConfig) -> PlaneWaveSequence:
    """Every pair of the tilts along x and y."""
    tilts = cfg.tilts_deg
    return PlaneWaveSequence(
        angles_deg=tuple(a for a in tilts for _ in tilts),
        frame_rate=cfg.frame_rate,
        n_frames=cfg.n_frames,
        elevation_angles_deg=tuple(b for _ in tilts for b in tilts),
    )


def roi_grid(cfg: VolumeRunConfig) -> Grid3D:
    """Ray-bank ROI: the voxel grid widened by `roi_margin`, at the voxel spacing."""
    voxels = cfg.voxels.grid()
    steps = math.ceil(cfg.roi_margin / voxels.spacing - 1e-9)
    origin = np.asarray(voxels.origin) - steps * voxels.spacing
    shape = tuple(n + 2 * steps for n in voxels.shape)
    return Grid3D(shape, voxels.spacing, tuple(origin))


def medium_grid_3d(cfg: VolumeRunConfig, transducer: MatrixTransducer) -> Grid3D:
    """Acoustic grid: from the array face (z = 0) to `medium_margin` below the ROI,
    symmetric in x and y, reaching `medium_margin` beyond the aperture and the ROI."""
    roi = roi_grid(cfg)
    spacing = cfg.medium_spacing
    roi_x, roi_y, roi_z = roi.axes()
    half_aperture = 0.5 * max(transducer.n_x, transducer.n_y) * transducer.pitch
    half_width = max(half_aperture, abs(roi_x[0]), abs(roi_x[-1]), abs(roi_y[0]), abs(roi_y[-1]))
    n_half = math.ceil((half_width + cfg.medium_margin) / spacing - 1e-9)
    n_depth = math.ceil((roi_z[-1] + cfg.medium_margin) / spacing - 1e-9) + 1
    return Grid3D(
        (2 * n_half + 1, 2 * n_half + 1, n_depth), spacing, (-n_half * spacing,) * 2 + (0.0,)
    )


def whole_head_ct(
    head: HeadVolume, cfg: VolumeRunConfig, tree: SeedTree, n_workers: int
) -> CtVolume:
    """CT of every axial slice of the head (`ct.simulate.simulate_ct`), in the head frame."""
    scan = dataclasses.replace(cfg.ct, slab_z_from_center=None)
    return simulate_ct(head, scan, tree, n_workers)


def ct_volume_medium(
    ct: CtVolume,
    frame: ProbeFrame,
    grid: Grid3D,
    cfg: VolumeRunConfig,
    tree: SeedTree,
) -> tuple[VolumeMedium, np.ndarray, dict[str, Any]]:
    """CT-derived volume medium on a probe-frame `grid`: the whole-head CT interpolated
    trilinearly at the medium nodes, mapped to acoustics (`data.ct_prior.ct_medium_maps`).

    Returns (medium, HU on `grid` [HU] float32, CT metadata).
    """
    hu = sample_volume(ct.hu, ct.grid, frame_points(frame, grid), order=1, fill=np.nan)
    if np.any(np.isnan(hu)):
        raise ValueError("the medium box reaches outside the CT volume")
    hu = hu.astype(np.float32)
    mapping = prior_hu_mapping(cfg.ct, cfg.ct_prior, tree)
    maps = ct_medium_maps(
        hu, mapping, cfg.ct.hu_mapping.alpha_power, cfg.ct.hu_mapping.bone_threshold_hu, 3
    )
    meta = {"ct_shape": list(ct.grid.shape), "ct_spacing": ct.grid.spacing,
            "hu_mapping": dataclasses.asdict(mapping)}
    return VolumeMedium(grid=grid, frame=frame, **maps), hu, meta


def _check_array_outside_head(medium: VolumeMedium, transducer: MatrixTransducer) -> None:
    """Raise if an element centre (z = 0) lies inside the head."""
    labels = sample_volume(medium.labels, medium.grid, transducer.element_positions(), order=0)
    if np.any(labels != Tissue.BACKGROUND):
        raise ValueError("the array face touches the head: increase head.probe.standoff")


def dense_pd_operator(
    bank: RayBank,
    model_bank: RayBank,
    freqs: np.ndarray,
    voxels: Grid3D,
    sequence: PlaneWaveSequence,
    beamforming: BeamformingConfig,
    beamformer: Any = None,
) -> np.ndarray:
    """Dense power Doppler operator from the voxels (as sources) to the voxels (as pixels):
    data through `bank`, beamformed with `model_bank` (D-027). float32, (n_voxels, n_voxels)."""
    extent = np.asarray(voxels.shape) * voxels.spacing
    dense = OperatorSupportConfig(*(float(e) for e in extent))
    psf = psf_operator_3d(
        bank, model_bank, freqs, voxels, voxels.coords().reshape(-1, 3), sequence, beamforming,
        dense, beamformer,
    )
    return np.asarray(pd_operator(psf).todense(), dtype=np.float32)


def build_volume_scene(
    cfg: VolumeRunConfig,
    tree: SeedTree,
    head: Optional[HeadVolume] = None,
    n_workers: int = 1,
) -> tuple[VolumeScene, VolumeExtras]:
    """Build the static part of a 3D run (module docstring).

    head: the head of `cfg.head` and `tree`, if already generated; None = generate it.
    n_workers: processes for the CT scan (does not change the result).
    """
    transducer = matrix_transducer(cfg)
    sequence = sequence_3d(cfg)
    freqs = band_frequencies(
        transducer, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db
    )
    voxels, roi = cfg.voxels.grid(), roi_grid(cfg)
    if head is None:
        head = generate_head(cfg.head, tree)
    frame = probe_frame(head, cfg)
    grid = medium_grid_3d(cfg, transducer)
    logger.info("medium grid %s, ROI %s, voxels %s", grid.shape, roi.shape, voxels.shape)
    truth = sample_frame(head, frame, grid, getattr(head, "materials", None))
    _check_array_outside_head(truth, transducer)
    on_voxels = sample_frame(head, frame, voxels, getattr(head, "materials", None))
    ct = whole_head_ct(head, cfg, tree, n_workers)
    logger.info("whole-head CT %s done", ct.grid.shape)
    medium_ct, ct_hu, ct_meta = ct_volume_medium(ct, frame, grid, cfg, tree)

    medium = apply_skull_effects(truth, cfg.effects)
    bank_skull = bent_ray3d_bank(medium, transducer, roi, cfg.bent_ray)
    bank_clean = bent_ray3d_bank(remove_skull(truth), transducer, roi, cfg.bent_ray)
    bank_ct = bent_ray3d_bank(medium_ct, transducer, roi, cfg.bent_ray)
    if cfg.ct_model_delays_only:
        bank_ct = bank_ct.delay_only()
    homogeneous = RayBank.homogeneous(transducer, roi, C_REF)
    banks = {
        SKULL_DAS: (bank_skull, homogeneous),
        SKULL_CT: (bank_skull, bank_ct),
        SKULL_TRUE: (bank_skull, bank_skull),
        CLEAN_DAS: (bank_clean, homogeneous),
    }

    noise_variance = 0.0
    if cfg.noise.electronic_noise:
        power = nominal_blood_echo_power_3d(bank_skull, freqs, sequence, cfg.noise.cbv_reference)
        noise_variance = noise_variance_for_power(power, cfg.noise)
    sources = voxels.coords().reshape(-1, 3)
    beamformers: dict[int, Any] = {}
    operators, noise_floor = {}, {}
    for key, (bank, model_bank) in banks.items():
        beamformer = beamformers.get(id(model_bank))
        if beamformer is None:
            beamformer = make_beamformer_3d(voxels, model_bank, freqs, sequence, cfg.beamforming)
            beamformers[id(model_bank)] = beamformer
        operators[key] = dense_pd_operator(
            bank, model_bank, freqs, voxels, sequence, cfg.beamforming, beamformer
        )
        noise_floor[key] = (noise_variance * beamformer.noise_gain).reshape(-1).astype(np.float32)
        logger.info("operator %s done", key)

    forced = cfg.doppler.effective_frames
    if forced is not None:
        effective_frames = {
            key: np.full(voxels.n_voxels, forced, dtype=np.float32) for key in operators
        }
        noise_frames = float(forced)
    else:
        velocity = np.moveaxis(on_voxels.blood_velocity, 0, -1).reshape(-1, 3)
        correlation = cell_flow_correlation_3d(
            velocity, sources, transducer, sequence, cfg.beamforming, freqs, C_REF
        )
        effective_frames = {
            key: pixel_independent_frames(operator, on_voxels.cbv_baseline, correlation)
            for key, operator in operators.items()
        }
        noise_frames = float(sequence.n_frames)

    meta = {
        "config_hash": config_hash(cfg),
        "root_seed": tree.root_seed,
        "medium_grid": {"shape": list(grid.shape), "spacing": grid.spacing},
        "roi": {"shape": list(roi.shape), "spacing": roi.spacing},
        "n_frequencies": int(freqs.size),
        "noise_variance": noise_variance,
        "ct": ct_meta,
        "bank_meta": {"skull": bank_skull.meta, "clean": bank_clean.meta, "ct": bank_ct.meta},
        "effects": to_dict(cfg.effects),
    }
    scene = VolumeScene(
        frame=frame,
        pixel_grid=voxels,
        cell_volume=voxels.spacing**3,
        cbv_baseline=on_voxels.cbv_baseline,
        activation=on_voxels.activation,
        brain_mask=brain_mask(on_voxels.labels),
        operators=operators,
        noise_floor=noise_floor,
        effective_frames=effective_frames,
        noise_frames=noise_frames,
        meta=meta,
    )
    extras = VolumeExtras(
        head=head, medium=medium, medium_ct=medium_ct, ct_hu=ct_hu, ct=ct, transducer=transducer,
        banks={"skull": bank_skull, "clean": bank_clean, "ct": bank_ct, "homogeneous": homogeneous},
        freqs=freqs, sequence=sequence,
    )
    return scene, extras


def simulate_volume_trials(
    scene: VolumeScene, cfg: VolumeRunConfig, tree: SeedTree
) -> VolumeTrials:
    """CBV and statistical power Doppler series of a 3D scene (as `data.trials`)."""
    times = image_times(cfg)
    amplitude = task_amplitude(cfg, tree, times)
    cbv = cbv_at(scene.cbv_baseline, scene.activation, amplitude)
    power_doppler = statistical_images(scene, scene.cell_volume, cbv, tree)
    return VolumeTrials(
        time=times,
        amplitude=amplitude.astype(np.float32),
        label=task_labels(cfg.head.task, times),
        cbv=cbv,
        power_doppler=power_doppler,
    )


def blood_to_noise(power_doppler: np.ndarray, noise_floor: np.ndarray) -> np.ndarray:
    """Power Doppler in units of its own electronic-noise floor: (PD - floor) / floor.

    Each beamformer normalises its image by its model's response to a unit scatterer
    (`fus.beamform3d`), which scales the blood signal and the noise of a voxel alike; where
    a skull model predicts little transmission that gain is large (the bright voxels of the
    CT-corrected images, ROADMAP change log of 2 Dec). This ratio cancels the gain exactly,
    so the four beamformers are on one physical scale: the blood power over the noise power
    of the voxel.

    power_doppler: images, shape (n, nx, ny, nz) or (nx, ny, nz); noise_floor: (n_voxels,).
    """
    floor = noise_floor.reshape(power_doppler.shape[-3:]).astype(np.float64)
    if np.any(floor <= 0.0):
        raise ValueError("the noise floor must be positive (electronic noise on)")
    return (power_doppler.astype(np.float64) - floor) / floor


def activation_courses(
    activation: np.ndarray,
    noise_floor: dict[str, np.ndarray],
    amplitude: np.ndarray,
    cbv: np.ndarray,
    power_doppler: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Fractional change of the activated region per beamformer (of `blood_to_noise`), and of
    the true CBV (`data.timecourse.regional_change`).

    activation: task response pattern on the voxels, (nx, ny, nz); noise_floor: (n_voxels,)
    per key; amplitude: true response per image, (n,); cbv and power_doppler: (n, nx, ny, nz).
    """
    rest = rest_images(amplitude)
    courses = {"truth": regional_change(cbv, activation, rest)}
    for key in BEAMFORMERS:
        blood = blood_to_noise(power_doppler[key], noise_floor[key])
        courses[key] = regional_change(blood, activation, rest)
    return courses


__all__ = [
    "VolumeExtras",
    "VolumeRunConfig",
    "VolumeScene",
    "VolumeTrials",
    "VoxelGridConfig",
    "activation_courses",
    "blood_to_noise",
    "build_volume_scene",
    "ct_volume_medium",
    "dense_pd_operator",
    "matrix_transducer",
    "probe_frame",
    "ProbePose3DConfig",
    "whole_head_ct",
    "medium_grid_3d",
    "roi_grid",
    "sequence_3d",
    "simulate_volume_trials",
    "subject_medium_3d",
]
