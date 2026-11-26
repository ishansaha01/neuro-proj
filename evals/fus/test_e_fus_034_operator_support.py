"""E-FUS-034: the support box of the sparse 3D operator keeps at least 99 % of the image energy.

The 3D point-spread operator keeps an entry (pixel p, source s) only where s lies within
`OperatorSupportConfig` of p (`fus.operators3d`). This eval measures, for single scatterers,
which fraction of the energy of their full image the default box keeps.

Reference: the full image of each scatterer, synthesised and beamformed without any support
(`synthesis3d.channel_spectra_3d`, `beamform3d.beamform_3d`) on a pixel grid that reaches
8 mm beyond the box laterally and 4 mm axially; its energy over the whole grid is the
denominator. Energy conservation is the principle: the dropped energy is what the box loses.

Set-up: the default 32 x 32 matrix at 2 MHz (D-024), the 3 x 3 tilts over +-10 degrees, 96
frequencies, the default receive aperture (whole array, boxcar), 1 mm pixels (the CBV grid of
D-024) from -12 to 12 mm laterally and in elevation and 24 to 36 mm in depth; six scatterers
off the pixel nodes within 3 mm of (0, 0, 30) mm. Three media and beamformers, the three
kinds of operator a 3D scene needs:

- water, conventional DAS;
- a flat 6.5 mm slab at 2500 m/s with cortical-bone density, top face 7 mm deep, in
  1560 m/s tissue (the `bent_ray3d` bank on a 0.5 mm grid), conventional DAS (uncorrected);
- the same slab, beamformed with the slab's own bank (corrected).
"""

from __future__ import annotations

import numpy as np

from neurosim.common.constants import C_REF
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.beamform3d import beamform_3d, make_beamformer_3d
from neurosim.fus.config import OperatorSupportConfig
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.synthesis3d import channel_spectra_3d
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank, VolumeScatterers
from neurosim.head.materials import MaterialParams

EVAL_ID = "E-FUS-034"
TRANSDUCER = MatrixTransducer(
    n_x=32, n_y=32, pitch=0.77e-3, element_size=0.9 * 0.77e-3, center_frequency=2.0e6,
    fractional_bandwidth=0.6,
)
TILTS = (-10.0, 0.0, 10.0)  # [degrees]
SEQUENCE = PlaneWaveSequence(
    angles_deg=tuple(a for a in TILTS for _ in TILTS),
    frame_rate=500.0,
    n_frames=1,
    elevation_angles_deg=tuple(b for _ in TILTS for b in TILTS),
)
N_FREQUENCIES = 96  # the 26 x 26 x 14 mm ROI needs at least 81 (fus.window)
PIXELS = Grid3D((25, 25, 13), 1.0e-3, (-12.0e-3, -12.0e-3, 24.0e-3))
ROI = Grid3D((27, 27, 15), 1.0e-3, (-13.0e-3, -13.0e-3, 23.0e-3))
MEDIUM_SPACING = 0.5e-3  # [m]
SOURCES = np.array(
    [
        [0.31, -0.22, 30.13], [2.47, 1.36, 29.41], [-1.73, 2.18, 31.27],
        [-2.6, -2.4, 29.8], [1.1, -2.9, 30.6], [2.9, 2.7, 30.9],
    ]
) * 1e-3
MIN_KEPT = 0.99


def _slab_bank() -> RayBank:
    """`bent_ray3d` bank of the flat slab on the 0.5 mm medium grid."""
    materials = MaterialParams()
    n_lateral = int(round(29.0e-3 / MEDIUM_SPACING)) + 1
    grid = Grid3D(
        (n_lateral, n_lateral, int(round(37.0e-3 / MEDIUM_SPACING)) + 1),
        MEDIUM_SPACING,
        (-14.5e-3, -14.5e-3, 0.0),
    )
    top = (round(7.0e-3 / MEDIUM_SPACING) - 0.5) * MEDIUM_SPACING
    medium = slab_volume(
        grid,
        Material(materials.grey.sound_speed, materials.grey.density),
        Material(2500.0, materials.skull.rho_bone),
        top,
        6.5e-3,
        alpha_power=1.1,
    )
    return bent_ray3d_bank(medium, TRANSDUCER, ROI, BentRayConfig())


@eval_case(
    id=EVAL_ID,
    claim=(
        "for single scatterers near 30 mm imaged through the 32 x 32 matrix at 2 MHz on the 1 mm "
        "pixel grid, the default support box of the sparse 3D operator (4 mm laterally and in "
        "elevation, 2 mm axially) keeps at least 99 % of the energy of the scatterer's full "
        "image, in water with conventional DAS and through a flat bone-like slab with "
        "conventional and with slab-corrected DAS"
    ),
    reference=(
        "the full image of each scatterer from synthesis and beamforming without a support, on a "
        "grid reaching 8 mm beyond the box laterally and 4 mm axially (energy conservation: the "
        "dropped energy is the full-image energy outside the box)"
    ),
    metric="min over media and scatterers of (image energy inside the box / full image energy)",
    threshold=(
        ">= 0.99 (fixed in advance: ARCHITECTURE section 5.1 and D-024 budget 1 % of dropped "
        "energy for the sparse operator)"
    ),
)
def test_e_fus_034_operator_support() -> None:
    freqs = band_frequencies(TRANSDUCER, N_FREQUENCIES, 20.0)
    support = OperatorSupportConfig()
    half = np.array([support.half_lateral, support.half_elevation, support.half_axial])
    water = RayBank.homogeneous(TRANSDUCER, ROI, C_REF)
    slab = _slab_bank()
    cases = {
        "water": (water, water),
        "slab_uncorrected": (slab, water),
        "slab_corrected": (slab, slab),
    }
    pixels = PIXELS.coords().reshape(-1, 3)
    inside = np.all(np.abs(pixels[None, :, :] - SOURCES[:, None, :]) <= half, axis=-1)
    values: dict[str, float] = {}
    worst = 1.0
    for name, (bank, model) in cases.items():
        spectra = np.stack(
            [
                channel_spectra_3d(bank, freqs, VolumeScatterers(source[None], np.ones(1)), SEQUENCE)
                for source in SOURCES
            ]
        )
        images = beamform_3d(make_beamformer_3d(PIXELS, model, freqs, SEQUENCE), spectra)
        energy = np.abs(images.reshape(SOURCES.shape[0], -1)) ** 2
        kept = (energy * inside).sum(axis=1) / energy.sum(axis=1)
        peak_offset = np.linalg.norm(pixels[np.argmax(energy, axis=1)] - SOURCES, axis=1)
        values[f"min_kept_{name}"] = float(kept.min())
        values[f"mean_kept_{name}"] = float(kept.mean())
        values[f"max_peak_offset_mm_{name}"] = float(peak_offset.max() * 1e3)
        worst = min(worst, float(kept.min()))
    values["min_kept"] = worst
    report(EVAL_ID, values, passed=worst >= MIN_KEPT)
