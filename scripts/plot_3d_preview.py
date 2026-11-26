"""Preview of the 3D imaging chain (ROADMAP D-024, Phase 6 steps 4-5): point targets in 3D.

Seven point scatterers near 30 mm depth, imaged by the default 32 x 32 matrix (2 MHz, 3 x 3
plane waves over +-10 degrees, 96 frequencies) in three cases: water with conventional DAS;
a flat 6.5 mm, 2500 m/s bone-like slab (top face 7 mm deep, in 1560 m/s tissue) with
conventional DAS; and the slab with the slab's own bank as the beamformer's model
(corrected). Each case is shown as maximum-intensity projections along depth, elevation and
lateral, on one dB scale. Deterministic: no random draws.

Cost on the Apple M5 Pro: about 2.5 min for the slab's `bent_ray3d` bank (1024 elements on a
0.5 mm grid of 2.3e5 nodes) and about 3 min per beamformed case (5733 pixels of 0.5 mm),
about 12 min in all; under 2 GB of memory.

    python scripts/plot_3d_preview.py --out results/figures/preview_3d_point_targets.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from neurosim.common.constants import C_REF  # noqa: E402
from neurosim.common.grid import Grid3D  # noqa: E402
from neurosim.common.io import git_commit  # noqa: E402
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank  # noqa: E402
from neurosim.fus.backends.config import BentRayConfig  # noqa: E402
from neurosim.fus.backends.phantoms import Material, slab_volume  # noqa: E402
from neurosim.fus.beamform3d import beamform_3d, make_beamformer_3d  # noqa: E402
from neurosim.fus.pulse import band_frequencies  # noqa: E402
from neurosim.fus.synthesis3d import channel_spectra_3d  # noqa: E402
from neurosim.fus.types import (  # noqa: E402
    MatrixTransducer,
    PlaneWaveSequence,
    RayBank,
    VolumeScatterers,
)
from neurosim.head.materials import MaterialParams  # noqa: E402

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
N_FREQUENCIES = 96  # the ROI below needs at least 81 (fus.window)
ROI = Grid3D((27, 27, 15), 1.0e-3, (-13.0e-3, -13.0e-3, 23.0e-3))
PIXELS = Grid3D((21, 21, 13), 0.5e-3, (-5.0e-3, -5.0e-3, 27.0e-3))
TARGETS = np.array(
    [[0, 0, 30], [3, 0, 30], [-3, 0, 30], [0, 3, 30], [0, -3, 30], [2, 2, 32], [-2, -2, 28]]
) * 1e-3  # [m]
MEDIUM_SPACING = 0.5e-3  # [m]
DYNAMIC_RANGE_DB = 40.0


def slab_bank() -> RayBank:
    """`bent_ray3d` bank of the flat slab on a 0.5 mm medium grid."""
    materials = MaterialParams()
    n_lateral = int(round(29.0e-3 / MEDIUM_SPACING)) + 1
    grid = Grid3D(
        (n_lateral, n_lateral, int(round(37.0e-3 / MEDIUM_SPACING)) + 1),
        MEDIUM_SPACING,
        (-14.5e-3, -14.5e-3, 0.0),
    )
    top = (round(7.0e-3 / MEDIUM_SPACING) - 0.5) * MEDIUM_SPACING  # on a cell face
    medium = slab_volume(
        grid,
        Material(materials.grey.sound_speed, materials.grey.density),
        Material(2500.0, materials.skull.rho_bone),
        top,
        6.5e-3,
        alpha_power=1.1,
    )
    return bent_ray3d_bank(medium, TRANSDUCER, ROI, BentRayConfig())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="output PNG")
    out = parser.parse_args().out
    commit = git_commit()
    commit = commit[:7] + ("-dirty" if commit.endswith("-dirty") else "")
    freqs = band_frequencies(TRANSDUCER, N_FREQUENCIES, 20.0)
    water = RayBank.homogeneous(TRANSDUCER, ROI, C_REF)
    slab = slab_bank()
    cases = {
        "Water (conventional DAS)": (water, water),
        "Through 6.5 mm bone slab, uncorrected": (slab, water),
        "Through slab, skull-corrected": (slab, slab),
    }
    targets = VolumeScatterers(TARGETS, np.ones(TARGETS.shape[0]))
    images = {
        name: np.abs(
            beamform_3d(
                make_beamformer_3d(PIXELS, model, freqs, SEQUENCE),
                channel_spectra_3d(bank, freqs, targets, SEQUENCE),
            )
        )
        for name, (bank, model) in cases.items()
    }
    x, y, z = (axis * 1e3 for axis in PIXELS.axes())
    brightest = max(image.max() for image in images.values())
    figure, axes = plt.subplots(3, 3, figsize=(12, 11), constrained_layout=True)
    for row, (name, image) in enumerate(images.items()):
        level = 20.0 * np.log10(np.maximum(image / brightest, 1e-12))
        views = (
            (level.max(axis=2).T, (x[0], x[-1], y[0], y[-1]), "lower",
             "x lateral [mm]", "y elevation [mm]", "top view (max over depth)"),
            (level.max(axis=1).T, (x[0], x[-1], z[-1], z[0]), "upper",
             "x lateral [mm]", "z depth [mm]", "side view (max over y)"),
            (level.max(axis=0).T, (y[0], y[-1], z[-1], z[0]), "upper",
             "y elevation [mm]", "z depth [mm]", "front view (max over x)"),
        )
        for column, (view, extent, origin, xlabel, ylabel, title) in enumerate(views):
            axis = axes[row, column]
            shown = axis.imshow(view, extent=extent, origin=origin, cmap="inferno",
                                vmin=-DYNAMIC_RANGE_DB, vmax=0.0, aspect="equal")
            axis.set_xlabel(xlabel)
            axis.set_ylabel(ylabel)
            axis.set_title(f"{name}\n{title}" if column == 0 else title, fontsize=9)
    figure.colorbar(shown, ax=axes, shrink=0.6, label="dB re brightest")
    figure.suptitle(
        "3D fUS simulator (Phase 6 steps 4-5): 7 point scatterers imaged by the 32 x 32 matrix "
        f"at 2 MHz, 3 x 3 plane waves (commit {commit})",
        fontsize=11,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=110)


if __name__ == "__main__":
    main()
