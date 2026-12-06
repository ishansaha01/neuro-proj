"""One subject set up for fitting its skull's sound speed from its images (D-035).

What `scripts/refine_skull_speed3d.py` (Gaussian hidden-speed prior) and
`scripts/guide_skull_speed3d.py` (learned speed prior) share: the subject's true medium and
its CT-visible part, the imaging geometry and beamformer of the `skull_das` series, its images
in noise-floor units, and the two operators of a trial medium,

- `SkullFitSubject.frozen`: rays frozen in the medium and the delay model of their bank,
  through which `recon.skull_speed3d.frozen_operator` differentiates the operator in the speed;
- `SkullFitSubject.operator`: the operator of the medium with its rays traced afresh
  (`fus.backends.bent_ray3d.bent_ray3d_bank`), for scoring.

The truth (`true`, `truth`) is for scoring only.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    VolumeRunConfig,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    roi_grid,
    sequence_3d,
    subject_medium_3d,
)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.backends.frozen_ray3d import FrozenRays, freeze_rays
from neurosim.fus.beamform3d import Beamformer3D, make_beamformer_3d
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank
from neurosim.head.ablations import remove_hidden_sound_speed
from neurosim.head.generate import GeneratedHead, generate_head
from neurosim.head.materials import skull_mask
from neurosim.head.types import VolumeMedium
from neurosim.recon.control3d import Subject, load_subject, noisy_images
from neurosim.recon.forward3d import DelayModel3D, delay_model_3d, pd_operator_3d

SERIES = "skull_das"


@dataclass(frozen=True)
class SkullFitSubject:
    """A subject, its media and the imaging chain of its `SERIES` images.

    Attributes:
        cfg: the run's config; seed: its root seed; provenance: `common.io.provenance` of both.
        subject: the exported operators and truth (`recon.control3d.Subject`).
        head: the generated head; true: its medium on the acoustic grid; visible: the same
            without `hidden_c` (an idealised CT: true density, absorption and outline);
            skull: skull voxels of the grid.
        floor: electronic-noise power of every voxel [images' power units], (n_voxels,).
        truth: the true operator `op_<SERIES>`, float64, (n_voxels, n_sources).
    """

    cfg: VolumeRunConfig
    seed: int
    provenance: dict
    subject: Subject
    head: GeneratedHead
    true: VolumeMedium
    visible: VolumeMedium
    skull: np.ndarray
    grid: Grid3D
    transducer: MatrixTransducer
    roi: Grid3D
    frequencies: np.ndarray
    homogeneous: RayBank
    voxels: Grid3D
    sequence: PlaneWaveSequence
    beamformer: Beamformer3D
    floor: np.ndarray
    truth: np.ndarray

    def images(self, run_path: str | Path, kind: str) -> np.ndarray:
        """The subject's images in noise-floor units, (n_voxels, n_images): the run's `noisy`
        ones (`recon.control3d.noisy_images`) or the `clean` ones `A X`."""
        if kind == "noisy":
            return noisy_images(self.subject, run_path, SERIES)
        if kind == "clean":
            return self.subject.images(SERIES) / self.floor[:, None]
        raise ValueError(f"kind must be noisy or clean, got {kind!r}")

    def with_speed(self, speed: np.ndarray) -> VolumeMedium:
        """The CT-visible medium with another sound speed [m/s] on the grid."""
        return dataclasses.replace(self.visible, sound_speed=speed.astype(np.float32))

    def frozen(self, medium: VolumeMedium, device: torch.device,
               ) -> tuple[FrozenRays, DelayModel3D, torch.Tensor, dict[str, float]]:
        """Rays frozen in `medium`, the delay model of their bank on `device`, the straight
        path length over `c_ref` of every ray [s] (CPU tensor) and the setup times [s]."""
        t0 = time.time()
        rays, bank = freeze_rays(medium, self.transducer, self.roi, self.cfg.bent_ray)
        t1 = time.time()
        model = delay_model_3d(bank, self.homogeneous, self.frequencies, self.voxels,
                               self.sequence, self.cfg.beamforming,
                               beamformer=self.beamformer).to(device)
        seconds = {"freeze": t1 - t0, "factors": time.time() - t1}
        return rays, model, torch.from_numpy(rays.path_length / C_REF), seconds

    def operator(self, medium: VolumeMedium, device: torch.device) -> np.ndarray:
        """The operator of `medium` with its rays traced afresh, float64, on the CPU."""
        bank = bent_ray3d_bank(medium, self.transducer, self.roi, self.cfg.bent_ray)
        model = delay_model_3d(bank, self.homogeneous, self.frequencies, self.voxels,
                               self.sequence, self.cfg.beamforming,
                               beamformer=self.beamformer).to(device)
        residual = torch.from_numpy(
            bank.delay_residual.reshape(self.transducer.n_elements, -1)).to(device)
        with torch.no_grad():
            return pd_operator_3d(model, residual).cpu().numpy().astype(np.float64)


def skull_fit_subject(config_path: str | Path, seed: int,
                      subject_dir: str | Path) -> SkullFitSubject:
    """Build a `SkullFitSubject` from the run's config and the subject's exported operators
    (`scripts/export_operators3d.py --out`), after checking they come from the same config
    and seed."""
    cfg = from_dict(VolumeRunConfig, load_yaml(config_path))
    subject = load_subject(subject_dir)
    meta = json.loads((Path(subject_dir) / "meta.json").read_text(encoding="utf-8"))
    run_provenance = provenance(cfg, seed)
    if (meta["config_hash"], meta["seed"]) != (run_provenance["config_hash"], seed):
        raise ValueError("the subject was exported with another config or seed")
    head = generate_head(cfg.head, SeedTree(seed))
    transducer, roi = matrix_transducer(cfg), roi_grid(cfg)
    grid = medium_grid_3d(cfg, transducer)
    true = subject_medium_3d(head, probe_frame(head, cfg), grid, cfg)
    frequencies = band_frequencies(transducer, cfg.frequencies.n_frequencies,
                                   cfg.frequencies.truncation_db)
    homogeneous = RayBank.homogeneous(transducer, roi, C_REF)
    voxels, sequence = cfg.voxels.grid(), sequence_3d(cfg)
    return SkullFitSubject(
        cfg=cfg, seed=seed, provenance=run_provenance, subject=subject, head=head, true=true,
        visible=remove_hidden_sound_speed(true), skull=skull_mask(true.labels), grid=grid,
        transducer=transducer, roi=roi, frequencies=frequencies, homogeneous=homogeneous,
        voxels=voxels, sequence=sequence,
        beamformer=make_beamformer_3d(voxels, homogeneous, frequencies, sequence,
                                      cfg.beamforming),
        floor=subject.noise_floor(SERIES), truth=subject.operator(f"op_{SERIES}"),
    )


__all__ = ["SERIES", "SkullFitSubject", "skull_fit_subject"]
