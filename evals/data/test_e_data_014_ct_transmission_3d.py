"""E-DATA-014: with the truth's absorption law, the CT-derived 3D medium predicts the skull's loss.

Measured: the mean expected blood signal of uncorrected DAS (homogeneous beamformer) over the
brain voxels of the 3D demo run, `dense_pd_operator(bank) @ (cbv * cell_volume)`, with the
bank traced through (a) the true head medium and (b) the CT-derived medium
(`data.volume.ct_volume_medium`) whose HU -> absorption law takes the end points, exponent
and reference frequency of the true skull's law (`head.materials.SkullMixing`). The claim
isolates the CT pipeline's geometry and porosity (HU -> porosity -> speed, density,
absorption, and the bone extent): if they are right, the two predicted levels agree.

Why the truth's law and not the CT prior's nominal one. The nominal CT map uses Aubry 2003's
absorption end points (2 to 80 dB/cm at 1.5 MHz); the head uses a law fitted to the Aubry
2022 benchmark (1.4 to 11.2 dB/cm at 0.5 MHz), whose docstring notes that Aubry 2003 gives
about twice the skull loss measured later. On the demo subject the nominal map makes the
CT-predicted operator 21 to 23 dB dimmer than the true one (ROADMAP D-034). That gap is a
deliberate choice of prior, reported here as a diagnostic, not the claim.

Seed 0 only: each seed needs a whole-head CT scan and three ray banks (tens of minutes).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.evalkit import REGISTRY, eval_case, report
from neurosim.common.seeding import SeedTree
from neurosim.data.ct_prior import ct_medium_maps, prior_hu_mapping
from neurosim.data.volume import (
    VolumeRunConfig,
    ct_volume_medium,
    dense_pd_operator,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    roi_grid,
    sequence_3d,
    whole_head_ct,
)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank
from neurosim.head.ablations import apply_skull_effects
from neurosim.head.generate import generate_head
from neurosim.head.materials import brain_mask, power_law_prefactor
from neurosim.head.plane import sample_frame
from neurosim.head.types import VolumeMedium

EVAL_ID = "E-DATA-014"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sim3d_demo.yaml"
MAX_ERROR_DB = 5.0
CT_WORKERS = 8  # processes for the CT scan; does not change the result


@eval_case(
    id=EVAL_ID,
    claim=(
        "in 3D, the CT-derived medium given the true skull's absorption law predicts the true "
        "skull's loss: the mean blood signal of uncorrected DAS through it is within 5 dB of the "
        "signal through the true skull"
    ),
    reference=(
        "The same quantity through the true head medium (bent-ray bank, dense power Doppler "
        "operator, homogeneous beamformer), configs/sim3d_demo.yaml"
    ),
    metric=(
        "error_db_seed_<s>: 10 log10 of the mean blood signal through the CT-derived medium "
        "over that through the true medium [dB]; nominal_law_error_db_seed_<s> (the CT prior's "
        "Aubry 2003 law) is a diagnostic"
    ),
    threshold=(
        "|error| < 5 dB (fixed before the first run): the CT skull is about 1 mm (15 %) "
        "thicker than the true one (E-DATA-002, inner and outer edges each about half a voxel "
        "out), about 3.5 dB on the 21-23 dB two-way loss of the demo subject, and porosity "
        "errors up to 0.07 in dense bone (E-CT-011) add about 1.5 dB"
    ),
    seeds=(0,),
)
def test_e_data_014_ct_transmission_3d() -> None:
    cfg = from_dict(VolumeRunConfig, load_yaml(CONFIG))
    transducer = matrix_transducer(cfg)
    roi, voxels, sequence = roi_grid(cfg), cfg.voxels.grid(), sequence_3d(cfg)
    freqs = band_frequencies(
        transducer, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db
    )
    homogeneous = RayBank.homogeneous(transducer, roi, C_REF)
    values = {}
    for seed in REGISTRY[EVAL_ID].seeds:
        tree = SeedTree(seed)
        head = generate_head(cfg.head, tree)
        frame = probe_frame(head, cfg)
        grid = medium_grid_3d(cfg, transducer)
        true = apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)
        on_voxels = sample_frame(head, frame, voxels, head.materials)
        cells = on_voxels.cbv_baseline.reshape(-1).astype(np.float64) * voxels.spacing**3
        brain = brain_mask(on_voxels.labels).reshape(-1)
        ct = whole_head_ct(head, cfg, tree, CT_WORKERS)
        nominal, hu, _ = ct_volume_medium(ct, frame, grid, cfg, tree)
        skull = cfg.head.materials.skull
        y = nominal.alpha_power

        def alpha0(absorption: float) -> float:
            return float(power_law_prefactor(absorption, skull.absorption_frequency, y))

        truth_law = dataclasses.replace(
            prior_hu_mapping(cfg.ct, cfg.ct_prior, tree),
            alpha_min=alpha0(skull.absorption_min),
            alpha_max=alpha0(skull.absorption_max),
            alpha_exponent=skull.absorption_exponent,
        )
        with_truth_law = VolumeMedium(
            grid=grid, frame=frame,
            **ct_medium_maps(hu, truth_law, y, cfg.ct.hu_mapping.bone_threshold_hu, 3),
        )

        def signal(medium: VolumeMedium) -> float:
            bank = bent_ray3d_bank(medium, transducer, roi, cfg.bent_ray)
            operator = dense_pd_operator(
                bank, homogeneous, freqs, voxels, sequence, cfg.beamforming
            ).astype(np.float64)
            return float((operator @ cells)[brain].mean())

        reference = signal(true)
        values[f"error_db_seed_{seed}"] = 10.0 * np.log10(signal(with_truth_law) / reference)
        values[f"nominal_law_error_db_seed_{seed}"] = 10.0 * np.log10(signal(nominal) / reference)
    errors = [values[f"error_db_seed_{seed}"] for seed in REGISTRY[EVAL_ID].seeds]
    report(EVAL_ID, values, passed=max(abs(error) for error in errors) < MAX_ERROR_DB)
