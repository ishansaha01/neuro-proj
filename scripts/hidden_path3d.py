"""Operators along a path from the CT-visible skull to the true one (docs/PLAN-skull-speed.md,
step 5: can the ultrasound data guide a refinement of the speed map?).

Usage: ``python scripts/hidden_path3d.py --config configs/sim3d_demo.yaml --seed 0
--variant alpha_0.5 --out outputs/hidden_path/seed0``; score the saved operators with
`scripts/score_operators3d.py`.

Each variant is the true medium with its sound speed replaced by the CT-visible speed
(`head.ablations.remove_hidden_sound_speed`) plus an estimate of `hidden_c` built from the
truth; density and absorption stay true, so only the speed differs:

- ``alpha_<a>``: ``a * hidden_c``. a = 0 is the CT-visible medium and a = 1 the true one;
  values above 1 overshoot, so the evidence must peak near 1 if the data pin `hidden_c`.
- ``sigma_<s>mm``: `hidden_c` smoothed by a Gaussian of standard deviation s [mm] inside
  the skull (normalised convolution, so the zeros outside do not dilute the edge), the
  estimate a refinement at that resolution could reach.

Saves ``op_<variant>.npy`` (the skull_das operator: data through the variant's bent-ray bank,
homogeneous beamformer, `data.volume.dense_pd_operator`) and ``<variant>.json`` with the
estimate's error against the true `hidden_c` in the skull [m/s]. Cost: about 5 min and 6 GB
per variant on 16 cores (Adroit jobs 3504887, 3504934).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    VolumeRunConfig,
    dense_pd_operator,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    roi_grid,
    sequence_3d,
)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank
from neurosim.head.ablations import apply_skull_effects, remove_hidden_sound_speed
from neurosim.head.generate import generate_head
from neurosim.head.materials import skull_mask
from neurosim.head.plane import sample_frame


def smooth_in_mask(values: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of `values` inside `mask` by normalised convolution; 0 outside.

    sigma: standard deviation [grid nodes].
    """
    weight = mask.astype(np.float64)
    smoothed = gaussian_filter(values * weight, sigma)
    normaliser = gaussian_filter(weight, sigma)
    return np.where(mask, smoothed / np.maximum(normaliser, 1e-12), 0.0)


def hidden_estimate(variant: str, hidden: np.ndarray, in_skull: np.ndarray, spacing: float):
    """The `hidden_c` estimate [m/s] of a variant name (module docstring)."""
    kind, _, value = variant.partition("_")
    if kind == "alpha":
        return float(value) * hidden
    if kind == "sigma" and value.endswith("mm"):
        return smooth_in_mask(hidden, in_skull, float(value[:-2]) * 1e-3 / spacing)
    raise ValueError(f"unknown variant {variant!r}: alpha_<a> or sigma_<s>mm")


def main(argv: list[str]) -> int:
    """Build one variant's operator and save it with its statistics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    start = time.time()
    head = generate_head(cfg.head, SeedTree(args.seed))
    transducer = matrix_transducer(cfg)
    grid = medium_grid_3d(cfg, transducer)
    true = apply_skull_effects(
        sample_frame(head, probe_frame(head, cfg), grid, head.materials), cfg.effects
    )
    visible = remove_hidden_sound_speed(true)
    in_skull = skull_mask(true.labels)
    hidden = true.hidden_c.astype(np.float64)
    estimate = hidden_estimate(args.variant, hidden, in_skull, grid.spacing)
    medium = dataclasses.replace(
        visible, sound_speed=(visible.sound_speed + estimate).astype(np.float32)
    )
    roi = roi_grid(cfg)
    freqs = band_frequencies(
        transducer, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db
    )
    operator = dense_pd_operator(
        bent_ray3d_bank(medium, transducer, roi, cfg.bent_ray),
        RayBank.homogeneous(transducer, roi, C_REF), freqs, cfg.voxels.grid(),
        sequence_3d(cfg), cfg.beamforming,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"op_{args.variant}.npy", operator.astype(np.float32))
    attrs = provenance(cfg, args.seed)
    result = {
        "variant": args.variant,
        "hidden_rms_true": float(np.sqrt(np.mean(hidden[in_skull] ** 2))),
        "hidden_rms_error": float(np.sqrt(np.mean((estimate - hidden)[in_skull] ** 2))),
        "seed": args.seed,
        "config_hash": attrs["config_hash"],
        "git_commit": attrs["git_commit"],
        "seconds": time.time() - start,
    }
    (out / f"{args.variant}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
