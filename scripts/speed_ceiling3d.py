"""Step 1 of docs/PLAN-skull-speed.md: the ceiling of any CT-only skull sound-speed map.

Usage: ``python scripts/speed_ceiling3d.py --config configs/sim3d_demo.yaml --seed 0
--operators outputs/recon3d/seed0 --ct-run outputs/sim3d/run3d.h5 --case ct_visible
--out outputs/diag/speed_ceiling``.

Rebuilds the operator of the `skull_das` series (data through a medium's bent-ray bank,
homogeneous beamformer; `data.volume.dense_pd_operator`) for one case and compares it with
the true operator ``op_skull_das.npy`` (`recon.metrics.operator_agreement`):

- ``ct_visible``: the true medium with `hidden_c` taken out of the sound speed
  (`head.ablations.remove_hidden_sound_speed`), true density and absorption. The best any
  CT-only speed map can do.
- ``true``: the true medium (check of the rebuild: must agree exactly).
- ``exported``: no rebuild; the exported CT-predicted operator ``pred_skull_das.npy``, the
  baseline, scored with the same metric.

Every case also reports the speed maps on the medium box, against the true speed: the CT
map (``--ct-run``'s CT, the CT prior's mapping), the CT-visible map, and the CT map against
the CT-visible map (the comparison E-DATA-015 will make).

Cost (seed 0, demo config): head 1-2 min, bank and dense operator 5-6 min, 6 GB (Adroit
job 3504887).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.ct.types import CtVolume
from neurosim.data.volume import (
    VolumeRunConfig,
    ct_volume_medium,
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
from neurosim.recon.metrics import operator_agreement

CASES = ("ct_visible", "true", "exported")


def _rms(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Rms difference of two maps [their unit], over a mask or the whole box."""
    difference = first.astype(np.float64) - second.astype(np.float64)
    return float(np.sqrt(np.mean(difference[mask] ** 2 if mask is not None else difference**2)))


def speed_map_summary(
    true_speed: np.ndarray, visible_speed: np.ndarray, ct_speed: np.ndarray, in_skull: np.ndarray
) -> dict[str, float]:
    """The three speed maps [m/s] compared over the medium box and in the true skull."""
    return {
        "mean_true_skull": float(true_speed[in_skull].mean()),
        "mean_visible_skull": float(visible_speed[in_skull].mean()),
        "mean_ct_skull": float(ct_speed[in_skull].mean()),
        "rms_ct_vs_true_box": _rms(ct_speed, true_speed),
        "rms_ct_vs_visible_box": _rms(ct_speed, visible_speed),
        "rms_visible_vs_true_box": _rms(visible_speed, true_speed),
        "rms_ct_vs_true_skull": _rms(ct_speed, true_speed, in_skull),
        "rms_ct_vs_visible_skull": _rms(ct_speed, visible_speed, in_skull),
        "rms_visible_vs_true_skull": _rms(visible_speed, true_speed, in_skull),
    }


def main(argv: list[str]) -> int:
    """Rebuild one case's operator, compare it with the true one, save a JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--operators", required=True, help="scripts/export_operators3d.py --out")
    parser.add_argument("--ct-run", required=True, help="scripts/run_sim3d.py output (.h5)")
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    attrs = provenance(cfg, args.seed)
    operators = Path(args.operators)
    meta = json.loads((operators / "meta.json").read_text(encoding="utf-8"))
    with h5py.File(args.ct_run, "r") as run:
        ct_hu = run["ct_hu"][()]
        run_hash, run_seed = run.attrs["config_hash"], int(run.attrs["root_seed"])
    for source, (config_hash, seed) in {
        "operators": (meta["config_hash"], meta["seed"]), "ct run": (run_hash, run_seed)
    }.items():
        if config_hash != attrs["config_hash"] or seed != args.seed:
            raise ValueError(f"the {source} come from another config or seed")
    start = time.time()

    tree = SeedTree(args.seed)
    head = generate_head(cfg.head, tree)
    transducer = matrix_transducer(cfg)
    frame = probe_frame(head, cfg)
    grid = medium_grid_3d(cfg, transducer)
    true = apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)
    visible = remove_hidden_sound_speed(true)
    medium_ct, _, _ = ct_volume_medium(CtVolume(hu=ct_hu, grid=head.grid), frame, grid, cfg, tree)
    speeds = speed_map_summary(
        true.sound_speed, visible.sound_speed, medium_ct.sound_speed, skull_mask(true.labels)
    )

    truth = np.load(operators / "op_skull_das.npy")
    if args.case == "exported":
        prediction = np.load(operators / "pred_skull_das.npy")
    else:
        medium = visible if args.case == "ct_visible" else true
        roi = roi_grid(cfg)
        freqs = band_frequencies(
            transducer, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db
        )
        bank = bent_ray3d_bank(medium, transducer, roi, cfg.bent_ray)
        homogeneous = RayBank.homogeneous(transducer, roi, C_REF)
        prediction = dense_pd_operator(
            bank, homogeneous, freqs, cfg.voxels.grid(), sequence_3d(cfg), cfg.beamforming
        )
    result = {
        "case": args.case,
        "operator": operator_agreement(truth, prediction),
        "speed_maps_m_per_s": speeds,
        "seed": args.seed,
        "config_hash": attrs["config_hash"],
        "git_commit": attrs["git_commit"],
        "seconds": time.time() - start,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"seed{args.seed}_{args.case}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
