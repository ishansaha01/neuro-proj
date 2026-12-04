"""Training pairs (CT, true sound speed) on the acoustic box, for a conditional speed prior.

Usage (one head per call; on Adroit one array task per head):
    python scripts/make_speed_prior_dataset.py --config configs/sim3d_demo.yaml --seed 20000
        --poses 8 --out outputs/speed_prior/heads --workers 16

The head is generated and scanned as in a 3D run (`data.volume`: the whole head at the
config's grid, every axial slice through `ct.simulate`), so the CT has the run's blur, noise
and calibration. Each pose moves the probe from the default pose (`ProbePose3DConfig`):
shifts up to `MAX_SHIFT` and tilts up to `MAX_TILT_DEG`, drawn from the head's
``("dataset_sweep", pose)`` stream. A pose whose array face would touch the head is redrawn
(``("dataset_sweep", pose, attempt)``). Per pose, on the run's acoustic grid (57 x 57 x 62 at
0.5 mm with the demo config), it saves:
- ``hu``: the CT interpolated at the nodes [HU] (`data.volume.ct_volume_medium`);
- ``c_ct``: the CT prior's speed map (published formula, `ct.acoustics.hu_to_acoustic`) [m/s];
- ``c_true``: the true speed (skull effects of the config applied) [m/s];
- ``hidden_c``: its part X-rays cannot see [m/s] (for analysis only);
- ``labels``: the true tissue labels.
Seeds start at 20000: never the evaluation subjects 0 to 7, nor the CBV prior's heads
(10000 on). Cost (seed 0, Mac): about 6 min for head and CT, seconds per pose.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    ProbePose3DConfig,
    VolumeRunConfig,
    ct_volume_medium,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    whole_head_ct,
)
from neurosim.head.ablations import apply_skull_effects
from neurosim.head.generate import generate_head
from neurosim.head.plane import sample_frame
from neurosim.head.types import Tissue

FIRST_SEED = 20000
MAX_SHIFT = 8.0e-3  # [m]: the box moves over a different skull patch (aperture 16 mm)
MAX_TILT_DEG = 10.0  # [degrees]: varies the skull's angle to the array
MAX_ATTEMPTS = 20


def draw_pose(tree: SeedTree, pose: int, attempt: int) -> ProbePose3DConfig:
    """Random probe offsets of one pose (module docstring)."""
    rng = tree.rng("dataset_sweep", pose, attempt)
    return ProbePose3DConfig(
        lateral_shift=float(rng.uniform(-MAX_SHIFT, MAX_SHIFT)),
        elevation_shift=float(rng.uniform(-MAX_SHIFT, MAX_SHIFT)),
        tilt_lateral_deg=float(rng.uniform(-MAX_TILT_DEG, MAX_TILT_DEG)),
        tilt_elevation_deg=float(rng.uniform(-MAX_TILT_DEG, MAX_TILT_DEG)),
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--poses", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1, help="processes for the CT scan")
    args = parser.parse_args(argv)
    if args.seed < FIRST_SEED:
        raise ValueError(f"training seeds start at {FIRST_SEED}")
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    tree = SeedTree(args.seed)
    start = time.time()
    head = generate_head(cfg.head, tree)
    ct = whole_head_ct(head, cfg, tree, args.workers)
    transducer = matrix_transducer(cfg)
    grid = medium_grid_3d(cfg, transducer)
    arrays: dict[str, list[np.ndarray]] = {k: [] for k in
                                           ("hu", "c_ct", "c_true", "hidden_c", "labels")}
    poses = []
    for pose in range(args.poses):
        for attempt in range(MAX_ATTEMPTS):
            run_cfg = dataclasses.replace(cfg, probe=draw_pose(tree, pose, attempt))
            frame = probe_frame(head, run_cfg)
            true = apply_skull_effects(sample_frame(head, frame, grid, head.materials),
                                       cfg.effects)
            if np.all(true.labels[:, :, 0] == Tissue.BACKGROUND):  # the array face, z = 0
                break
        else:
            raise ValueError(f"pose {pose}: no draw keeps the array face outside the head")
        medium_ct, hu, _ = ct_volume_medium(ct, frame, grid, run_cfg, tree)
        for key, value in (("hu", hu), ("c_ct", medium_ct.sound_speed),
                           ("c_true", true.sound_speed), ("hidden_c", true.hidden_c),
                           ("labels", true.labels)):
            arrays[key].append(value)
        poses.append(dataclasses.asdict(run_cfg.probe) | {"attempt": attempt})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    attrs = provenance(cfg, args.seed)
    np.savez_compressed(out / f"head{args.seed}.npz",
                        **{k: np.stack(v) for k, v in arrays.items()})
    meta = {"seed": args.seed, "poses": poses, "shape": list(grid.shape),
            "spacing": grid.spacing, "config_hash": attrs["config_hash"],
            "git_commit": attrs["git_commit"], "seconds": time.time() - start}
    (out / f"head{args.seed}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved head {args.seed}: {args.poses} poses in {meta['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
