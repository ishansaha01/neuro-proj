"""Export one subject's skulls and blood-flow reconstructions as 3D volumes for the results
page's interactive viewer (`outputs/subject_results_page`).

Usage: ``python scripts/export_results_volumes3d.py --speeds
outputs/guide_speed/skull_basis/speeds.npz --hidden "CT + Gaussian skull prior=
outputs/refine_speed/signal/hidden.npy" --subject outputs/recon3d/seed0 --prior-data
outputs/prior3d/dataset.npz --operators "CT only=outputs/guide_speed/skull_basis/op_start.npy"
... --out outputs/subject_results_page/subject0``.

The same inputs as `animate_skulls3d.py` (skulls) and `animate_recon3d.py` (blood), and the
same library calls, so the viewer shows the volumes those animations slice:
- **Skulls**, on the acoustic grid (`medium_grid_3d`), over the skull voxels only: the true
  speed, the CT formula's map (``speeds.npz`` ``start``), the learned prior's fit (``final``)
  and every ``--hidden`` fit (``c_visible`` plus it) [m/s], stored as uint16.
- **Blood**, on the fUS voxel grid: for the truth, the noise-free sensor images and the
  Gaussian-prior MAP through every ``--operators`` file, the change from rest of every image
  on the truth's scale (`recon.metrics.reconstruction_volumes`, what R^2 scores), stored as
  int8 with full scale ``change_limit``.

Writes ``volumes.bin`` (the arrays, in the order and dtypes ``volumes.json`` lists),
``volumes.json`` (grids in the probe frame [m], names, scores, colour ranges, provenance) and
``volumes.js``, both as one script the page loads (a script, unlike fetch, also loads from a
``file://`` page).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import git_commit
from neurosim.data.volume import VolumeRunConfig, matrix_transducer, medium_grid_3d
from neurosim.recon.control3d import load_subject
from neurosim.recon.metrics import reconstruction_volumes, task_change_map
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_prior,
    operator_evidence,
)

from animate_recon3d import SENSOR_CLEAN, SERIES, TRUTH, named_paths
from animate_skulls3d import ERROR_LIMIT

TRUE_SKULL = "True skull"
CT_SKULL = "CT only"
LEARNED_SKULL = "CT + learned skull prior"


def grid_json(grid) -> dict:
    """A `Grid3D` as JSON: shape, spacing [m], origin of voxel [0, 0, 0] [m]."""
    return {"shape": list(grid.shape), "spacing": grid.spacing, "origin": list(grid.origin)}


def write_page_script(out: Path, seed: int) -> None:
    """``volumes.json`` and ``volumes.bin`` in `out` as ``volumes.js``: it sets
    ``window.SUBJECT_VOLUMES[seed]`` to ``{meta, data}``, data the bin file in base64."""
    meta = (out / "volumes.json").read_text(encoding="utf-8")
    data = base64.b64encode((out / "volumes.bin").read_bytes()).decode("ascii")
    (out / "volumes.js").write_text(
        f"(window.SUBJECT_VOLUMES = window.SUBJECT_VOLUMES || {{}})[{seed}] = "
        f"{{meta: {meta}, data: \"{data}\"}};\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    """Load the skulls, reconstruct the blood volumes and write them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sim3d_demo.yaml")
    parser.add_argument("--speeds", required=True, help="guide_skull_speed3d.py speeds.npz")
    parser.add_argument("--hidden", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--operators", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--seed", type=int, default=0, help="the subject, for the page")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    acoustic = medium_grid_3d(cfg, matrix_transducer(cfg))
    voxels = cfg.voxels.grid()

    reference = np.load(args.speeds)
    skull = reference["skull"]
    c_true = reference["c_true"].astype(np.float64)
    skulls = {TRUE_SKULL: c_true, CT_SKULL: reference["start"], LEARNED_SKULL: reference["final"]}
    skulls.update((name, reference["c_visible"] + np.load(path))
                  for name, path in named_paths(args.hidden))
    skull_index = np.flatnonzero(skull).astype(np.uint32)
    skull_speeds = np.stack([np.rint(s[skull]) for s in skulls.values()]).astype(np.uint16)
    rms = {name: float(np.sqrt(np.mean((s[skull] - c_true[skull]) ** 2)))
           for name, s in skulls.items()}

    subject = load_subject(args.subject)
    floor = subject.noise_floor(SERIES)[:, None]
    _, images = subject.problem(SERIES, f"op_{SERIES}")
    estimates = {SENSOR_CLEAN: subject.volumes(images)}
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    for name, path in named_paths(args.operators):
        b = np.load(path).astype(np.float64) / floor
        estimates[name] = subject.volumes(operator_evidence(
            b, images, prior, subject.cell_volume, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID).estimate)
    changes, r2 = {}, {}
    for name, volumes in estimates.items():
        true_change, estimated_change = reconstruction_volumes(
            volumes, subject.truth, subject.labels, subject.mask, subject.folds)
        changes.setdefault(TRUTH, true_change)
        changes[name] = estimated_change
        r2[name] = float(subject.score(volumes))
        print(f"  {r2[name]:+.3f} R2  {name}", flush=True)
    change_limit = float(np.max(np.abs(changes[TRUTH][:, subject.mask])))
    blood = np.stack([np.clip(np.rint(c / change_limit * 127), -127, 127) for c in
                      changes.values()]).astype(np.int8)
    task_maps = {name: task_change_map(c, subject.labels) for name, c in changes.items()}
    map_limit = float(np.max(np.abs(task_maps[TRUTH][subject.mask])))
    maps = np.stack([np.clip(np.rint(m / map_limit * 127), -127, 127) for m in
                     task_maps.values()]).astype(np.int8)

    arrays = [("skull_index", skull_index), ("skull_speed", skull_speeds),
              ("brain_mask", subject.mask.astype(np.uint8)), ("blood_change", blood),
              ("task_map", maps)]
    layout, offset = [], 0
    with open(out / "volumes.bin", "wb") as f:
        for name, array in arrays:
            data = np.ascontiguousarray(array).tobytes()  # C order: x slowest, z fastest
            layout.append({"name": name, "dtype": array.dtype.name, "shape": list(array.shape),
                           "offset": offset})
            f.write(data)
            offset += len(data) + (-len(data) % 4)
            f.write(b"\0" * (-len(data) % 4))
    speed_range = [float(v) for v in np.percentile(c_true[skull], [1, 99])]
    (out / "volumes.json").write_text(json.dumps({
        "arrays": layout, "acoustic_grid": grid_json(acoustic), "voxel_grid": grid_json(voxels),
        "skulls": list(skulls), "skull_rms_error": rms, "speed_range": speed_range,
        "error_limit": ERROR_LIMIT, "blood_columns": list(changes), "r2": r2,
        "change_limit": change_limit, "task_map_limit": map_limit,
        "labels": [int(v) for v in subject.labels],
        "git_commit": git_commit(), "args": vars(args)}, indent=1), encoding="utf-8")
    write_page_script(out, args.seed)
    print(f"wrote {offset / 1e6:.1f} MB to {out / 'volumes.bin'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
