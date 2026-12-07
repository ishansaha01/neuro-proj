"""Export a subject's whole skull and its CT as surface meshes, and the whole CT scan for the results page's 3D viewer
(`outputs/subject_results_page`), in the probe frame of its run.

Usage: ``python scripts/export_whole_skull3d.py --run outputs/sim3d/run3d.h5
--out outputs/subject_results_page/subject0``.

The head is regenerated from the run's root seed (`head.generate.generate_head`, as
`run_sim3d.py --rebuild-scene` does) and the probe placed by `data.volume.probe_frame`, so the
meshes line up with the skull patch and the voxel grid of `export_results_volumes3d.py`. The
outer and inner skull surfaces are the zero level of the head's signed-distance fields
(`head.types.SURFACES`), by naive surface nets (`viewer.scene3d.surface_nets`), as the scene
page draws them. The CT's skull is the isosurface of the run's whole-head CT (``ct_hu``, on the
head grid) at the bone threshold of the HU mapping (`viewer.scene3d.ct_skull_surface`'s level).
The CT scan is the run's whole-head CT as the scene page stores it (`viewer.scene3d.ct_payload`:
8 bits over its display range, head frame), with the probe frame (origin [mm] and its lateral,
elevation and depth axes in the head frame) to place it. Vertices are in the probe frame [mm]:
x lateral, y elevation, z depth.

Writes ``skull_mesh.js``: it sets ``window.SUBJECT_SKULL_MESH[seed]`` to ``{meta, data}``,
data the gzip of the vertex (int16, in steps of ``vertex_step_mm``) and face (uint32) arrays
of every surface in base64, at the offsets ``meta`` lists; meta also holds the run's seed, config hash and the git commit. Writes ``ct_scan.js``: it sets
``window.SUBJECT_CT_SCAN[seed]`` to the CT payload with the probe frame and the same provenance.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path

import h5py
import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import git_commit
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import VolumeRunConfig, probe_frame
from neurosim.head.generate import generate_head
from neurosim.head.types import SURFACES
from neurosim.viewer.scene3d import ct_payload, surface_nets

SKULL_SURFACES = ("skull_outer", "skull_inner")
M_TO_MM = 1e3
VERTEX_STEP_MM = 0.01  # int16 vertex coordinates: +-327 mm at 0.01 mm, far below the 1 mm grid


def world_to_frame(frame, points: np.ndarray) -> np.ndarray:
    """Head-frame points [m] in the probe frame [m]: the inverse of
    `common.grid.frame_to_world` (the frame's axes are orthonormal)."""
    return (points - np.asarray(frame.origin)) @ frame.axes().T


def main(argv: list[str]) -> int:
    """Regenerate the head, mesh its skull and write the page script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sim3d_demo.yaml")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    with h5py.File(args.run, "r") as run:
        seed = int(run.attrs["root_seed"])
        config_hash = str(run.attrs["config_hash"])
        ct_hu = run["ct_hu"][...]
    head = generate_head(cfg.head, SeedTree(seed))
    frame = probe_frame(head, cfg)

    if ct_hu.shape != head.grid.shape:
        raise ValueError(f"CT of shape {ct_hu.shape} on a head grid of shape {head.grid.shape}")
    level = cfg.ct.hu_mapping.bone_threshold_hu
    sources = [(name, -head.sdf[SURFACES.index(name)], 0.0) for name in SKULL_SURFACES]
    sources.append(("ct_bone", ct_hu, level))

    blobs, layout, offset = [], [], 0
    for surface, values, iso in sources:
        vertices, faces = surface_nets(values, iso)
        world = np.asarray(head.grid.origin) + vertices * head.grid.spacing
        mm = world_to_frame(frame, world) * M_TO_MM
        if np.abs(mm).max() / VERTEX_STEP_MM > np.iinfo(np.int16).max:
            raise ValueError("a vertex lies beyond the int16 range")
        arrays = {"vertices": np.rint(mm / VERTEX_STEP_MM).astype(np.int16),
                  "faces": faces.astype(np.uint32)}
        entry = {"surface": surface}
        for name, array in arrays.items():
            entry[name] = {"offset": offset, "length": int(array.size)}
            blobs.append(array.tobytes())
            offset += array.nbytes + (-array.nbytes % 4)
            blobs.append(b"\0" * (-array.nbytes % 4))
        layout.append(entry)
        print(f"  {surface}: {len(arrays['vertices'])} vertices, {len(faces)} faces", flush=True)

    meta = {"surfaces": layout, "vertex_step_mm": VERTEX_STEP_MM,
            "bone_threshold_hu": level, "seed": seed, "run_config_hash": config_hash,
            "head_grid_spacing_m": head.grid.spacing, "git_commit": git_commit(),
            "args": vars(args)}
    data = base64.b64encode(gzip.compress(b"".join(blobs), compresslevel=9, mtime=0)).decode("ascii")
    (out / "skull_mesh.js").write_text(
        f"(window.SUBJECT_SKULL_MESH = window.SUBJECT_SKULL_MESH || {{}})[{seed}] = "
        f"{{meta: {json.dumps(meta)}, data: \"{data}\"}};\n", encoding="utf-8")
    provenance = {key: meta[key] for key in ("seed", "run_config_hash", "git_commit", "args")}
    scan = {**ct_payload(ct_hu, head.grid, level), **provenance,
            "probe_frame": {"origin_mm": [v * M_TO_MM for v in frame.origin],
                            "axes": frame.axes().tolist()}}
    (out / "ct_scan.js").write_text(
        f"(window.SUBJECT_CT_SCAN = window.SUBJECT_CT_SCAN || {{}})[{seed}] = {json.dumps(scan)};\n",
        encoding="utf-8")
    print(f"wrote {offset / 1e6:.1f} MB of mesh to {out / 'skull_mesh.js'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
