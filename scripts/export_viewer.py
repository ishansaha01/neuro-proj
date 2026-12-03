"""Export one saved run as a self-contained interactive viewer (one HTML file).

Usage: ``python scripts/export_viewer.py --run outputs/demo/run.h5 --out outputs/demo/viewer.html``.
The run must have been saved with ``scripts/run_pipeline.py --save-media``. Open the HTML file
in a browser; it needs no server and no network.

The 3D head is not stored in a run, so it is regenerated from the run's own config and seed.
The regenerated head is cut through the run's imaging plane and must reproduce the run's stored
plane medium exactly (labels, porosity and baseline CBV); otherwise nothing is written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurosim.common.config import from_dict, parse_yaml
from neurosim.common.io import git_commit, load_attrs
from neurosim.common.seeding import SeedTree
from neurosim.data.config import RunConfig
from neurosim.data.io import load_run, media_paths
from neurosim.head.generate import estimate_memory_bytes, estimate_runtime_seconds, generate_head
from neurosim.head.io import load_plane_medium
from neurosim.viewer.export import build_payload, plane_mismatches, render_html

_BYTES_PER_GIB = 2.0**30


def main(argv: list[str]) -> int:
    """Export a saved run as an HTML viewer from the command line; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run bundle written by run_pipeline.py")
    parser.add_argument("--out", required=True, help="output HTML file")
    parser.add_argument(
        "--plane-stride", type=int, default=2,
        help="keep every n-th pixel of the plane maps along each axis (default 2)",
    )
    args = parser.parse_args(argv)

    attrs = load_attrs(args.run)
    cfg = from_dict(RunConfig, parse_yaml(attrs["config_yaml"], f"{args.run}: config_yaml"))
    seed = int(attrs["root_seed"])
    code_commit = git_commit()
    print(
        f"regenerating the head of seed {seed}: about {estimate_runtime_seconds(cfg.head):.0f} s, "
        f"{estimate_memory_bytes(cfg.head) / _BYTES_PER_GIB:.2f} GiB peak memory"
    )
    if code_commit != attrs["git_commit"]:
        print(
            f"warning: the run was made at commit {attrs['git_commit']}, this code is "
            f"{code_commit}; the head is regenerated with this code"
        )

    scene, trials = load_run(args.run)
    medium_true, medium_ct = (load_plane_medium(path) for path in media_paths(args.run))
    head = generate_head(cfg.head, SeedTree(seed))
    mismatches = plane_mismatches(head, medium_true)
    if mismatches:
        print(
            f"error: the regenerated head differs from the run's plane medium on {mismatches} "
            f"of {medium_true.labels.size} pixels, so it is not the run's head; nothing written"
        )
        return 1
    print("the regenerated head reproduces the run's plane medium exactly")

    provenance = {
        "run": str(Path(args.run)),
        "seed": seed,
        "config_hash": attrs["config_hash"],
        "run_commit": attrs["git_commit"],
        "viewer_commit": code_commit,
        "backend": scene.meta["backend"],
    }
    payload = build_payload(
        head, scene, trials, medium_true, medium_ct, provenance, args.plane_stride
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload), encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size / 2**20:.1f} MiB); open it in a browser")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
