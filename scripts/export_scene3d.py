"""Export the interactive 3D scene of one head: surfaces, matrix probe and transmitted wave.

Usage: ``python scripts/export_scene3d.py --config configs/head_full.yaml --seed 0
--out outputs/scene3d/scene3d.html``. Open the HTML file in a browser; it needs no server and
no network (WebGL 2).

The head is generated from the config and seed (`head_full.yaml`: the whole head at 1 mm;
a box config draws only that box), the probe sits at the default pose
(`head.plane.default_frame`) and the wave is computed on a box in the probe frame: `--width`
across laterally and in elevation, from the array face to `--depth`. What is drawn and how it is
computed is in `neurosim.viewer.scene3d`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurosim.common.config import config_hash, from_dict, load_yaml
from neurosim.common.grid import Grid3D
from neurosim.common.io import git_commit
from neurosim.common.seeding import SeedTree
from neurosim.fus.config import default_matrix_transducer
from neurosim.head.config import HeadConfig
from neurosim.common.units import bytes_to_gib
from neurosim.head.generate import (
    estimate_memory_bytes,
    estimate_runtime_seconds,
    generate_head,
)
from neurosim.head.plane import default_frame, sample_frame
from neurosim.viewer.export import render_html
from neurosim.viewer.scene3d import SCENE3D_TEMPLATE_PATH, build_scene3d_payload, frame_fits

# Measured cost of the numba eikonal on the M5 Pro (ROADMAP D-025, change log of 25 Nov).
_EIKONAL_SECONDS_PER_NODE_PER_SOURCE = 0.21e-6
_SOLVES = 2  # with the skull and with it removed


def wave_grid(width: float, depth: float, spacing: float) -> Grid3D:
    """Probe-frame box [m]: centred laterally and in elevation, from z = 0 to `depth`."""
    n_side = int(round(width / spacing)) + 1
    n_depth = int(round(depth / spacing)) + 1
    half = 0.5 * (n_side - 1) * spacing
    return Grid3D((n_side, n_side, n_depth), spacing, (-half, -half, 0.0))


def main(argv: list[str]) -> int:
    """Export the 3D scene page from the command line; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="head config YAML (see configs/)")
    parser.add_argument("--seed", type=int, required=True, help="root seed of the head")
    parser.add_argument("--out", required=True, help="output HTML file")
    parser.add_argument("--spacing", type=float, default=0.5e-3, help="wave grid spacing [m]")
    parser.add_argument(
        "--width", type=float, default=30.0e-3,
        help="lateral and elevation extent of the wave grid [m] (default 30 mm; the array is 25 mm)",
    )
    parser.add_argument("--depth", type=float, default=60.0e-3, help="wave grid depth [m]")
    parser.add_argument("--wavefronts", type=int, default=12, help="number of wavefront times")
    args = parser.parse_args(argv)

    cfg = from_dict(HeadConfig, load_yaml(args.config))
    transducer = default_matrix_transducer()
    grid = wave_grid(args.width, args.depth, args.spacing)
    n_nodes = grid.shape[0] * grid.shape[1] * grid.shape[2]
    n_elements = transducer.element_positions().shape[0]
    eikonal_seconds = _SOLVES * n_nodes * n_elements * _EIKONAL_SECONDS_PER_NODE_PER_SOURCE
    print(
        f"head ({cfg.grid.region}, {cfg.grid.spacing * 1e3:g} mm): about "
        f"{estimate_runtime_seconds(cfg):.0f} s, {bytes_to_gib(estimate_memory_bytes(cfg)):.2f} "
        f"GiB; wave grid {grid.shape} "
        f"({n_nodes:.2e} nodes) x {n_elements} elements x {_SOLVES} media: about "
        f"{eikonal_seconds / 60:.1f} min of eikonal solves"
    )

    head = generate_head(cfg, SeedTree(args.seed))
    frame = default_frame(head, cfg)
    if not frame_fits(head, frame, grid):
        print("error: the wave grid reaches outside the head volume; reduce --width or --depth")
        return 1
    medium = sample_frame(head, frame, grid, head.materials)
    provenance = {
        "config": str(Path(args.config)),
        "config_hash": config_hash(cfg)[:12],
        "seed": args.seed,
        "commit": git_commit(),
    }
    payload = build_scene3d_payload(head, medium, transducer, args.wavefronts, provenance)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload, SCENE3D_TEMPLATE_PATH), encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size / 2**20:.1f} MiB); open it in a browser")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
