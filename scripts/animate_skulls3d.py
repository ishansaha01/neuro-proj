"""Animated slices through the skull: the true sound speed beside the CT-visible start and
every fitted skull, with each one's error.

Usage: ``python scripts/animate_skulls3d.py --speeds outputs/guide_speed/seed0/speeds.npz
--hidden "Fitted (8a)=outputs/refine_speed/signal/hidden.npy" --maps
"Exp. 11=outputs/guide_speed/seed0/speeds.npz" "Exp. 11b=outputs/guide_speed/skull_basis/speeds.npz"
--out results/figures/skull_maps``.

``--speeds`` is a `scripts/guide_skull_speed3d.py` ``speeds.npz``: it holds the subject's
true speed (`c_true`), the CT-visible speed (`c_visible`, the idealised CT: the true speed
minus `hidden_c`) and the skull mask, on the acoustic grid. Every ``--hidden`` file is a
`scripts/refine_skull_speed3d.py` ``hidden.npy`` (its speed is `c_visible` plus it); every
``--maps`` file is another ``speeds.npz`` whose ``final`` map is shown, or the map named after
a colon (``NAME=PATH:start`` for the CT formula's map that a guided fit started from).

Columns: true skull, CT-visible start (left out with ``--no-ct-visible``), then each
``--maps`` and then each ``--hidden`` skull in order; ``--main NAME`` frames one column as the main
result. ``--seed`` names the subject in the titles. Rows of every frame, at one
depth inside the skull: sound speed [m/s]; error against the true speed [m/s]; a side
(x–z) slice through the centre with the frame's depth marked. Column titles give, over every
skull voxel, the RMS speed error and the correlation of the map's hidden part (map minus
`c_visible`) with `hidden_c`, the quantities of `refine_skull_speed3d.py`'s result.

Writes ``skull_maps.gif`` (down through the skull and back), ``skull_maps.png`` (three
depths) and ``skull_maps.json`` (the column scores).
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import git_commit
from neurosim.data.volume import VolumeRunConfig, matrix_transducer, medium_grid_3d

TRUE = "True skull"
START = "CT-visible start"
ERROR_LIMIT = 600.0  # m/s, colour range of the error row (about 2.3 x hidden_c's RMS, 260 m/s)
FRAMES_PER_SECOND = 4
MAIN_COLOUR = "#00b894"
TITLE_WIDTH = 16  # characters per title line


def framed(ax) -> None:
    """Mark `ax` as the main result's."""
    for spine in ax.spines.values():
        spine.set_edgecolor(MAIN_COLOUR)
        spine.set_linewidth(1.6)


def named_paths(items: list[str]) -> list[tuple[str, str]]:
    """``NAME=PATH`` arguments as (name, path) pairs, in order."""
    return [tuple(item.split("=", 1)) for item in items]


def map_path(path: str) -> tuple[str, str]:
    """A ``--maps`` path as (npz path, key): ``PATH:KEY``, or ``PATH`` for its ``final`` map."""
    file, _, key = path.rpartition(":")
    return (file, key) if file.endswith(".npz") else (path, "final")


def main(argv: list[str]) -> int:
    """Load every skull, score it and draw the slices."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sim3d_demo.yaml")
    parser.add_argument("--speeds", required=True, help="guide_skull_speed3d.py speeds.npz")
    parser.add_argument("--hidden", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--maps", nargs="*", default=[], metavar="NAME=PATH[:KEY]")
    parser.add_argument("--ct-visible", action=argparse.BooleanOptionalAction, default=True,
                        help="show the CT-visible start")
    parser.add_argument("--main", help="name of the column to frame as the main result")
    parser.add_argument("--seed", type=int, default=0, help="the subject, for the titles")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    grid = medium_grid_3d(cfg, matrix_transducer(cfg))

    reference = np.load(args.speeds)
    skull = reference["skull"]
    c_true = reference["c_true"].astype(np.float64)
    c_visible = reference["c_visible"].astype(np.float64)
    hidden_true = reference["hidden_c"].astype(np.float64)
    if c_true.shape != grid.shape:
        raise ValueError(f"speeds of shape {c_true.shape} on a grid of shape {grid.shape}")
    skulls = {TRUE: c_true, START: c_visible} if args.ct_visible else {TRUE: c_true}
    for name, path in named_paths(args.maps):
        file, key = map_path(path)
        skulls[name] = np.load(file)[key].astype(np.float64)
    skulls.update((name, c_visible + np.load(path).astype(np.float64))
                  for name, path in named_paths(args.hidden))
    if args.main is not None and args.main not in skulls:
        raise ValueError(f"--main {args.main!r} is not a column: {list(skulls)}")

    scores = {}
    for name, speed in skulls.items():
        hidden = speed[skull] - c_visible[skull]
        scores[name] = {
            "rms_error": float(np.sqrt(np.mean((speed[skull] - c_true[skull]) ** 2))),
            "hidden_correlation": (float(np.corrcoef(hidden, hidden_true[skull])[0, 1])
                                   if np.ptp(hidden) > 0 else None),
        }
        print(f"  {scores[name]['rms_error']:6.1f} m/s RMS  "
              f"r {scores[name]['hidden_correlation']}  {name}", flush=True)

    depths = np.flatnonzero(skull.any(axis=(0, 1)))
    centre_y = grid.shape[1] // 2
    mm = 1e3
    x_edges = [grid.origin[0] * mm, (grid.origin[0] + grid.spacing * grid.shape[0]) * mm]
    y_edges = [grid.origin[1] * mm, (grid.origin[1] + grid.spacing * grid.shape[1]) * mm]
    z_of = lambda k: (grid.origin[2] + grid.spacing * (k + 0.5)) * mm  # noqa: E731
    en_face_extent = [x_edges[0], x_edges[1], y_edges[1], y_edges[0]]
    side_rows = slice(max(depths[0] - 4, 0), min(depths[-1] + 5, grid.shape[2]))
    side_extent = [x_edges[0], x_edges[1], z_of(side_rows.stop - 1) + 0.25,
                   z_of(side_rows.start) - 0.25]
    speed_range = tuple(float(v) for v in np.percentile(c_true[skull], [1, 99]))
    speed_style = {"cmap": "magma", "vmin": speed_range[0], "vmax": speed_range[1],
                   "interpolation": "nearest"}
    error_style = {"cmap": "RdBu_r", "vmin": -ERROR_LIMIT, "vmax": ERROR_LIMIT,
                   "interpolation": "nearest"}

    def in_skull(volume: np.ndarray) -> np.ndarray:
        return np.where(skull, volume, np.nan)

    def title(name: str) -> str:
        head = textwrap.fill(name, TITLE_WIDTH)
        if name == TRUE:
            return f"{head}\n(reference)"
        r = scores[name]["hidden_correlation"]
        hidden = "hidden r —" if r is None else f"hidden r {r:.2f}"
        return f"{head}\nRMS error {scores[name]['rms_error']:.0f} m/s\n{hidden}"

    def decorate(title_ax, axes, name: str) -> None:
        """Title the column; frame it if it is the main result."""
        title_ax.set_title(title(name), fontweight="bold" if name == args.main else "normal")
        if name == args.main:
            for ax in axes:
                framed(ax)

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "font.family": "sans-serif"})
    names = list(skulls)
    n = len(names)

    def build(fig, grid_spec, k: int):
        """Draw the three rows at depth index `k`; return the artists that change per frame."""
        changing = []
        for c, name in enumerate(names):
            speed = in_skull(skulls[name])
            error = in_skull(skulls[name] - c_true)
            top = fig.add_subplot(grid_spec[0, c])
            middle = fig.add_subplot(grid_spec[1, c])
            bottom = fig.add_subplot(grid_spec[2, c])
            for ax in (top, middle, bottom):
                ax.set_facecolor("#d3d1c7")
                ax.set_xticks([])
                ax.set_yticks([])
            speed_image = top.imshow(speed[:, :, k].T, extent=en_face_extent, **speed_style)
            error_image = middle.imshow(error[:, :, k].T, extent=en_face_extent, **error_style)
            bottom.imshow(speed[:, centre_y, side_rows].T, extent=side_extent, aspect="auto",
                          **speed_style)
            line = bottom.axhline(z_of(k), color="#00b894", lw=1.2)
            decorate(top, (top, middle, bottom), name)
            if c == 0:
                top.set_ylabel("sound speed\n(en face)")
                middle.set_ylabel("error vs true")
                bottom.set_ylabel("side slice,\ndepth (mm)")
                bottom.set_yticks([round(z_of(depths[0])), round(z_of(depths[-1]))])
            changing.append((speed, error, speed_image, error_image, line))
        return changing, speed_image, error_image

    # Static figure: three depths through the skull, speed and error. The depths are spread
    # over the slices that are at least half skull, so the slices show bone, not its outline.
    coverage = skull.mean(axis=(0, 1))
    full = depths[coverage[depths] >= 0.5]
    shown = [int(full[len(full) // 6]), int(full[len(full) // 2]), int(full[5 * len(full) // 6])]
    fig, axes = plt.subplots(2 * len(shown), n, figsize=(1.25 * n + 1.2, 1.25 * 2 * len(shown)),
                             dpi=250, gridspec_kw={"hspace": 0.08, "wspace": 0.05,
                                                   "right": 0.86})
    for r, k in enumerate(shown):
        for c, name in enumerate(names):
            speed_image = axes[2 * r, c].imshow(in_skull(skulls[name])[:, :, k].T,
                                                extent=en_face_extent, **speed_style)
            error_image = axes[2 * r + 1, c].imshow(in_skull(skulls[name] - c_true)[:, :, k].T,
                                                    extent=en_face_extent, **error_style)
            if c == 0:
                axes[2 * r, c].set_ylabel(f"{z_of(k):.1f} mm\nspeed")
                axes[2 * r + 1, c].set_ylabel(f"{z_of(k):.1f} mm\nerror")
            if r == 0:
                decorate(axes[0, c], axes[:, c], name)
    for ax in axes.flat:
        ax.set_facecolor("#d3d1c7")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(speed_image, cax=fig.add_axes([0.88, 0.55, 0.015, 0.3]),
                 label="sound speed (m/s), rows 1, 3, 5")
    fig.colorbar(error_image, cax=fig.add_axes([0.88, 0.15, 0.015, 0.3]),
                 label="speed − true speed (m/s), rows 2, 4, 6")
    fig.suptitle(f"Subject {args.seed}'s skull, en face slices at three depths "
                 f"({grid.spacing * mm:.1f} mm grid, {x_edges[1] - x_edges[0]:.0f} mm across; "
                 f"gray: outside the skull)",
                 y=0.995, fontsize=7)
    fig.savefig(out / "skull_maps.png", bbox_inches="tight")
    plt.close(fig)

    # Animation: down through the skull and back up.
    fig = plt.figure(figsize=(1.3 * n + 1.3, 5.6), dpi=140)
    grid_spec = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.55], hspace=0.12, wspace=0.05,
                                 right=0.88, top=0.76, bottom=0.04)
    changing, speed_image, error_image = build(fig, grid_spec, int(depths[0]))
    fig.colorbar(speed_image, cax=fig.add_axes([0.9, 0.48, 0.012, 0.26]),
                 label="sound speed (m/s)")
    fig.colorbar(error_image, cax=fig.add_axes([0.9, 0.19, 0.012, 0.24]),
                 label="speed − true (m/s)")
    stamp = fig.suptitle("", y=0.995)
    order = list(depths) + list(depths[-2:0:-1])

    def draw(frame: int):
        k = int(order[frame])
        for speed, error, speed_image, error_image, line in changing:
            speed_image.set_data(speed[:, :, k].T)
            error_image.set_data(error[:, :, k].T)
            line.set_ydata([z_of(k), z_of(k)])
        stamp.set_text(f"Subject {args.seed}'s skull at {z_of(k):.1f} mm depth (green line in the "
                       f"side slices). Gray: outside the skull.")
        return [a for row in changing for a in row[2:]] + [stamp]

    FuncAnimation(fig, draw, frames=len(order), blit=False).save(
        out / "skull_maps.gif", writer=PillowWriter(fps=FRAMES_PER_SECOND))
    plt.close(fig)

    (out / "skull_maps.json").write_text(json.dumps(
        {"scores": scores, "depths_mm": [z_of(int(k)) for k in depths],
         "speed_range": speed_range, "error_limit": ERROR_LIMIT,
         "git_commit": git_commit(), "args": vars(args)}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
