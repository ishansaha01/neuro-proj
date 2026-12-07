"""The three subjects' skulls in 3D and by depth: where the skull sits between the probe and
the imaging volume, how its sound speed varies inside, the part CT cannot see and the part
the fit recovered.

Usage: ``python scripts/animate_subject_skulls3d.py --seeds 0 1 2 --fits
"0=results/refine_speed/signal" "1=results/refine_speed/seed1_signal"
"2=results/refine_speed/seed2_signal" --out results/figures/subject_skulls``.

Each subject's medium is rebuilt from the config and its seed, as `recon.skull_fit3d` does:
the true sound speed, the CT-visible one (`remove_hidden_sound_speed`, the idealised CT) and
the skull mask, on the acoustic grid. Every ``--fits`` directory is a
`scripts/refine_skull_speed3d.py` output: its ``hidden.npy`` is the fitted hidden speed and
its ``result.json`` gives the scores in the column titles (PSF correlation of the CT-visible
start and of the fit, hidden-speed correlation and RMS error over the skull).

Rows of every frame, one column per subject:

1. a 3D block of the skull (bone-coloured outer surface, its cut faces coloured by the true
   speed), the probe at depth 0 and the imaging volume as a box, turning, with the frame's
   depth as a green plane;
2. the true speed in an en face slice at that depth;
3. the hidden speed there, the part of the true speed CT cannot see;
4. the fitted hidden speed there (blank for a subject without a fit);
5. a side (x–z) slice of the true speed from the probe down through the imaging volume,
   with the frame's depth as a green line.

Writes ``subject_skulls.gif`` (down through the skull and back while the blocks turn once),
``subject_skulls.png`` (the middle of the skull) and ``subject_skulls.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LightSource, ListedColormap, Normalize

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import git_commit
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    VolumeRunConfig,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    subject_medium_3d,
)
from neurosim.head.ablations import remove_hidden_sound_speed
from neurosim.head.generate import generate_head
from neurosim.head.materials import skull_mask

HIDDEN_LIMIT = 600.0  # m/s, colour range of the hidden-speed rows (about 2.4 x its RMS)
SPEED_RANGE = (1450.0, 3300.0)  # m/s: water to the fastest skull voxels (99th percentile)
FRAMES_PER_SECOND = 5
BONE = "#e8dcc4"
CUT = "#00b894"
MM = 1e3


def named_paths(items: list[str]) -> dict[int, Path]:
    """``SEED=PATH`` arguments as {seed: path}."""
    return {int(seed): Path(path) for seed, path in (item.split("=", 1) for item in items)}


def main(argv: list[str]) -> int:
    """Rebuild every subject's skull, load its fit and draw the figure and the animation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sim3d_demo.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--fits", nargs="*", default=[], metavar="SEED=DIR")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    transducer = matrix_transducer(cfg)
    grid = medium_grid_3d(cfg, transducer)
    voxels = cfg.voxels.grid()
    fits = named_paths(args.fits)

    subjects = []
    for seed in args.seeds:
        head = generate_head(cfg.head, SeedTree(seed))
        true = subject_medium_3d(head, probe_frame(head, cfg), grid, cfg)
        skull = skull_mask(true.labels)
        speed = true.sound_speed.astype(np.float64)
        hidden = speed - remove_hidden_sound_speed(true).sound_speed
        fitted, result = None, None
        if seed in fits:
            fitted = np.load(fits[seed] / "hidden.npy").astype(np.float64)
            result = json.loads((fits[seed] / "result.json").read_text(encoding="utf-8"))
            if fitted.shape != grid.shape or result["root_seed"] != seed:
                raise ValueError(f"fit {fits[seed]} is not subject {seed}'s on this grid")
        depth_index = np.flatnonzero(skull.any(axis=(0, 1)))
        thickness = skull.sum(axis=2) * grid.spacing * MM
        subjects.append({
            "seed": seed, "speed": speed, "skull": skull, "hidden": hidden,
            "fitted": fitted, "result": result,
            "summary": {
                "skull_depth_mm": [float((grid.origin[2] + grid.spacing * k) * MM)
                                   for k in (depth_index[0], depth_index[-1] + 1)],
                "thickness_mm": [float(np.min(thickness)), float(np.median(thickness)),
                                 float(np.max(thickness))],
                "hidden_rms": float(np.sqrt(np.mean(hidden[skull] ** 2))),
                "skull_speed_percentiles": [float(v) for v in
                                            np.percentile(speed[skull], [1, 50, 99])],
            },
        })
        print(json.dumps({"seed": seed, **subjects[-1]["summary"]}), flush=True)

    # Geometry in mm, probe frame: x lateral, y elevation, z depth below the array face.
    nx, ny, nz = grid.shape
    x = (grid.origin[0] + grid.spacing * (np.arange(nx) + 0.5)) * MM
    y = (grid.origin[1] + grid.spacing * (np.arange(ny) + 0.5)) * MM
    z_of = lambda k: (grid.origin[2] + grid.spacing * (k + 0.5)) * MM  # noqa: E731
    x_edges = (grid.origin[0] * MM, (grid.origin[0] + grid.spacing * nx) * MM)
    y_edges = (grid.origin[1] * MM, (grid.origin[1] + grid.spacing * ny) * MM)
    box = [((voxels.origin[i] - 0.5 * voxels.spacing) * MM,
            (voxels.origin[i] + voxels.spacing * (voxels.shape[i] - 0.5)) * MM) for i in range(3)]
    half_x = 0.5 * transducer.n_x * transducer.pitch * MM
    half_y = 0.5 * transducer.n_y * transducer.pitch * MM
    deepest = int(np.ceil((box[2][1] - grid.origin[2] * MM) / (grid.spacing * MM)))
    side_rows = slice(0, min(deepest + 2, nz))
    side_extent = [x_edges[0], x_edges[1], z_of(side_rows.stop - 1) + 0.25, z_of(0) - 0.25]
    en_face_extent = [x_edges[0], x_edges[1], y_edges[1], y_edges[0]]
    skull_depths = np.flatnonzero(np.any([s["skull"].any(axis=(0, 1)) for s in subjects], axis=0))
    speed_norm = Normalize(*SPEED_RANGE)
    speed_style = {"cmap": "magma", "vmin": SPEED_RANGE[0], "vmax": SPEED_RANGE[1],
                   "interpolation": "nearest"}
    hidden_style = {"cmap": "RdBu_r", "vmin": -HIDDEN_LIMIT, "vmax": HIDDEN_LIMIT,
                    "interpolation": "nearest"}
    shade = LightSource(azdeg=315, altdeg=45)

    def draw_block(ax, subject: dict) -> None:
        """The imaging-volume box, the skull's four cut faces coloured by the true speed
        (transparent outside the skull), its shaded outer surface and the probe: drawn in
        that order (explicit zorders, the axes do no depth sorting), back to front for a
        view from above."""
        skull, speed = subject["skull"], subject["speed"]
        (x0, x1), (y0, y1), (z0, z1) = box
        for zz in (z0, z1):
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], zz, color="#378add", lw=0.8,
                    zorder=1)
        for xx, yy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            ax.plot([xx, xx], [yy, yy], [z0, z1], color="#378add", lw=0.8, zorder=1)
        top = (grid.origin[2] + grid.spacing * np.argmax(skull, axis=2)) * MM
        X, Y = np.meshgrid(x, y, indexing="ij")
        relief = shade.shade(-top, cmap=ListedColormap([BONE, BONE]),
                             blend_mode="soft", vert_exag=4)
        rows = np.flatnonzero(skull.any(axis=(0, 1)))
        z_cut = np.array([z_of(k) for k in rows])

        def face(slice_speed: np.ndarray, slice_skull: np.ndarray) -> np.ndarray:
            colours = plt.get_cmap("magma")(speed_norm(slice_speed))
            colours[~slice_skull, 3] = 0.0
            return colours

        for axis, fixed in (("x", 0), ("x", -1), ("y", 0), ("y", -1)):
            if axis == "x":  # a face at fixed x: coordinates (y, z)
                U, Z = np.meshgrid(y, z_cut, indexing="ij")
                F = np.full_like(U, x[fixed])
                colours = face(speed[fixed][:, rows], skull[fixed][:, rows])
                ax.plot_surface(F, U, Z, facecolors=colours, rstride=1, cstride=1,
                                linewidth=0, antialiased=False, shade=False, zorder=2)
            else:  # a face at fixed y: coordinates (x, z)
                U, Z = np.meshgrid(x, z_cut, indexing="ij")
                F = np.full_like(U, y[fixed])
                colours = face(speed[:, fixed][:, rows], skull[:, fixed][:, rows])
                ax.plot_surface(U, F, Z, facecolors=colours, rstride=1, cstride=1,
                                linewidth=0, antialiased=False, shade=False, zorder=2)
        ax.plot_surface(X, Y, top, facecolors=relief, rstride=2, cstride=2, linewidth=0,
                        antialiased=False, shade=False, zorder=3)
        probe = np.array([[-half_x, -half_y], [half_x, -half_y], [half_x, half_y],
                          [-half_x, half_y], [-half_x, -half_y]])
        ax.plot(probe[:, 0], probe[:, 1], 0.0, color="#444441", lw=1.5, zorder=4)
        ax.set_xlim(*x_edges)
        ax.set_ylim(*y_edges)
        ax.set_zlim(box[2][1], 0.0)
        ax.set_box_aspect((x_edges[1] - x_edges[0], y_edges[1] - y_edges[0], box[2][1]))
        ax.set_xticks([-10, 0, 10])
        ax.set_yticks([-10, 0, 10])
        ax.set_zticks([0, 10, 20, 30])
        ax.tick_params(labelsize=5, pad=0)
        ax.set_zlabel("depth (mm)", fontsize=5, labelpad=-6)

    def cut_plane(ax, depth: float):
        X, Y = np.meshgrid(x_edges, y_edges, indexing="ij")
        return ax.plot_surface(X, Y, np.full_like(X, depth), color=CUT, alpha=0.3,
                               linewidth=0, shade=False, zorder=5)

    def title(subject: dict) -> str:
        s = subject["summary"]
        lines = [f"Subject {subject['seed']}",
                 f"skull {s['skull_depth_mm'][0]:.0f}–{s['skull_depth_mm'][1]:.0f} mm deep, "
                 f"{s['thickness_mm'][1]:.1f} mm thick",
                 f"hidden speed RMS {s['hidden_rms']:.0f} m/s"]
        if subject["result"] is not None:
            scores = subject["result"]["scores"]
            lines.append(f"PSF r {scores['start']['operator']['psf_correlation']:.2f} (CT) → "
                         f"{scores['final']['operator']['psf_correlation']:.2f} (fit)")
        return "\n".join(lines)

    def fit_label(subject: dict) -> str:
        r = subject["result"]
        if r is None:
            return "no fit"
        return f"r {r['hidden_correlation']:.2f}, RMS error {r['hidden_rms_error']:.0f} m/s"

    def in_skull(subject: dict, volume: np.ndarray | None) -> np.ndarray:
        if volume is None:
            return np.full(grid.shape, np.nan)
        return np.where(subject["skull"], volume, np.nan)

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "font.family": "sans-serif"})
    n = len(subjects)
    row_names = ["3D block\n(blue box: imaging\nvolume; black: probe)",
                 "true sound speed\n(en face)", "hidden speed\n(what CT misses)",
                 "fitted hidden\nspeed", "side slice\n(x–z), depth (mm)"]

    def build(fig, k: int):
        """Draw every row at depth index `k`; return the 3D axes and the changing artists."""
        spec = fig.add_gridspec(5, n, height_ratios=[1.7, 1, 1, 1, 1.25], hspace=0.28,
                                wspace=0.08, left=0.1, right=0.87, top=0.9, bottom=0.03)
        blocks, changing = [], []
        for c, subject in enumerate(subjects):
            block = fig.add_subplot(spec[0, c], projection="3d", computed_zorder=False)
            draw_block(block, subject)
            block.view_init(elev=22, azim=-60)
            block.set_title(title(subject), pad=0)
            plane = cut_plane(block, z_of(k))
            axes = [fig.add_subplot(spec[r, c]) for r in range(1, 5)]
            for ax in axes:
                ax.set_facecolor("#d3d1c7")
                ax.set_xticks([])
                ax.set_yticks([])
            volumes = (in_skull(subject, subject["speed"]), in_skull(subject, subject["hidden"]),
                       in_skull(subject, subject["fitted"]))
            images = [axes[0].imshow(volumes[0][:, :, k].T, extent=en_face_extent,
                                     **speed_style),
                      axes[1].imshow(volumes[1][:, :, k].T, extent=en_face_extent,
                                     **hidden_style),
                      axes[2].imshow(volumes[2][:, :, k].T, extent=en_face_extent,
                                     **hidden_style)]
            axes[2].set_title(fit_label(subject), fontsize=6, pad=2)
            axes[3].imshow(subject["speed"][:, ny // 2, side_rows].T, extent=side_extent,
                           aspect="auto", **speed_style)
            (bx0, bx1), _, (bz0, bz1) = box
            axes[3].plot([bx0, bx1, bx1, bx0, bx0], [bz0, bz0, bz1, bz1, bz0], color="#378add",
                         lw=0.8)
            line = axes[3].axhline(z_of(k), color=CUT, lw=1.2)
            axes[3].set_yticks([0, 10, 20, 30])
            if c == 0:
                block.text2D(-0.32, 0.5, row_names[0], transform=block.transAxes, ha="center",
                             va="center", rotation=90, fontsize=6)
                for ax, name in zip(axes, row_names[1:]):
                    ax.set_ylabel(name, fontsize=6)
            else:
                axes[3].set_yticklabels([])
            blocks.append([block, plane])
            changing.append((volumes, images, line))
        fig.colorbar(images[0], cax=fig.add_axes([0.89, 0.42, 0.012, 0.14]),
                     label="sound speed (m/s)")
        fig.colorbar(images[1], cax=fig.add_axes([0.89, 0.2, 0.012, 0.14]),
                     label="hidden speed (m/s)")
        return blocks, changing

    def update(blocks, changing, k: int, azimuth: float) -> None:
        for entry in blocks:
            entry[1].remove()
            entry[1] = cut_plane(entry[0], z_of(k))
            entry[0].view_init(elev=22, azim=azimuth)
        for volumes, images, line in changing:
            for volume, image in zip(volumes, images):
                image.set_data(volume[:, :, k].T)
            line.set_ydata([z_of(k), z_of(k)])

    caption = ("Gray: outside the skull. Hidden speed = true − CT-visible speed; the fit "
               "estimates it from the power Doppler images alone.")

    # Static figure: the middle of the skull.
    middle = int(skull_depths[len(skull_depths) // 2])
    fig = plt.figure(figsize=(2.2 * n + 1.6, 9.2), dpi=220)
    build(fig, middle)
    fig.suptitle(f"The three subjects' skulls at {z_of(middle):.1f} mm depth (green plane and "
                 f"line).\n{caption}", y=0.985, fontsize=7)
    fig.savefig(out / "subject_skulls.png", bbox_inches="tight")
    plt.close(fig)

    # Animation: down through the skull and back up while the blocks turn once.
    order = list(skull_depths) + list(skull_depths[-2:0:-1])
    fig = plt.figure(figsize=(2.2 * n + 1.6, 9.2), dpi=110)
    blocks, changing = build(fig, int(order[0]))
    stamp = fig.suptitle("", y=0.985, fontsize=7)

    def draw(frame: int):
        k = int(order[frame])
        update(blocks, changing, k, -60.0 + 360.0 * frame / len(order))
        stamp.set_text(f"The three subjects' skulls at {z_of(k):.1f} mm depth (green plane and "
                       f"line).\n{caption}")
        return []

    FuncAnimation(fig, draw, frames=len(order), blit=False).save(
        out / "subject_skulls.gif", writer=PillowWriter(fps=FRAMES_PER_SECOND))
    plt.close(fig)

    (out / "subject_skulls.json").write_text(json.dumps(
        {"subjects": {s["seed"]: {**s["summary"],
                                  "fit": None if s["result"] is None else {
                                      "psf_correlation_start":
                                          s["result"]["scores"]["start"]["operator"]
                                          ["psf_correlation"],
                                      "psf_correlation_fit":
                                          s["result"]["scores"]["final"]["operator"]
                                          ["psf_correlation"],
                                      "hidden_correlation": s["result"]["hidden_correlation"],
                                      "hidden_rms_error": s["result"]["hidden_rms_error"]}}
                      for s in subjects},
         "depths_mm": [z_of(int(k)) for k in skull_depths], "speed_range": SPEED_RANGE,
         "hidden_limit": HIDDEN_LIMIT, "git_commit": git_commit(), "args": vars(args)},
        indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
