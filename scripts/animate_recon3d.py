"""Side-by-side images of one subject: truth, sensor images and every reconstruction.

Usage: ``python scripts/animate_recon3d.py --subject outputs/recon3d/seed0 --run
outputs/sim3d/run3d.h5 --prior-data outputs/prior3d/dataset.npz --operators
"MAP, fitted skull (8a)=outputs/refine_speed/signal/op_final.npy" ... --volumes
"Diffusion, exp. 12=outputs/dps_evidence/seed0/dps_skull_das_fitted.npy" ... --out DIR``.

Columns, in order: the true blood volume; the sensor's noise-free images (`Subject.problem`)
and the run's noisy ones (`recon.control3d.noisy_images`); the Gaussian-prior MAP at the
evidence's noise level (`recon.volume_inverse.operator_evidence`, as
`scripts/score_structure3d.py`) with every ``--operators`` file (raw units, divided by the
noise floor); then every ``--volumes`` file (n_images, nx, ny, nz), such as the diffusion
reconstructions of `scripts/recon3d_dps.py`. Every reconstruction uses the noise-free images.

Two rows of every frame, both en face slices through the truth's peak response:
- **As it looks:** the truth and the reconstructions as blood volume on the truth's colour
  range; the sensor's power Doppler in dB on its own range (the noisy one with the
  electronic floor added back, as recorded).
- **Change from rest, one scale:** `recon.metrics.reconstruction_volumes`, the step R^2
  scores. Each column's change from the mean rest image is mapped onto the truth's change
  by a gain and offset fitted on the other folds, and shown on the held-out images. Each
  column's label gives its R^2 (`Subject.score`).

Writes ``recon_frames.png`` (the two highest- and two lowest-response images and the
task-minus-rest map), ``recon_frames.gif`` (every image in time order, with the time course
of the peak voxel) and ``recon_frames.json`` (R^2 per column, peak voxel, colour ranges).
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

from animate_skulls3d import TITLE_WIDTH, framed
from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import git_commit
from neurosim.data.volume import VolumeRunConfig
from neurosim.recon.control3d import load_subject, noisy_images
from neurosim.recon.metrics import reconstruction_volumes, task_change_map
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_prior,
    operator_evidence,
)

SERIES = "skull_das"
TRUTH = "Ground truth"
SENSOR_CLEAN = "Sensor only (noise-free)"
SENSOR_NOISY = "Sensor only (as recorded, noisy)"
SENSOR_RANGE_DB = 30.0  # displayed dynamic range of the power Doppler images
FRAMES_PER_SECOND = 6
# Fixed categorical order for the time-course lines (dataviz skill palette, light mode).
LINE_COLOURS = ["#1a1a1a", "#878787", "#c2c2c2", "#257de0", "#f2a600", "#00b894", "#f47230",
                "#ee7fac", "#6a4ce2"]


def named_paths(items: list[str]) -> list[tuple[str, str]]:
    """``NAME=PATH`` arguments as (name, path) pairs, in order."""
    return [tuple(item.split("=", 1)) for item in items]


def power_db(power: np.ndarray) -> np.ndarray:
    """Power Doppler [noise-floor units] in dB relative to its maximum over all images."""
    positive = np.maximum(power, 1e-12)
    return 10.0 * np.log10(positive / positive.max())


def main(argv: list[str]) -> int:
    """Reconstruct, calibrate and draw every column."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sim3d_demo.yaml")
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--operators", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--volumes", nargs="*", default=[], metavar="NAME=PATH")
    parser.add_argument("--main", help="name of the column to frame as the main result")
    parser.add_argument("--seed", type=int, default=0, help="the subject, for the titles")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    voxels = from_dict(VolumeRunConfig, load_yaml(args.config)).voxels.grid()

    subject = load_subject(args.subject)
    floor = subject.noise_floor(SERIES)[:, None]
    _, images = subject.problem(SERIES, f"op_{SERIES}")
    noisy = noisy_images(subject, args.run, SERIES)
    estimates = {SENSOR_CLEAN: subject.volumes(images), SENSOR_NOISY: subject.volumes(noisy)}
    looks = {TRUTH: subject.truth, SENSOR_CLEAN: power_db(subject.volumes(images)),
             SENSOR_NOISY: power_db(subject.volumes(noisy + 1.0))}
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    for name, path in named_paths(args.operators):
        b = np.load(path).astype(np.float64) / floor
        estimates[name] = subject.volumes(operator_evidence(
            b, images, prior, subject.cell_volume, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID).estimate)
    estimates.update((name, np.load(path)) for name, path in named_paths(args.volumes))

    changes, r2 = {}, {}
    for name, volumes in estimates.items():
        true_change, estimated_change = reconstruction_volumes(
            volumes, subject.truth, subject.labels, subject.mask, subject.folds)
        changes.setdefault(TRUTH, true_change)
        changes[name] = estimated_change
        looks.setdefault(name, volumes)
        r2[name] = float(subject.score(volumes))
        print(f"  {r2[name]:+.3f} R2  {name}", flush=True)
    columns = list(changes)

    labels = subject.labels
    true_map = task_change_map(changes[TRUTH], labels)
    peak = np.unravel_index(np.argmax(np.where(subject.mask, true_map, -np.inf)), true_map.shape)
    depth_mm = (voxels.origin[2] + voxels.spacing * peak[2]) * 1e3
    response = changes[TRUTH][:, peak[0], peak[1], peak[2]]
    change_limit = float(np.max(np.abs(changes[TRUTH][:, subject.mask])))
    blood_range = tuple(float(v) for v in np.percentile(subject.truth[:, :, :, peak[2]], [1, 99]))
    half = (np.array(subject.shape) - 1) / 2 * voxels.spacing * 1e3
    extent = [-half[0], half[0], half[1], -half[1]]

    def look_style(name: str) -> dict:
        if name in (SENSOR_CLEAN, SENSOR_NOISY):
            return {"cmap": "gray", "vmin": -SENSOR_RANGE_DB, "vmax": 0.0}
        return {"cmap": "hot", "vmin": blood_range[0], "vmax": blood_range[1]}

    change_style = {"cmap": "RdBu_r", "vmin": -change_limit, "vmax": change_limit}

    def en_face(volume: np.ndarray) -> np.ndarray:
        return volume[:, :, peak[2]].T

    def title(name: str) -> str:
        head = textwrap.fill(name, TITLE_WIDTH)
        return head if name == TRUTH else f"{head}\nR² {r2[name]:.2f}"

    def decorate(title_ax, axes, name: str) -> None:
        """Title the column; frame it if it is the main result."""
        title_ax.set_title(title(name), fontweight="bold" if name == args.main else "normal")
        if name == args.main:
            for ax in axes:
                framed(ax)

    def bare(ax) -> None:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "font.family": "sans-serif"})
    n = len(columns)

    # Static figure: the two highest- and two lowest-response images, and the task-minus-rest map.
    order = np.argsort(response)
    shown = [("high response", int(order[-1])), ("high response", int(order[-2])),
             ("low response", int(order[0])), ("low response", int(order[1]))]
    rows = 1 + len(shown) + 1
    fig, axes = plt.subplots(rows, n, figsize=(1.0 * n + 1.4, 1.05 * rows + 1.2), dpi=250,
                             gridspec_kw={"hspace": 0.1, "wspace": 0.05, "top": 0.8})
    index = shown[0][1]
    for c, name in enumerate(columns):
        look = axes[0, c].imshow(en_face(looks[name][index]), extent=extent,
                                 interpolation="nearest", **look_style(name))
        if name not in (SENSOR_CLEAN, SENSOR_NOISY):
            blood_look = look
        for r, (kind, i) in enumerate(shown, start=1):
            change = axes[r, c].imshow(en_face(changes[name][i]), extent=extent,
                                       interpolation="nearest", **change_style)
            if c == 0:
                axes[r, c].set_ylabel(f"image {i + 1}\n({kind})")
        mapped = axes[-1, c].imshow(en_face(task_change_map(changes[name], labels)),
                                    extent=extent, interpolation="nearest", **change_style)
        decorate(axes[0, c], axes[:, c], name)
    axes[0, 0].set_ylabel(f"as it looks\nimage {index + 1}")
    axes[-1, 0].set_ylabel("task − rest\nmean change")
    for ax in axes.flat:
        bare(ax)
    fig.colorbar(blood_look, ax=axes[0, :], fraction=0.012, pad=0.01, label="blood volume")
    fig.colorbar(change, ax=axes[1:, :], fraction=0.012, pad=0.01,
                 label="change from rest (truth's units)")
    fig.suptitle(f"Subject {args.seed}, en face slices at {depth_mm:.0f} mm depth (the truth's "
                 f"peak response). Row 1, as it looks: blood volume (hot), sensor power Doppler in "
                 f"dB, 0 to −{SENSOR_RANGE_DB:.0f} (gray).\nRows 2–6: change from rest of "
                 f"held-out images, every column on the truth's scale as R² scores it.",
                 y=0.95, fontsize=7)
    fig.savefig(out / "recon_frames.png", bbox_inches="tight")
    plt.close(fig)

    # Animation: every image in time order, both rows, and the peak voxel's time course.
    fig = plt.figure(figsize=(1.1 * n + 1.0, 5.4), dpi=140)
    grid = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.9], hspace=0.3, wspace=0.05,
                            top=0.74, bottom=0.08)
    artists = []
    for c, name in enumerate(columns):
        top, middle = fig.add_subplot(grid[0, c]), fig.add_subplot(grid[1, c])
        artists.append((top.imshow(en_face(looks[name][0]), extent=extent,
                                   interpolation="nearest", **look_style(name)),
                        middle.imshow(en_face(changes[name][0]), extent=extent,
                                      interpolation="nearest", **change_style)))
        decorate(top, (top, middle), name)
        bare(top)
        bare(middle)
        if c == 0:
            top.set_ylabel("as it looks")
            middle.set_ylabel("change from rest\n(one scale)")
    trace = fig.add_subplot(grid[2, :-2])
    times = np.arange(1, len(labels) + 1)
    for t in np.flatnonzero(labels == 1):
        trace.axvspan(t + 0.5, t + 1.5, color="#efefef", lw=0)
    for c, name in enumerate(columns):
        trace.plot(times, changes[name][:, peak[0], peak[1], peak[2]],
                   color=LINE_COLOURS[c % len(LINE_COLOURS)], lw=2.0 if name == TRUTH else 1.0,
                   label=name, zorder=3 if name == TRUTH else 2)
    cursor = trace.axvline(1, color="#5F5E5A", lw=1)
    trace.set_xlim(0.5, len(labels) + 0.5)
    trace.set_xlabel("image (shaded: task block)")
    trace.set_ylabel("change at peak voxel")
    trace.spines[["top", "right"]].set_visible(False)
    trace.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    stamp = fig.suptitle("", y=0.995)

    def draw(i: int):
        for name, (top, middle) in zip(columns, artists):
            top.set_data(en_face(looks[name][i]))
            middle.set_data(en_face(changes[name][i]))
        cursor.set_xdata([i + 1, i + 1])
        stamp.set_text(f"Subject {args.seed}, {depth_mm:.0f} mm depth. Image {i + 1} of "
                       f"{len(labels)}, {'task' if labels[i] == 1 else 'rest'}.\nTop: as it looks "
                       f"(sensor in dB). Middle: change from rest, one scale for every column.")
        return [a for pair in artists for a in pair] + [cursor, stamp]

    FuncAnimation(fig, draw, frames=len(labels), blit=False).save(
        out / "recon_frames.gif", writer=PillowWriter(fps=FRAMES_PER_SECOND))
    plt.close(fig)

    (out / "recon_frames.json").write_text(json.dumps(
        {"r2": r2, "peak_voxel": [int(i) for i in peak], "depth_mm": depth_mm,
         "change_limit": change_limit, "blood_range": blood_range,
         "sensor_range_db": SENSOR_RANGE_DB, "images_shown": shown,
         "git_commit": git_commit(), "args": vars(args)}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
