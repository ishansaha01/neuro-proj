"""Figures of the skull fit on one subject, in the layout of an aberration-correction paper.

Usage: ``python scripts/plot_skull_fit3d.py --subject outputs/recon3d/seed0 --prior-data
outputs/prior3d/dataset.npz --start outputs/refine_speed/seed0/op_start.npy --fitted
outputs/refine_speed/signal/op_final.npy --fitted-hidden outputs/refine_speed/signal/hidden.npy
--out results/figures``.

Two figures, modelled on Bureau et al. 2025 (Sci. Adv. 11, eadt9778), figures 3, 4 and 7:
- ``skull_fit_psf.png``: (a) the true hidden sound speed `hidden_c` and (b) the fitted one,
  each averaged through the skull's thickness; (c) fitted against true in every skull voxel;
  (d) point-spread functions at three depths for the CT-visible start, the fitted skull and
  the true skull; (e) PSF correlation with the true operator against depth, for the
  CT-visible start, the CT formula and the fit.
- ``skull_fit_maps.png``: (f) the task-minus-rest map (en face and side maximum projections) of
  the truth and of the Gaussian-prior MAP with the CT formula's, the fitted and the true
  operator, each with its R^2 and map correlation (`recon.metrics.reconstruction_panel`).

A PSF here is a row of the operator (`recon.metrics.operator_agreement`): how one image
voxel responds to a unit source at every source voxel. Operators are in noise-floor units
(`recon.control3d.Subject.problem`); the MAP is `recon.volume_inverse.operator_evidence`'s,
on the noise-free images, as in `scripts/score_structure3d.py`.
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
from matplotlib.gridspec import GridSpec

from neurosim.common.io import git_commit
from neurosim.recon.metrics import reconstruction_volumes, task_change_map
from neurosim.recon.skull_fit3d import SERIES, skull_fit_subject
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_prior,
    operator_evidence,
)

DEPTH_INDICES = (1, 8, 15)  # image-voxel depths shown in panel c (13, 20 and 27 mm)
PSF_FLOOR_DB = -20.0
COLOURS = {"CT-visible start": "#888780", "CT formula": "#f47230", "Fitted (8a)": "#257de0"}


def row_correlations(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Pearson correlation of matching rows, NaN where a row is constant in either operator
    (the per-row terms of `recon.metrics.operator_agreement`'s mean)."""
    t = truth - truth.mean(axis=1, keepdims=True)
    p = prediction - prediction.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(t, axis=1) * np.linalg.norm(p, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norms > 0, np.sum(t * p, axis=1) / norms, np.nan)


def through_skull(field: np.ndarray, skull: np.ndarray) -> np.ndarray:
    """Mean of `field` over the skull voxels of each (x, y) column, NaN where there are none."""
    counts = skull.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, (field * skull).sum(axis=2) / counts, np.nan)


def label(ax, letter: str, x: float = -0.18) -> None:
    """Bold panel letter at the top left, outside the axes (`x` in axes fractions)."""
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="left")


def main(argv: list[str]) -> int:
    """Build both figures and a JSON of the numbers they show."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sim3d_demo.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--start", required=True, help="the CT-visible start's operator")
    parser.add_argument("--fitted", required=True, help="the fitted skull's operator")
    parser.add_argument("--fitted-hidden", required=True, help="refine_skull_speed3d.py hidden.npy")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fit = skull_fit_subject(args.config, args.seed, args.subject)
    subject = fit.subject
    floor = fit.floor[:, None]
    true_op, images = subject.problem(SERIES, f"op_{SERIES}")
    operators = {
        "CT-visible start": np.load(args.start).astype(np.float64) / floor,
        "CT formula": subject.problem(SERIES, f"pred_{SERIES}")[0],
        "Fitted (8a)": np.load(args.fitted).astype(np.float64) / floor,
    }
    shape = subject.shape
    depths_mm = (fit.voxels.origin[2] + fit.voxels.spacing * np.arange(shape[2])) * 1e3

    correlations = {name: row_correlations(true_op, op) for name, op in operators.items()}
    by_depth = {name: [float(np.nanmean(c.reshape(shape)[:, :, k])) for k in range(shape[2])]
                for name, c in correlations.items()}
    numbers = {"psf_correlation": {n: float(np.nanmean(c)) for n, c in correlations.items()},
               "psf_correlation_by_depth": by_depth, "depths_mm": depths_mm.tolist()}

    hidden_true = fit.true.hidden_c.astype(np.float64)
    hidden_fit = np.load(args.fitted_hidden).astype(np.float64)
    skull = fit.skull
    numbers["hidden_correlation"] = float(np.corrcoef(hidden_fit[skull], hidden_true[skull])[0, 1])

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "font.family": "sans-serif"})

    # Figure 1: hidden speed maps, PSFs at three depths, PSF correlation against depth.
    fig = plt.figure(figsize=(7.2, 6.4), dpi=300)
    grid = GridSpec(4, 5, figure=fig, width_ratios=[1.15, 0.55, 1, 1, 1],
                    height_ratios=[1, 1, 1, 1.05], hspace=0.6, wspace=0.25)
    g = fit.grid
    extent = [g.origin[0] * 1e3, (g.origin[0] + g.spacing * g.shape[0]) * 1e3,
              (g.origin[1] + g.spacing * g.shape[1]) * 1e3, g.origin[1] * 1e3]
    limit = float(np.nanpercentile(np.abs(through_skull(hidden_true, skull)), 99))
    v = fit.voxels
    box_x = [v.origin[0] * 1e3, (v.origin[0] + v.spacing * (shape[0] - 1)) * 1e3]
    for row, (title, field, letter) in enumerate((
            ("True hidden speed", hidden_true, "a"),
            (f"Fitted (r = {numbers['hidden_correlation']:.2f})", hidden_fit,
             "b"))):
        ax = fig.add_subplot(grid[row, 0])
        image = ax.imshow(through_skull(field, skull).T, cmap="RdBu_r", vmin=-limit,
                          vmax=limit, extent=extent, interpolation="nearest")
        ax.plot([box_x[0], box_x[1], box_x[1], box_x[0], box_x[0]],
                [box_x[0], box_x[0], box_x[1], box_x[1], box_x[0]], "k--", lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        label(ax, letter)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        bar.set_label("m/s")

    ax = fig.add_subplot(grid[2, 0])
    ax.plot(hidden_true[skull], hidden_fit[skull], ".", color="#257de0", ms=0.6, alpha=0.25,
            rasterized=True)
    ax.plot([-3 * limit, 3 * limit], [-3 * limit, 3 * limit], color="#5F5E5A", lw=0.8, ls="--")
    span = float(np.percentile(np.abs(hidden_true[skull]), 99.5))
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal")
    ax.set_xlabel("True c$_{hidden}$ (m/s)")
    ax.set_ylabel("Fitted c$_{hidden}$ (m/s)")
    ax.set_title(f"All {int(skull.sum()):,} skull voxels")
    ax.spines[["top", "right"]].set_visible(False)
    label(ax, "c", x=-0.5)

    psf_columns = ("CT-visible start", "Fitted (8a)", "True skull")
    psf_operators = {"CT-visible start": operators["CT-visible start"],
                     "Fitted (8a)": operators["Fitted (8a)"], "True skull": true_op}
    centre = (shape[0] // 2, shape[1] // 2)
    vox_extent = [box_x[0] - 0.5, box_x[1] + 0.5, box_x[1] + 0.5, box_x[0] - 0.5]
    for r, k in enumerate(DEPTH_INDICES):
        p = np.ravel_multi_index((centre[0], centre[1], k), shape)
        for c, name in enumerate(psf_columns):
            ax = fig.add_subplot(grid[r, 2 + c])
            psf = psf_operators[name][p].reshape(shape).max(axis=2)
            db = 10 * np.log10(np.maximum(psf / psf.max(), 10 ** (PSF_FLOOR_DB / 10)))
            image = ax.imshow(db.T, cmap="hot", vmin=PSF_FLOOR_DB, vmax=0, extent=vox_extent,
                              interpolation="nearest")
            ax.plot(0, 0, "+", color="#00b894", ms=5, mew=0.8)
            if name != "True skull":
                ax.text(0.04, 0.04, f"r = {correlations[name][p]:.2f}", color="white",
                        transform=ax.transAxes, fontsize=6.5)
            if r == 0:
                ax.set_title(name)
                if c == 0:
                    label(ax, "d")
            if c == 0:
                ax.set_ylabel(f"z = {depths_mm[k]:.0f} mm\ny (mm)")
            else:
                ax.set_yticklabels([])
            if r == len(DEPTH_INDICES) - 1:
                ax.set_xlabel("x (mm)")
            else:
                ax.set_xticklabels([])
    bar = fig.colorbar(image, ax=[fig.axes[-1], fig.axes[-4], fig.axes[-7]], fraction=0.05,
                       pad=0.04)
    bar.set_label("PSF (dB, max over depth)")

    ax = fig.add_subplot(grid[3, 2:])
    for name, values in by_depth.items():
        ax.plot(depths_mm, values, "-o", color=COLOURS[name], lw=1.5, ms=3, label=name)
    ax.axhline(1.0, color="#888780", lw=0.8, ls="--")
    ax.text(depths_mm[0], 1.01, "true skull", ha="left", va="bottom", fontsize=6.5,
            color="#5F5E5A")
    ax.set_xlabel("Image depth z (mm)")
    ax.set_ylabel("PSF correlation with truth")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="lower left", ncols=3)
    ax.spines[["top", "right"]].set_visible(False)
    label(ax, "e")
    fig.savefig(out / "skull_fit_psf.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: task maps of the truth and of the MAP with each operator.
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    rows = {"Truth": None, "CT formula": operators["CT formula"],
            "Fitted (8a)": operators["Fitted (8a)"], "True skull": true_op}
    maps, scores = {}, {}
    for name, b in rows.items():
        if b is None:
            continue
        estimate = operator_evidence(b, images, prior, subject.cell_volume, GCV_ALPHAS,
                                     EVIDENCE_COMPARISON_GRID).estimate
        true_change, estimated_change = reconstruction_volumes(
            subject.volumes(estimate), subject.truth, subject.labels, subject.mask, subject.folds)
        maps[name] = task_change_map(estimated_change, subject.labels)
        maps.setdefault("Truth", task_change_map(true_change, subject.labels))
        panel = subject.panel(estimate)
        scores[name] = {"r2": panel["r2"], "map_correlation": panel["map_correlation"]}
    numbers["maps"] = scores

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), dpi=300,
                             gridspec_kw={"hspace": 0.25, "wspace": 0.08})
    top = float(np.max(maps["Truth"]))
    lateral = [box_x[0] - 0.5, box_x[1] + 0.5, box_x[1] + 0.5, box_x[0] - 0.5]
    side = [box_x[0] - 0.5, box_x[1] + 0.5, depths_mm[-1] + 0.5, depths_mm[0] - 0.5]
    for c, name in enumerate(rows):
        volume = np.clip(maps[name], 0, None)
        for r, (projection, ext, ylabel) in enumerate((
                (volume.max(axis=2).T, lateral, "y (mm)"),
                (volume.max(axis=1).T, side, "z (mm)"))):
            ax = axes[r, c]
            image = ax.imshow(projection, cmap="hot", vmin=0, vmax=top, extent=ext,
                              interpolation="nearest")
            if c == 0:
                ax.set_ylabel(("En face (max over z)\n", "Side (max over y)\n")[r] + ylabel)
            else:
                ax.set_yticklabels([])
            if r == 0:
                title = name if name == "Truth" else (
                    f"{name}\nR² {scores[name]['r2']:.2f}, map r {scores[name]['map_correlation']:.2f}")
                ax.set_title(title)
            else:
                ax.set_xlabel("x (mm)")
    axes[0, 0].text(-0.3, 1.12, "f", transform=axes[0, 0].transAxes, fontsize=11,
                    fontweight="bold")
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("Task − rest blood volume (truth's units)")
    fig.savefig(out / "skull_fit_maps.png", bbox_inches="tight")
    plt.close(fig)

    numbers.update({"git_commit": git_commit(), "args": vars(args)})
    (out / "skull_fit_figures.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print(json.dumps({k: numbers[k] for k in ("psf_correlation", "hidden_correlation", "maps")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
