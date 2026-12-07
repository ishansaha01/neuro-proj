"""Figure of D-036's 3D structure scores: FSC curves and power ratios (subject 0), and the
scalar scores across subjects 0-2."""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/Users/ishansaha/neuro-proj/outputs/structure3d"
data = {s: json.load(open(f"{D}/seed{s}.json"))["rows"] for s in (0, 1, 2)}
ROWS = {  # label -> row key; colours in fixed categorical order
    "Sensor images (no reconstruction)": "sensor images",
    "MAP, CT formula skull": "MAP, CT formula skull, noise x1",
    "MAP, fitted skull": "MAP, fitted skull (8a/9), noise x1",
    "MAP, fitted skull, 3× noise (smoother)": "MAP, fitted skull (8a/9), noise x3",
    "Diffusion, fitted skull (exp 12)": "diffusion, fitted skull (exp 12)",
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT2 = "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919",
                     "xtick.color": TEXT2, "ytick.color": TEXT2})

fig = plt.figure(figsize=(15, 9.5), constrained_layout=True)
g = fig.add_gridspec(2, 3)
rows0 = data[0]
for j, (kind, field, title, ylabel) in enumerate((
        ("map", "correlation", "Task map: Fourier shell correlation", "correlation with the truth"),
        ("frames", "correlation", "Every frame: Fourier shell correlation", "correlation with the truth"),
        ("frames", "power_ratio", "Every frame: power vs the truth", "power ratio (log)"))):
    a = fig.add_subplot(g[0, j])
    for (label, key), color in zip(ROWS.items(), COLORS):
        s = rows0[key]["shells"][kind]
        period = 1e3 / np.asarray(s["frequency"])
        a.plot(period, s[field], color=color, lw=2, marker="o", ms=4, label=label)
    if field == "correlation":
        a.axhline(0.5, color=TEXT2, lw=1, ls="--")
        a.text(17, 0.52, "0.5 criterion", color=TEXT2, fontsize=9)
        a.set_ylim(-0.1, 1.02)
    else:
        a.set_yscale("log")
        a.axhline(1.0, color=TEXT2, lw=1, ls="--")
        a.text(17, 1.15, "truth's power", color=TEXT2, fontsize=9)
    a.set_xscale("log")
    a.set_xticks([2, 3, 4, 6, 8, 12, 17]); a.set_xticklabels(["2", "3", "4", "6", "8", "12", "17"])
    a.invert_xaxis()
    a.set_xlabel("scale (period) [mm]  →  finer")
    a.set_ylabel(ylabel)
    a.set_title(f"Subject 0. {title}", fontsize=11)
    a.grid(axis="y", color="#ececec")
    if j == 0:
        a.legend(fontsize=8.5, frameon=False, loc="lower left")

subjects = (0, 1, 2)
for j, (metric, title) in enumerate((
        ("r2", "R² (voxel by voxel, every frame)"),
        ("ssim_map", "3D SSIM of the task map"),
        ("ssim_frames", "3D SSIM, every frame"))):
    a = fig.add_subplot(g[1, j])
    y = np.arange(len(ROWS))[::-1]
    for (label, key), color, yy in zip(ROWS.items(), COLORS, y):
        values = [data[s][key]["panel"][metric] for s in subjects]
        a.plot(values, [yy] * 3, color="#d6d6d6", lw=1.5, zorder=1)
        a.scatter(values, [yy] * 3, color=color, s=60, zorder=2, edgecolor="white", linewidth=1.5)
        a.text(max(values) + 0.02, yy, f"{np.mean(values):.2f}", va="center", fontsize=9, color=TEXT2)
    a.set_yticks(y)
    a.set_yticklabels(list(ROWS) if j == 0 else [""] * len(ROWS), fontsize=9)
    a.set_xlim(min(0, a.get_xlim()[0]), 1.12)
    a.set_title(f"{title}\n(dots: subjects 0, 1, 2; number: mean)", fontsize=11)
    a.grid(axis="x", color="#ececec")
fig.suptitle("Blood-volume reconstructions scored for 3D structure (noise-free control, D-036)", fontsize=13)
out = "/Users/ishansaha/neuro-proj/outputs/figures/structure3d_scores.png"
fig.savefig(out, dpi=130)
print(out)
