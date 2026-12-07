"""Figure of experiment 15 (subject 1): per-image vs pooled reconstruction under the run's noise."""
import json
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/Users/ishansaha/neuro-proj/outputs/noisy_change"
m = np.load(f"{D}/maps_seed1.npz"); rows = json.load(open(f"{D}/seed1.json"))["rows"]
truth, mask = m["truth"], m["mask"]
peak = np.unravel_index(np.argmax(truth * mask), truth.shape)
sl = lambda v: (v * mask)[:, peak[1], :]
panels = [("Ground truth\n(task minus rest)", "truth", None),
          ("Sensor: mean task − mean rest image\n(no reconstruction)", "change", "change image (no reconstruction)"),
          ("Per-image MAP, true skull", "perimage_true", "per image MAP, true skull"),
          ("Per-image MAP, CT formula skull", "perimage_ct", "per image MAP, CT formula skull"),
          ("Pooled, CT formula skull", "pooled_ct", "pooled, CT formula skull"),
          ("Pooled, fitted skull", "pooled_fitted", "pooled, fitted skull (8a/9)"),
          ("Pooled, true skull", "pooled_true", "pooled, true skull")]
fig, axes = plt.subplots(2, 4, figsize=(14, 7.4), constrained_layout=True)
for a, (title, key, row) in zip(axes.ravel(), panels):
    s = sl(m[key]); s = s / np.abs(s).max()
    a.imshow(s.T, cmap="RdBu_r", vmin=-1, vmax=1)
    label = "" if row is None else f"\nmap r {rows[row]['map_correlation']:.2f}, Dice {rows[row]['half_max_dice']:.2f}"
    a.set_title(title + label, fontsize=10); a.set_xticks([]); a.set_yticks([])
a = axes.ravel()[-1]
names = ["CT formula", "fitted", "true"]
x = np.arange(3); w = 0.36
per = [rows[f"per image MAP, {k} skull" if k != "fitted" else "per image MAP, fitted skull (8a/9)"]["map_correlation"] for k in ("CT formula", "fitted", "true")]
pool = [rows[f"pooled, {k} skull" if k != "fitted" else "pooled, fitted skull (8a/9)"]["map_correlation"] for k in ("CT formula", "fitted", "true")]
a.bar(x - w / 2 - 0.01, per, w, color="#9a9a9a", label="per image, then averaged")
a.bar(x + w / 2 + 0.01, pool, w, color="#257de0", label="pooled, then reconstructed")
for xi, v in zip(x - w / 2 - 0.01, per): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color="#666666")
for xi, v in zip(x + w / 2 + 0.01, pool): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color="#666666")
a.set_xticks(x); a.set_xticklabels([f"{n} skull" for n in names], fontsize=9); a.set_ylim(0, 1)
a.set_ylabel("map correlation with the truth"); a.legend(fontsize=8.5, frameon=False, loc="upper left")
a.spines[["top", "right"]].set_visible(False); a.set_title("Subject 1, all three skulls", fontsize=10)
fig.suptitle("Experiment 15, subject 1, with the run's noise: one slice through the activation peak (depth down); "
             "each map scaled to its own maximum", fontsize=11)
out = "/Users/ishansaha/neuro-proj/outputs/figures/experiment15_pooled_noisy.png"
fig.savefig(out, dpi=130); print(out)
