"""Large-type versions of the key figures for the presentation slides."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
R, FIG = ROOT / "results", ROOT / "figures" / "slides"
FIG.mkdir(parents=True, exist_ok=True)
INK, INK2, GRAY, BLUE, ORANGE = "#13233A", "#4A5568", "#B5B5B5", "#2F7BE0", "#E8692E"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "savefig.bbox": "tight", "savefig.facecolor": "#F6F5F1", "figure.facecolor": "#F6F5F1",
                     "axes.facecolor": "#F6F5F1"})

bt = {x["model"]: x for x in json.load(open(R / "condo_bootstrap.json"))}
bc = {x["model"]: x for x in json.load(open(R / "condo_cv_bootstrap.json"))}
hb = json.load(open(R / "houses_bootstrap.json"))
hs = pd.read_csv(R / "houses_summary.csv").set_index("model")
rows = [("Aerial · CLIP features in trees", "GBT: layout + location + aerial (CLIP)"),
        ("Aerial · ResNet-18 features in trees", "GBT: layout + location + aerial (ResNet-18)"),
        ("Aerial · CLIP residual head", "GBT + photo residual head (CLIP)"),
        ("Aerial · ResNet-18 residual head", "GBT + photo residual head (ResNet-18)")]
fig, ax = plt.subplots(figsize=(11.5, 5.6))
labels = []
for i, (lab, key) in enumerate(rows):
    y0 = len(rows) - i + 1
    for off, src, col, mk in [(0.17, bt, GRAY, "s"), (-0.17, bc, BLUE, "o")]:
        x = src[key]; lo, hi = x["pct_ci95"]
        ax.plot([lo, hi], [y0 + off] * 2, color=col, lw=4, solid_capstyle="round")
        ax.plot([x["pct_change"]], [y0 + off], marker=mk, color=col, ms=12)
    labels.append((y0, lab))
base = hs.at["Layout + ZIP, ridge", "MAE"]
hp = hb["mae_change_4photos_vs_ridge"] / base * 100
hci = [c / base * 100 for c in hb["ci95"]]
ax.plot(hci, [0.7, 0.7], color=ORANGE, lw=4, solid_capstyle="round"); ax.plot([hp], [0.7], "D", color=ORANGE, ms=12)
labels.append((0.7, "Interior photos · 535-house benchmark"))
ax.axvline(0, color=INK2, lw=1.4, ls=(0, (4, 4)))
ax.axhline(1.4, color="#d8d6cf", lw=1)
ax.set_yticks([y for y, _ in labels]); ax.set_yticklabels([l for _, l in labels])
ax.tick_params(axis="y", length=0)
ax.set_xlim(-19, 17)
ax.set_xlabel("Change in error (MAE, %) from adding photos", labelpad=10)
ax.text(-18.5, 5.75, "◀ photos help", color=INK2, fontsize=15)
ax.text(16.5, 5.75, "photos hurt ▶", color=INK2, fontsize=15, ha="right")
ax.plot([], [], "s", color=GRAY, ms=11, label="Test blocks (2,674 sales)")
ax.plot([], [], "o", color=BLUE, ms=11, label="5-fold CV (all 17,014 sales)")
ax.legend(frameon=False, loc="lower right", fontsize=15, bbox_to_anchor=(1.0, 0.08))
ax.set_ylim(0.2, 6.1)
fig.savefig(FIG / "forest_slide.png", dpi=150)

# interior benchmark mini bars
order = ["Layout + ZIP, ridge", "Layout + ZIP + 4 photos (ResNet-18)", "Layout + ZIP + frontal photo (CLIP)",
         "Layout + ZIP + 4 photos (CLIP)"]
lab = ["No photos", "4 photos, ResNet-18", "Front photo, CLIP", "4 photos, CLIP"]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
y = np.arange(len(order))[::-1]
v = hs.loc[order, "MAE"].values / 1e3
ax.barh(y, v, color=[GRAY, GRAY, BLUE, BLUE], height=0.62)
for yi, vi in zip(y, v):
    ax.text(vi + 4, yi, f"${vi:,.0f}K", va="center", fontsize=16, color=INK)
ax.set_yticks(y); ax.set_yticklabels(lab); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 195); ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_title("Mean absolute error, 5-fold CV", fontsize=16, color=INK2, loc="left")
fig.savefig(FIG / "houses_slide.png", dpi=150)

# two occlusion examples cropped from the report figure is not crisp: rebuild a 1x2 pair from saved maps
print("ok")
