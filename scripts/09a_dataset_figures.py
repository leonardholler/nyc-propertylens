"""Dataset figures: building map coloured by median price per sq ft, and example aerial views."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
P, FIG = ROOT / "data" / "processed", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
cmap = LinearSegmentedColormap.from_list("blues", BLUE)

s = pd.read_csv(P / "condo_sales.csv")
b = pd.read_csv(P / "buildings.csv")
ppsf = (s.price / s.sqft).groupby(s.building_id).median()
b["ppsf"] = b.building_id.map(ppsf)

fig, ax = plt.subplots(figsize=(3.3, 3.9))
o = b.sort_values("ppsf")
sc = ax.scatter(o.lon, o.lat, c=o.ppsf, cmap=cmap, vmin=500, vmax=3000, s=4, linewidths=0)
ax.set_aspect(1 / np.cos(np.radians(40.72)))
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.01)
cb.set_label("Median price per sq ft (USD)", color="#191919")
cb.outline.set_visible(False)
ax.text(-74.035, 40.80, "Manhattan", color="#191919", fontsize=8)
ax.text(-73.93, 40.62, "Brooklyn", color="#191919", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "map.pdf"); fig.savefig(FIG / "map.png", dpi=220)

# example aerial views: four buildings spanning the price-per-sq-ft range
q = b.dropna(subset=["ppsf"]).sort_values("ppsf")
picks = [q.iloc[int(f * (len(q) - 1))] for f in (0.05, 0.4, 0.75, 0.98)]
fig, axes = plt.subplots(2, 4, figsize=(6.8, 3.6))
for j, r in enumerate(picks):
    for i, view in enumerate(["building", "context"]):
        ax = axes[i, j]
        ax.imshow(Image.open(ROOT / "data" / "images" / view / f"{r.building_id}.jpg"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0, j].set_title(f"{re.sub(r'(\d)([A-Z])', lambda m: m.group(1) + m.group(2).lower(), r.address.title())}\n${r.ppsf:,.0f}/sq ft", fontsize=8, color="#191919")
axes[0, 0].set_ylabel("Building (80 m)", color="#666666")
axes[1, 0].set_ylabel("Context (256 m)", color="#666666")
fig.tight_layout()
fig.savefig(FIG / "examples.pdf"); fig.savefig(FIG / "examples.png", dpi=220)
print(pd.read_csv(P / "exclusions.csv").to_string())
print("sales", len(s), "buildings", s.building_id.nunique(), "blocks", s.block_id.nunique(),
      "Manhattan share", round((s.borough == 1).mean(), 3), "median price", s.price.median(),
      "median sqft", s.sqft.median())
print(s.groupby("split").agg(sales=("price", "size"), buildings=("building_id", "nunique"),
                             blocks=("block_id", "nunique"), median_price=("price", "median")))
