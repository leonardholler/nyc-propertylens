"""Result figures: test MAE by model, image-adjustment diagnostic, occlusion sensitivity maps,
price-band breakdown, and the benchmark (interior photos) chart."""
import json, pickle, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
P, R, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#444444",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "axes.grid": False})
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"

def nice(a):
    return re.sub(r"(\d)([A-Z])", lambda m: m.group(1) + m.group(2).lower(), a.title())

res = pd.read_csv(R / "condo_test_results.csv")
preds = pd.read_csv(R / "condo_test_predictions.csv", dtype={"parid": str})
sel = json.load(open(R / "condo_selection.json"))["selection"]
BEST = "GBT: layout + location + aerial (CLIP)"
BASE = "GBT: layout + location"

# ---------- 1. test MAE by model (horizontal bars) ----------
order = ["Median price", "Ridge: layout", "Ridge: layout + location", "Ridge: aerial photos only",
         "Ridge: layout + location + aerial", "GBT: layout", "GBT: layout + location",
         "Fusion net: layout + location", "Fusion net: layout + location + aerial (ResNet-18)",
         "Fusion net: layout + location + aerial (CLIP)", "GBT: layout + location + aerial (ResNet-18)", BEST,
         "GBT + photo residual head (ResNet-18)", "GBT + photo residual head (CLIP)"]
r = res.set_index("model").loc[order]
fig, ax = plt.subplots(figsize=(3.35, 3.4))
y = np.arange(len(order))[::-1]
cols = [BLUE if ("aerial" in m or "photo" in m) and "only" not in m else GRAY for m in order]
ax.barh(y, r.MAE / 1e3, color=cols, height=0.62)
for yi, v in zip(y, r.MAE / 1e3):
    ax.text(v + 15, yi, f"${v:,.0f}K", va="center", fontsize=7, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([m.replace("Fusion net", "Fusion").replace(" + aerial", " + photo")
                    .replace("Ridge: aerial photos only", "Ridge: photo only") for m in order], fontsize=7)
ax.set_xlabel("Test MAE (thousand USD)")
ax.set_xlim(0, r.MAE.max() / 1e3 * 1.3)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(FIG / "mae_bars.pdf"); fig.savefig(FIG / "mae_bars.png", dpi=220)

# ---------- 2. does the photo adjustment point the right way? (5-fold CV, residual head) ----------
cv = pd.read_csv(R / "condo_cv_predictions.csv", dtype={"parid": str})
HEAD = "GBT + photo residual head (CLIP)"
cv["adj"] = np.log(cv[HEAD] / cv[BASE])
cv["resid0"] = np.log(cv.price / cv[BASE])
g = cv.groupby("building_id").agg(adj=("adj", "mean"), resid0=("resid0", "mean"), n=("price", "size"))
corr = float(np.corrcoef(g.adj, g.resid0)[0, 1])
slope = float(np.polyfit(g.adj, g.resid0, 1, w=np.sqrt(g.n))[0])
bins = pd.qcut(g.adj, 10, labels=False, duplicates="drop")
binned = g.groupby(bins).agg(adj=("adj", "mean"), resid0=("resid0", "mean"))
fig, ax = plt.subplots(figsize=(3.2, 2.6))
ax.scatter(g.adj * 100, g.resid0 * 100, s=4, color=GRAY, alpha=0.5, linewidths=0)
ax.plot(binned.adj * 100, binned.resid0 * 100, "-o", color=BLUE, lw=2, ms=4)
lim = 25
ax.plot([-lim, lim], [-lim, lim], ls=(0, (3, 3)), color=INK2, lw=0.8)
ax.axhline(0, color="#dddddd", lw=0.6); ax.axvline(0, color="#dddddd", lw=0.6)
ax.set_xlim(-lim, lim); ax.set_ylim(-60, 60)
ax.set_xlabel("Photo adjustment to estimate (%)")
ax.set_ylabel("Error of no-photo model (%)")
ax.text(-24, 49, f"3,616 buildings, out-of-fold\nr = {corr:.2f}; blue: decile means\ndashed: perfect adjustment", fontsize=6.8, color=INK)
fig.tight_layout()
fig.savefig(FIG / "adjustment.pdf"); fig.savefig(FIG / "adjustment.png", dpi=220)

# ---------- 2b. forest plot: change in MAE from adding photos, with 95% block-bootstrap intervals ----------
bt = {(x["model"]): x for x in json.load(open(R / "condo_bootstrap.json"))}
bc = {(x["model"]): x for x in json.load(open(R / "condo_cv_bootstrap.json"))}
hb = json.load(open(R / "houses_bootstrap.json"))
hsum = pd.read_csv(R / "houses_summary.csv").set_index("model")
base_h = hsum.at["Layout + ZIP, ridge", "MAE"]
rows = [("Aerial, CLIP features in trees", "GBT: layout + location + aerial (CLIP)"),
        ("Aerial, CLIP neighborhood view only", "GBT: + context view only (CLIP)"),
        ("Aerial, ResNet-18 features in trees", "GBT: layout + location + aerial (ResNet-18)"),
        ("Aerial, CLIP residual head", "GBT + photo residual head (CLIP)"),
        ("Aerial, ResNet-18 residual head", "GBT + photo residual head (ResNet-18)")]
fig, ax = plt.subplots(figsize=(3.35, 2.75))
yy = []
for i, (lab, key) in enumerate(rows):
    y0 = len(rows) - i + 1
    for off, src, col, mk in [(0.16, bt, GRAY, "s"), (-0.16, bc, BLUE, "o")]:
        x = src[key]; lo, hi = x["pct_ci95"]
        ax.plot([lo, hi], [y0 + off] * 2, color=col, lw=1.6)
        ax.plot([x["pct_change"]], [y0 + off], marker=mk, color=col, ms=4.5)
    yy.append((y0, lab))
hp = hb["mae_change_4photos_vs_ridge"] / base_h * 100
hci = [c / base_h * 100 for c in hb["ci95"]]
ax.plot(hci, [0.6, 0.6], color=ORANGE, lw=1.6); ax.plot([hp], [0.6], "D", color=ORANGE, ms=4.5)
yy.append((0.6, "Interior photos (4 rooms, CLIP),\n535-house benchmark"))
ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 3)))
ax.axhline(1.35, color="#dddddd", lw=0.6)
ax.set_yticks([y for y, _ in yy]); ax.set_yticklabels([l for _, l in yy], fontsize=6.8)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Change in MAE from adding photos (%)\n<- photos help        photos hurt ->", fontsize=7.5)
ax.plot([], [], "s", color=GRAY, label="Test blocks (n=2,674)")
ax.plot([], [], "o", color=BLUE, label="5-fold CV (n=17,014)")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=2, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout()
fig.savefig(FIG / "forest.pdf"); fig.savefig(FIG / "forest.png", dpi=220)

# ---------- 3. price-band breakdown ----------
brk = pd.read_csv(R / "condo_breakdowns.csv")
pb = brk[brk.group == "price band"].pivot_table(index="level", columns="model", values="MdAPE")
pb = pb.loc[["< $0.7M", "$0.7-1.2M", "$1.2-2.5M", "> $2.5M"]]
fig, ax = plt.subplots(figsize=(3.2, 2.2))
x = np.arange(len(pb))
ax.bar(x - 0.18, pb[BASE], 0.34, color=GRAY, label="Without photo")
ax.bar(x + 0.18, pb["GBT + photo residual head (CLIP)"], 0.34, color=BLUE, label="With aerial photo (residual head)")
ax.set_xticks(x); ax.set_xticklabels(pb.index, fontsize=7.5)
ax.set_ylabel("Median abs. % error")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "bands.pdf"); fig.savefig(FIG / "bands.png", dpi=220)

# ---------- 4. interior-photo benchmark ----------
h = pd.read_csv(R / "houses_summary.csv").set_index("model")
hord = ["Median price", "Photos only (4 rooms, CLIP)", "Layout + ZIP, gradient-boosted trees",
        "Layout + ZIP, ridge", "Layout + ZIP + 4 photos (ResNet-18)", "Layout + ZIP + frontal photo (CLIP)",
        "Layout + ZIP + 4 photos (CLIP)"]
hh = h.loc[hord]
fig, ax = plt.subplots(figsize=(3.35, 2.3))
y = np.arange(len(hord))[::-1]
ax.barh(y, hh.MAE / 1e3, xerr=hh.MAE_sd / 1e3, color=[BLUE if "photo" in m.lower() and "only" not in m.lower()
                                                     else GRAY for m in hord], height=0.6,
        error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
for yi, v in zip(y, hh.MAE / 1e3):
    ax.text(v + 12, yi, f"${v:,.0f}K", va="center", fontsize=7)
ax.set_yticks(y); ax.set_yticklabels([m.replace("gradient-boosted trees", "GBT") for m in hord], fontsize=7)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, hh.MAE.max() / 1e3 * 1.25)
ax.set_xlabel("5-fold CV MAE (thousand USD), mean of 3 seeds")
fig.tight_layout()
fig.savefig(FIG / "houses.pdf"); fig.savefig(FIG / "houses.png", dpi=220)

# ---------- 5. occlusion sensitivity of the photo head (demo model) ----------
from propertylens.features import Encoder
dm = pickle.load(open(R / "demo_model.pkl", "rb"))
st = dm["stack"]
enc = Encoder("clip")
B = pd.read_csv(P / "buildings.csv")
feats = np.load(P / "aerial_clip.npy")
bidx = {x: i for i, x in enumerate(B.building_id)}
sales = pd.read_csv(P / "condo_sales.csv", dtype={"zip_code": str, "parid": str})
test_b = sales[sales.split == "test"].groupby("building_id").size()
test_b = test_b[test_b >= 3].index
adjs = {b: float(st.head.predict(st.prep.image(pd.DataFrame({"building_id": [b]})))[0]) for b in test_b}
srt = sorted(adjs, key=adjs.get)
chosen = srt[:2] + srt[-2:]
fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.95))
for j, bid in enumerate(chosen):
    raw0 = feats[bidx[bid]].reshape(1, -1)
    one = pd.DataFrame({"building_id": [bid]})
    a_base = float(st.head.predict(st.prep.image(one, raw0))[0])
    img = Image.open(ROOT / "data" / "images" / "context" / f"{bid}.jpg").convert("RGB")
    blurred = img.filter(ImageFilter.GaussianBlur(12))
    grid, step, size = 7, 32, 64
    occl = []
    for a in range(grid):
        for c in range(grid):
            im2 = img.copy()
            box = tuple(int(np.clip(v, 0, 224)) for v in (c * step - 16, a * step - 16, c * step + 48, a * step + 48))
            im2.paste(blurred.crop(box), box)
            occl.append(im2)
    emb = enc.embed(occl, rotations=1)
    heat = np.zeros(grid * grid)
    for k, e in enumerate(emb):
        raw = raw0.copy(); raw[0, 512:] = e
        heat[k] = a_base - float(st.head.predict(st.prep.image(one, raw))[0])
    heat = heat.reshape(grid, grid)
    a0, a1 = axes[0, j], axes[1, j]
    a0.imshow(img); a1.imshow(img)
    m = np.abs(heat).max() + 1e-9
    a1.imshow(np.kron(heat, np.ones((32, 32))), cmap="RdBu", vmin=-m, vmax=m, alpha=0.55,
              extent=(0, 224, 224, 0), interpolation="bilinear")
    for ax in (a0, a1):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    addr = B.set_index("building_id").at[bid, "address"]
    a0.set_title(f"{nice(addr)}\nphoto adjustment {a_base*100:+.1f}%", fontsize=7, color=INK)
axes[1, 0].set_ylabel("Occlusion effect", color=INK2)
fig.text(0.5, 0.01, "Blue: region raises the photo adjustment.  Red: region lowers it.  Neighborhood view, test buildings.",
         ha="center", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "occlusion.pdf"); fig.savefig(FIG / "occlusion.png", dpi=220)
json.dump({"adj_resid_corr": corr, "adj_resid_slope": slope, "occlusion_buildings": chosen,
           "head_adj_sd_pct": float(np.std(list(adjs.values())) * 100)}, open(R / "figure_stats.json", "w"), indent=1)
print("corr", corr, "slope", slope, chosen)
