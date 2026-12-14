"""Figures for the street-level entrance experiment (report and slide versions)."""
import json, math, pickle, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
P, R, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
INK, INK2, GRAY, BLUE, ORANGE, GREEN = "#13233A", "#4A5568", "#B5B5B5", "#2F7BE0", "#E8692E", "#1F8A5B"
from propertylens.entrance_prompts import PROMPTS

def style(size):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": size, "axes.edgecolor": "#bbbbbb",
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.03})

ent = pd.read_csv(R / "entrance_results.csv")
bt = {x["model"]: x for x in json.load(open(R / "condo_bootstrap.json"))}
bc = {x["model"]: x for x in json.load(open(R / "condo_cv_bootstrap.json"))}
hb = json.load(open(R / "houses_bootstrap.json"))
hs = pd.read_csv(R / "houses_summary.csv").set_index("model")
def ent_ci(scope, model):
    r = ent[(ent.scope == scope) & (ent.model == model)].iloc[0]
    lo, hi = json.loads(r["pct_ci95"]) if isinstance(r["pct_ci95"], str) else r["pct_ci95"]
    return dict(pct_change=float(r["pct_change"]), pct_ci95=[lo, hi])
for sc in ["test", "cv"]:
    src = bt if sc == "test" else bc
    for m, lab in [("GBT + entrance head (street photos)", "E-head"), ("GBT + entrance features in trees", "E-trees")]:
        src[lab] = ent_ci(sc, m)
base_h = hs.at["Layout + ZIP, ridge", "MAE"]
interior = dict(pct_change=hb["mae_change_4photos_vs_ridge"] / base_h * 100, pct_ci95=[c / base_h * 100 for c in hb["ci95"]])

def forest(rows, path, size, figsize, ms, lw, labelsize, legend_loc):
    style(size)
    fig, ax = plt.subplots(figsize=figsize)
    labels, y0 = [], len(rows) + 1.0
    for lab, key, kind in rows:
        if kind == "interior":
            ax.plot(interior["pct_ci95"], [y0] * 2, color=ORANGE, lw=lw, solid_capstyle="round")
            ax.plot([interior["pct_change"]], [y0], "D", color=ORANGE, ms=ms)
        else:
            for off, src, col, mk in [(0.17, bt, GRAY, "s"), (-0.17, bc, GREEN if kind == "street" else BLUE, "o")]:
                x = src[key]; lo, hi = x["pct_ci95"]
                ax.plot([lo, hi], [y0 + off] * 2, color=col, lw=lw, solid_capstyle="round")
                ax.plot([x["pct_change"]], [y0 + off], marker=mk, color=col, ms=ms)
        labels.append((y0, lab)); y0 -= 1
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 4)))
    ax.set_yticks([y for y, _ in labels]); ax.set_yticklabels([l for _, l in labels], fontsize=labelsize)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in MAE from adding photos (%)   (left of 0: photos help)")
    ax.plot([], [], "s", color=GRAY, ms=ms * 0.9, label="Test blocks")
    ax.plot([], [], "o", color=BLUE, ms=ms * 0.9, label="5-fold CV, aerial")
    ax.plot([], [], "o", color=GREEN, ms=ms * 0.9, label="5-fold CV, street (pre-registered)")
    ax.plot([], [], "D", color=ORANGE, ms=ms * 0.9, label="Interior benchmark (CV)")
    ax.legend(frameon=False, fontsize=labelsize * 0.92, **legend_loc)
    fig.savefig(path)

rows_report = [("Aerial: CLIP features in trees", "GBT: layout + location + aerial (CLIP)", "aerial"),
               ("Aerial: neighborhood view only", "GBT: + context view only (CLIP)", "aerial"),
               ("Aerial: ResNet-18 features in trees", "GBT: layout + location + aerial (ResNet-18)", "aerial"),
               ("Aerial: CLIP residual head", "GBT + photo residual head (CLIP)", "aerial"),
               ("Aerial: ResNet-18 residual head", "GBT + photo residual head (ResNet-18)", "aerial"),
               ("Street entrance: scores in trees", "E-trees", "street"),
               ("Street entrance: residual head", "E-head", "street"),
               ("Interior photos (benchmark)", None, "interior")]
forest(rows_report, FIG / "forest.pdf", 7.2, (3.35, 3.55), 4.2, 1.5, 6.6,
       dict(loc="upper center", bbox_to_anchor=(0.38, 1.2), ncol=2, handletextpad=0.2, columnspacing=0.6))
forest(rows_report, FIG / "forest.png", 7.2, (3.35, 3.55), 4.2, 1.5, 6.6,
       dict(loc="upper center", bbox_to_anchor=(0.38, 1.2), ncol=2, handletextpad=0.2, columnspacing=0.6))
plt.rcParams.update({"savefig.facecolor": "#F6F5F1", "figure.facecolor": "#F6F5F1", "axes.facecolor": "#F6F5F1"})
rows_slide = [("Aerial · CLIP in trees", "GBT: layout + location + aerial (CLIP)", "aerial"),
              ("Aerial · CLIP residual head", "GBT + photo residual head (CLIP)", "aerial"),
              ("Street entrance · scores in trees", "E-trees", "street"),
              ("Street entrance · residual head", "E-head", "street"),
              ("Interior photos · benchmark", None, "interior")]
forest(rows_slide, FIG / "slides" / "forest_slide.png", 17, (11.5, 5.4), 12, 4, 17,
       dict(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=4, handletextpad=0.2, columnspacing=1.0))

# ---- coefficient chart: which descriptions push the estimate up or down ----
coef = pd.read_csv(R / "entrance_head_coefficients.csv")
sel = pd.concat([coef.head(6), coef.tail(6)])
for path, size, figsize, fs, slide in [(FIG / "entrance_coef.pdf", 7, (3.35, 2.9), 6.4, False),
                                       (FIG / "slides" / "entrance_coef_slide.png", 16, (9.0, 6.0), 15, True)]:
    style(size)
    if slide:
        plt.rcParams.update({"savefig.facecolor": "#ECEAE3", "figure.facecolor": "#ECEAE3", "axes.facecolor": "#ECEAE3"})
    else:
        plt.rcParams.update({"savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(sel))
    v = sel.coef_per_sd.values * 100
    ax.barh(y, v, color=[ORANGE if x < 0 else GREEN for x in v], height=0.62)
    labs = [f.replace("a residential building entrance with a canopy extending over the sidewalk", "canopy extending over the sidewalk")
             .replace("a building entrance with a ", "").replace("a building with a ", "").replace("a building on a ", "")
             .replace("a narrow plain door of a walk-up apartment building", "narrow plain walk-up door")
             .replace("at an apartment building entrance", "at entrance").replace("at a prewar building", "(prewar)")
             for f in sel.feature]
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=fs); ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Effect on estimate per 1 s.d. of CLIP score (%)")
    fig.savefig(path, dpi=150 if slide else 220)
    if not slide:
        fig.savefig(FIG / "entrance_coef.png", dpi=220)

# ---- examples: test buildings with the largest positive and negative entrance adjustments ----
st = pickle.load(open(R / "entrance_model.pkl", "rb"))
sales = pd.read_csv(P / "condo_sales.csv")
simg = pd.read_csv(P / "street_images.csv")
test_b = sales[sales.split == "test"].groupby("building_id").size()
has = set(simg.building_id)
cands = [b for b in test_b.index if b in has and test_b[b] >= 2]
adj = pd.Series({b: float(st.head.predict(st.ef.matrix([b]))[0]) for b in cands}).sort_values()
chosen = list(adj.index[:2]) + list(adj.index[-2:])
HALF = math.radians(35)
def square(im, rel):
    w, h = im.size; s = min(w, h)
    rel = 0 if rel != rel else rel
    cx = w / 2 + (w / 2) * math.tan(math.radians(rel)) / math.tan(HALF)
    left = int(min(max(cx - s / 2, 0), w - s)); return im.crop((left, (h - s) // 2, left + s, (h - s) // 2 + s))
addr = sales.groupby("building_id").address.first()
nice = lambda a: re.sub(r"(\d)([A-Z])", lambda m: m.group(1) + m.group(2).lower(), a.split(",")[0].title())
for path, size, figsize, slide in [(FIG / "entrance_examples.pdf", 7, (6.9, 2.0), False),
                                   (FIG / "slides" / "entrance_examples_slide.png", 15, (12.5, 3.6), True)]:
    style(size)
    plt.rcParams.update({"savefig.facecolor": "#ECEAE3" if slide else "white", "figure.facecolor": "#ECEAE3" if slide else "white"})
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    for ax, b in zip(axes, chosen):
        r = simg[simg.building_id == b].sort_values("score").iloc[0]
        ax.imshow(square(Image.open(P.parent / "images" / "street" / f"{r.image_id}.jpg").convert("RGB"), r.rel_angle).resize((300, 300)))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(f"{nice(addr[b])}\nentrance adjustment {adj[b]*100:+.1f}%", fontsize=size * 0.95, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150 if slide else 220)
    if not slide:
        fig.savefig(FIG / "entrance_examples.png", dpi=220)
json.dump({"examples": chosen, "adj": {b: adj[b] for b in chosen}, "adj_sd_pct": float(adj.std() * 100),
           "adj_range_pct": [float(adj.min() * 100), float(adj.max() * 100)]}, open(R / "entrance_figure_stats.json", "w"), indent=1)
print(json.load(open(R / "entrance_figure_stats.json")))
