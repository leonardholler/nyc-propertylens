"""Write LaTeX tables and number macros for the report straight from results/ (no hand-copied numbers)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, P = ROOT / "results", ROOT / "data" / "processed"
OUT = R / "latex"
OUT.mkdir(exist_ok=True)

def k(x):
    return f"\\${x/1e3:,.0f}K"

def pct(x, sign=True):
    if abs(x) < 0.05:
        return "0.0\\%"
    return (f"{x:+.1f}" if sign else f"{x:.1f}").replace("-", "$-$") + "\\%"

res = pd.read_csv(R / "condo_test_results.csv").set_index("model")
cv = pd.read_csv(R / "condo_cv_results.csv").set_index("model")
bt = {x["model"]: x for x in json.load(open(R / "condo_bootstrap.json"))}
bc = {x["model"]: x for x in json.load(open(R / "condo_cv_bootstrap.json"))}
th = pd.read_csv(R / "condo_temporal_holdout.csv").set_index("model")
hs = pd.read_csv(R / "houses_summary.csv").set_index("model")
hb = json.load(open(R / "houses_bootstrap.json"))
fs = json.load(open(R / "figure_stats.json"))
s = pd.read_csv(P / "condo_sales.csv")
BASE = "GBT: layout + location"

# ---------- Table: held-out test results ----------
rows = [
    ("Median training price", "Median price", "--"),
    ("Ridge, layout", "Ridge: layout", "--"),
    ("Ridge, layout + location", "Ridge: layout + location", "--"),
    ("Ridge, aerial photos only", "Ridge: aerial photos only", "CLIP"),
    ("Ridge, layout + location + photos", "Ridge: layout + location + aerial", "CLIP"),
    ("GBT, layout", "GBT: layout", "--"),
    ("GBT, layout + location", BASE, "--"),
    ("\\quad + photo features", "GBT: layout + location + aerial (CLIP)", "CLIP"),
    ("\\quad + building view only", "GBT: + building view only (CLIP)", "CLIP"),
    ("\\quad + neighborhood view only", "GBT: + context view only (CLIP)", "CLIP"),
    ("\\quad + photo features", "GBT: layout + location + aerial (ResNet-18)", "RN-18"),
    ("\\quad + photo residual head$^\\dagger$", "GBT + photo residual head (CLIP)", "CLIP"),
    ("\\quad + photo residual head$^\\dagger$", "GBT + photo residual head (ResNet-18)", "RN-18"),
    ("Fusion net, layout + location", "Fusion net: layout + location", "--"),
    ("Fusion net, + photos", "Fusion net: layout + location + aerial (ResNet-18)", "RN-18"),
    ("Fusion net, + photos", "Fusion net: layout + location + aerial (CLIP)", "CLIP"),
]
best = res.loc[[r[1] for r in rows], "MAE"].min()
lines = []
for lab, key, enc in rows:
    r = res.loc[key]
    v = "--" if pd.isna(r.val_MAE) else k(r.val_MAE)
    mae = k(r.MAE)
    if r.MAE == best:
        mae = "\\textbf{" + mae + "}"
    lines.append(f"{lab} & {enc} & {v} & {mae} & {r.MdAPE:.1f} & {r.within10:.1f} \\\\")
    if key in ("Ridge: layout + location + aerial", "GBT + photo residual head (ResNet-18)"):
        lines.append("\\midrule")
tab = r"""\begin{table*}[t]
\caption{Held-out test results (2,674 sales in 327 unseen tax blocks). Val is the validation MAE used for selection. MdAPE: median absolute percentage error. $\le$10\%: share of estimates within 10\% of the sale price. $^\dagger$Added after the first test evaluation; see \cref{sec:cv}.}
\label{tab:test}
\vskip -0.05in
\begin{center}
\begin{small}
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llrrrr}
\toprule
Model & Img. & Val & Test MAE & MdAPE & $\le$10\% \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{small}
\end{center}
\vskip -0.15in
\end{table*}
"""
(OUT / "tab_test.tex").write_text(tab)

# ---------- Table: 5-fold block CV ----------
cvrows = [("GBT, layout + location", BASE),
          ("\\quad + CLIP photo features", "GBT: layout + location + aerial (CLIP)"),
          ("\\quad + CLIP neighborhood view", "GBT: + context view only (CLIP)"),
          ("\\quad + ResNet-18 photo features", "GBT: layout + location + aerial (ResNet-18)"),
          ("\\quad + CLIP residual head", "GBT + photo residual head (CLIP)"),
          ("\\quad + ResNet-18 residual head", "GBT + photo residual head (ResNet-18)"),
          ("Ridge, layout + location", "Ridge: layout + location"),
          ("\\quad + CLIP photo features", "Ridge: layout + location + aerial")]
lines = []
for lab, key in cvrows:
    r = cv.loc[key]
    if key in bc:
        b = bc[key]
        d = f"{pct(b['pct_change'])} [{pct(b['pct_ci95'][0], True)}, {pct(b['pct_ci95'][1], True)}]"
    else:
        d = "--"
    lines.append(f"{lab} & {k(r.MAE)} & {r.MdAPE:.1f} & {r.within10:.1f} & {d} \\\\")
    if key == "GBT + photo residual head (ResNet-18)":
        lines.append("\\midrule")
tab = r"""\begin{table*}[t]
\caption{5-fold cross-validation by tax block over all 17,014 sales (hyperparameters fixed from validation). $\Delta$: change in MAE from adding photos to the same model without them, with a 95\% interval from 2,000 bootstrap resamples of the 2,184 blocks.}
\label{tab:cv}
\vskip -0.05in
\begin{center}
\begin{small}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrl}
\toprule
Model & MAE & MdAPE & $\le$10\% & $\Delta$MAE [95\% CI] \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{small}
\end{center}
\vskip -0.15in
\end{table*}
"""
(OUT / "tab_cv.tex").write_text(tab)

# ---------- Table: interior-photo benchmark ----------
hrows = [("Median price", "Median price"), ("Photos only (4 rooms, CLIP)", "Photos only (4 rooms, CLIP)"),
         ("Layout + ZIP, GBT", "Layout + ZIP, gradient-boosted trees"), ("Layout + ZIP, ridge", "Layout + ZIP, ridge"),
         ("\\quad + 4 photos, ResNet-18", "Layout + ZIP + 4 photos (ResNet-18)"),
         ("\\quad + bedroom photo, CLIP", "Layout + ZIP + bedroom photo (CLIP)"),
         ("\\quad + bathroom photo, CLIP", "Layout + ZIP + bathroom photo (CLIP)"),
         ("\\quad + kitchen photo, CLIP", "Layout + ZIP + kitchen photo (CLIP)"),
         ("\\quad + frontal photo, CLIP", "Layout + ZIP + frontal photo (CLIP)"),
         ("\\quad + 4 photos, CLIP", "Layout + ZIP + 4 photos (CLIP)")]
hbest = hs.MAE.min()
lines = []
for lab, key in hrows:
    r = hs.loc[key]
    m = f"{k(r.MAE)} $\\pm$ {r.MAE_sd/1e3:.1f}"
    if r.MAE == hbest:
        m = "\\textbf{" + k(r.MAE) + "} $\\pm$ " + f"{r.MAE_sd/1e3:.1f}"
    lines.append(f"{lab} & {m} & {r.MdAPE:.1f} & {r.within10:.1f} \\\\")
tab = r"""\begin{table}[t]
\caption{Interior-photo benchmark (535 houses, grouped 5-fold CV, mean $\pm$ s.d. over 3 seeds). Layout: bedrooms, bathrooms, area.}
\label{tab:houses}
\vskip -0.05in
\begin{center}
\begin{small}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrr}
\toprule
Model & MAE & MdAPE & $\le$10\% \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{small}
\end{center}
\vskip -0.15in
\end{table}
"""
(OUT / "tab_houses.tex").write_text(tab)

# ---------- number macros ----------
base_h = hs.at["Layout + ZIP, ridge", "MAE"]
spl = s.split.value_counts()
m = {
    "NSales": f"{len(s):,}", "NBuild": f"{s.building_id.nunique():,}", "NBlocks": f"{s.block_id.nunique():,}",
    "NTrain": f"{spl['train']:,}", "NVal": f"{spl['val']:,}", "NTest": f"{spl['test']:,}",
    "TestMedian": "\\$" + f"{s[s.split=='test'].price.median()/1e6:.2f}M",
    "MedianPrice": "\\$" + f"{s.price.median()/1e6:.2f}M", "MedianSqft": f"{s.sqft.median():,.0f}",
    "ManhattanShare": f"{(s.borough==1).mean()*100:.0f}\\%",
    "BaseTestMAE": k(res.at[BASE, "MAE"]), "BaseTestMdAPE": f"{res.at[BASE, 'MdAPE']:.1f}\\%",
    "BaseValMAE": k(res.at[BASE, "val_MAE"]),
    "ClipValMAE": k(res.at["GBT: layout + location + aerial (CLIP)", "val_MAE"]),
    "ClipValPct": pct((res.at["GBT: layout + location + aerial (CLIP)", "val_MAE"] / res.at[BASE, "val_MAE"] - 1) * 100),
    "ClipTestMAE": k(res.at["GBT: layout + location + aerial (CLIP)", "MAE"]),
    "ClipTestPct": pct(bt["GBT: layout + location + aerial (CLIP)"]["pct_change"]),
    "ClipTestCI": f"[{pct(bt['GBT: layout + location + aerial (CLIP)']['pct_ci95'][0])}, {pct(bt['GBT: layout + location + aerial (CLIP)']['pct_ci95'][1])}]",
    "ClipCVPct": pct(bc["GBT: layout + location + aerial (CLIP)"]["pct_change"]),
    "ClipCVCI": f"[{pct(bc['GBT: layout + location + aerial (CLIP)']['pct_ci95'][0])}, {pct(bc['GBT: layout + location + aerial (CLIP)']['pct_ci95'][1])}]",
    "HeadCVPct": pct(bc["GBT + photo residual head (CLIP)"]["pct_change"]),
    "HeadCVCI": f"[{pct(bc['GBT + photo residual head (CLIP)']['pct_ci95'][0])}, {pct(bc['GBT + photo residual head (CLIP)']['pct_ci95'][1])}]",
    "HeadTestPct": pct(bt["GBT + photo residual head (CLIP)"]["pct_change"]),
    "HeadTestCI": f"[{pct(bt['GBT + photo residual head (CLIP)']['pct_ci95'][0])}, {pct(bt['GBT + photo residual head (CLIP)']['pct_ci95'][1])}]",
    "RNHeadCVPct": pct(bc["GBT + photo residual head (ResNet-18)"]["pct_change"]),
    "RNHeadCVCI": f"[{pct(bc['GBT + photo residual head (ResNet-18)']['pct_ci95'][0])}, {pct(bc['GBT + photo residual head (ResNet-18)']['pct_ci95'][1])}]",
    "RNHeadTestPct": pct(bt["GBT + photo residual head (ResNet-18)"]["pct_change"]),
    "RNFeatCVPct": pct(bc["GBT: layout + location + aerial (ResNet-18)"]["pct_change"]),
    "LocTestPct": pct(bt["GBT: layout + location"]["pct_change"]),
    "LocTestCI": f"[{pct(bt['GBT: layout + location']['pct_ci95'][0])}, {pct(bt['GBT: layout + location']['pct_ci95'][1])}]",
    "CVBaseMAE": k(cv.at[BASE, "MAE"]), "CVBaseMdAPE": f"{cv.at[BASE, 'MdAPE']:.1f}\\%",
    "TempBase": k(th.at[BASE, "MAE"]), "TempClip": k(th.at["GBT: layout + location + aerial (CLIP)", "MAE"]),
    "TempHead": k(th.at["GBT + photo residual head (CLIP)", "MAE"]),
    "TempRNHead": k(th.at["GBT + photo residual head (ResNet-18)", "MAE"]),
    "TempN": f"{int(th.at[BASE, 'n']):,}",
    "AdjCorr": f"{fs['adj_resid_corr']:.2f}", "AdjSlope": f"{fs['adj_resid_slope']:.2f}",
    "HouseBase": k(base_h), "HouseClip": k(hs.at["Layout + ZIP + 4 photos (CLIP)", "MAE"]),
    "HousePct": pct(hb["mae_change_4photos_vs_ridge"] / base_h * 100),
    "HouseCI": f"[{pct(hb['ci95'][0] / base_h * 100)}, {pct(hb['ci95'][1] / base_h * 100)}]",
    "HouseRN": k(hs.at["Layout + ZIP + 4 photos (ResNet-18)", "MAE"]),
    "HouseFront": k(hs.at["Layout + ZIP + frontal photo (CLIP)", "MAE"]),
    "HouseGroups": str(hb["n_groups"]),
    "FusionSeedLo": k(pd.read_csv(R / "condo_fusion_seeds.csv").MAE.min()),
    "FusionSeedHi": k(pd.read_csv(R / "condo_fusion_seeds.csv").MAE.max()),
}
(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{a}}}{{{b}}}" for a, b in m.items()) + "\n")
for a, b in m.items():
    print(a, b)

# ---------- Table: error breakdown on test ----------
brk = pd.read_csv(R / "condo_breakdowns.csv")
piv = brk.pivot_table(index=["group", "level"], columns="model", values="MdAPE")
nn = brk[brk.model == BASE].set_index(["group", "level"]).n
order = [("borough", "Manhattan"), ("borough", "Brooklyn"), ("construction", "Built 2020+"),
         ("construction", "Older / unknown"), ("price band", "< $0.7M"), ("price band", "$0.7-1.2M"),
         ("price band", "$1.2-2.5M"), ("price band", "> $2.5M")]
lines = []
for g, l in order:
    lab = l.replace("$", "\\$").replace("-", "--").replace("< ", "$<$ ").replace("> ", "$>$ ")
    r = piv.loc[(g, l)]
    lines.append(f"{lab} & {int(nn.loc[(g, l)]):,} & {r[BASE]:.1f} & {r['GBT: layout + location + aerial (CLIP)']:.1f} & {r['GBT + photo residual head (CLIP)']:.1f} \\\\")
    if l in ("Brooklyn", "Older / unknown"):
        lines.append("\\midrule")
tab = r"""\begin{table}[t]
\caption{Median absolute percentage error on the test blocks by subgroup: GBT on layout and location without photos, with CLIP photo features, and with the CLIP residual head.}
\label{tab:breakdown}
\vskip -0.05in
\begin{center}
\begin{small}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrr}
\toprule
Subgroup & Sales & No photo & + features & + head \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{small}
\end{center}
\vskip -0.15in
\end{table}
"""
(OUT / "tab_breakdown.tex").write_text(tab)

# ---------- street-level entrance experiment ----------
ent_path = R / "entrance_results.csv"
if ent_path.exists():
    en = pd.read_csv(ent_path)
    det = json.load(open(R / "entrance_detector_accuracy.json"))
    esel = json.load(open(R / "entrance_selection.json"))
    efs = json.load(open(R / "entrance_figure_stats.json"))
    simg = pd.read_csv(P / "street_images.csv")
    def er(scope, model):
        return en[(en.scope == scope) & (en.model == model)].iloc[0]
    EH, ET, EB = "GBT + entrance head (street photos)", "GBT + entrance features in trees", BASE
    def ci(r):
        lo, hi = json.loads(r["pct_ci95"])
        return f"{pct(r['pct_change'])} [{pct(lo)}, {pct(hi)}]"
    lines = []
    for scope, lab in [("cv", "5-fold CV, all sales (primary)"), ("cv, buildings with street photo", "5-fold CV, sales with a photo"),
                       ("test", "Test blocks, all sales"), ("test, buildings with street photo", "Test blocks, sales with a photo")]:
        b0, h, t = er(scope, EB), er(scope, EH), er(scope, ET)
        lines.append(f"{lab} & {int(b0['n']):,} & {k(b0['MAE'])} & {k(h['MAE'])} & {ci(h)} & {k(t['MAE'])} & {ci(t)} \\\\")
    l0, l1, l2 = er("later-sale holdout", EB), er("later-sale holdout", EH), er("later-sale holdout", ET)
    lines.append(f"Later-sale holdout & {int(l0['n']):,} & {k(l0['MAE'])} & {k(l1['MAE'])} & {pct((l1['MAE']/l0['MAE']-1)*100)} & {k(l2['MAE'])} & {pct((l2['MAE']/l0['MAE']-1)*100)} \\\\")
    tab = r"""\begin{table*}[t]
\caption{Pre-registered street-level entrance experiment. MAE of the GBT on layout and location (no photo), the GBT plus the entrance residual head (primary model) and the GBT with entrance scores as tree inputs. $\Delta$: change in MAE against the no-photo model with a 95\% block-bootstrap interval (none for the holdout).}
\label{tab:entrance}
\vskip -0.05in
\begin{center}
\begin{small}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrlrl}
\toprule
Evaluation & Sales & No photo & + head & $\Delta$ [95\% CI] & + trees & $\Delta$ [95\% CI] \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{small}
\end{center}
\vskip -0.15in
\end{table*}
"""
    (OUT / "tab_entrance.tex").write_text(tab)
    s_all = pd.read_csv(P / "condo_sales.csv")
    hasb = set(simg.building_id)
    cov = s_all.building_id.isin(hasb)
    m2 = {
        "EntBuildings": f"{simg.building_id.nunique():,}", "EntImages": f"{len(simg):,}",
        "EntSalesCov": f"{cov.mean()*100:.0f}\\%", "EntManCov": f"{cov[s_all.borough==1].mean()*100:.0f}\\%",
        "EntBkCov": f"{cov[s_all.borough==3].mean()*100:.0f}\\%",
        "EntMedYear": f"{int(simg.year.median())}", "EntMedDist": f"{simg.dist_m.median():.0f}",
        "EntCVHead": pct(er("cv", EH)["pct_change"]), "EntCVHeadCI": "[" + ", ".join(pct(x) for x in json.loads(er("cv", EH)["pct_ci95"])) + "]",
        "EntTestHead": pct(er("test", EH)["pct_change"]), "EntTestHeadCI": "[" + ", ".join(pct(x) for x in json.loads(er("test", EH)["pct_ci95"])) + "]",
        "EntTestHeadPhoto": pct(er("test, buildings with street photo", EH)["pct_change"]),
        "EntTestHeadPhotoCI": "[" + ", ".join(pct(x) for x in json.loads(er("test, buildings with street photo", EH)["pct_ci95"])) + "]",
        "EntCVTrees": pct(er("cv", ET)["pct_change"]), "EntTestTrees": pct(er("test", ET)["pct_change"]),
        "EntAlpha": f"{esel['alpha']:,}", "EntAdjSD": f"{efs['adj_sd_pct']:.1f}\\%",
        "EntAdjLo": pct(efs["adj_range_pct"][0]), "EntAdjHi": pct(efs["adj_range_pct"][1]),
        "AUCCanopyFabric": f"{det['auc'][[k_ for k_ in det['auc'] if 'fabric' in k_][0]]:.2f}",
        "AUCCanopySidewalk": f"{det['auc'][[k_ for k_ in det['auc'] if 'extending' in k_][0]]:.2f}",
        "AUCScaffold": f"{det['auc'][[k_ for k_ in det['auc'] if 'scaffolding' in k_][0]]:.2f}",
        "NCanopy": str(det["positives"]["canopy"]), "NScaffold": str(det["positives"]["scaffolding"]),
        "NDoorman": str(det["positives"]["doorman"]),
    }
    with open(OUT / "numbers.tex", "a") as fh:
        fh.write("\n".join(f"\\newcommand{{\\{a}}}{{{b}}}" for a, b in m2.items()) + "\n")
    for a, b2 in m2.items():
        print(a, b2)
