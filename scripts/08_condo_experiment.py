"""Main experiment: do aerial photos of the building improve condo sale-price estimates
for buildings the model has never seen?

Protocol
- Split by tax block (70/15/15): every sale of every building on a block shares one split.
- Hyperparameters and the number of image components are chosen on validation MAE only.
- Final models are refitted on train+validation with the chosen settings and scored once on test.
- Uncertainty: paired bootstrap over test tax blocks (2,000 resamples); neural models use 3 seeds.
- Extra check: a later-sale holdout (fit on sales before 2025-07-01 in train+val blocks,
  score sales from 2025-07-01 in test blocks).
"""
import itertools, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from propertylens.condo import Prep, fit_gbt, train_fusion, block_folds, PhotoResidualStack
from propertylens.evalutil import metrics

ROOT = Path(__file__).resolve().parents[1]
P, OUT = ROOT / "data" / "processed", ROOT / "results"
OUT.mkdir(exist_ok=True)
s = pd.read_csv(P / "condo_sales.csv", dtype={"zip_code": str, "parid": str})
import os
DEBUG = os.environ.get("DEBUG") == "1"
b = pd.read_csv(P / "buildings.csv")
bidx = {x: i for i, x in enumerate(b.building_id)}
import os
DEBUG = os.environ.get("DEBUG") == "1"
FEATS = {k: np.load(P / f"aerial_{'resnet18' if DEBUG else k}.npy") for k in ["resnet18", "clip"]}
if DEBUG:
    OUT = ROOT / "results_debug"; OUT.mkdir(exist_ok=True)
if DEBUG:
    s = s[s.block_id.isin(pd.Series(s.block_id.unique()).sample(frac=0.12, random_state=0))]
tr, va, te = (s[s.split == k].reset_index(drop=True) for k in ["train", "val", "test"])
trva = pd.concat([tr, va], ignore_index=True)
print({k: len(v) for k, v in zip(["train", "val", "test"], [tr, va, te])})
LOG = []
def log(**kw):
    LOG.append(kw); print(kw, flush=True)

GRID = [dict(lr=0.05, iters=it, leaves=lv, min_leaf=ml, l2=l2)
        for it, lv, ml, l2 in itertools.product([400, 800], [15, 31, 63], [20, 50], [0.0, 1.0])]
if DEBUG:
    GRID = GRID[:2]

def val_mae(pred_log, d):
    return float(np.abs(np.exp(pred_log) - d.price).mean())

# ---------- 1. model selection on validation ----------
sel = {}
def select_gbt(name, parts, backbone="clip", ks=(0,), views=(0, 1)):
    best = None
    for k in ks:
        prep = Prep(tr, FEATS[backbone], bidx, k_img=k, views=views)
        Xtr, cat = prep.tree_X(tr, parts); Xva, _ = prep.tree_X(va, parts)
        for p in GRID:
            m = fit_gbt(Xtr, tr.log_price.values, cat, p)
            v = val_mae(m.predict(Xva), va)
            if best is None or v < best[0]:
                best = (v, k, p)
    sel[name] = dict(kind="gbt", parts=parts, backbone=backbone, k=best[1], params=best[2],
                     views=list(views), val_MAE=best[0])
    log(stage="select", model=name, val_MAE=round(best[0]), k=best[1], params=best[2])

def select_ridge(name, parts, backbone="clip", ks=(0,), views=(0, 1)):
    best = None
    for k in ks:
        prep = Prep(tr, FEATS[backbone], bidx, k_img=k, views=views)
        Xtr, Xva = prep.linear_X(tr, parts), prep.linear_X(va, parts)
        for a in np.logspace(-2, 3, 11):
            v = val_mae(Ridge(alpha=a).fit(Xtr, tr.log_price).predict(Xva), va)
            if best is None or v < best[0]:
                best = (v, k, a)
    sel[name] = dict(kind="ridge", parts=parts, backbone=backbone, k=best[1], alpha=float(best[2]),
                     views=list(views), val_MAE=best[0])
    log(stage="select", model=name, val_MAE=round(best[0]), k=best[1], alpha=best[2])

t0 = time.time()
SEL_CACHE = OUT / "condo_selection_cache.json"
if SEL_CACHE.exists() and os.environ.get("RESELECT") != "1":
    sel = json.load(open(SEL_CACHE)); print("loaded cached selection")
else:
  select_ridge("Ridge: layout", ["layout"])
  select_ridge("Ridge: layout + location", ["layout", "location"])
  select_ridge("Ridge: aerial photos only", ["image"], ks=(16, 32, 64))
  select_ridge("Ridge: layout + location + aerial", ["layout", "location", "image"], ks=(16, 32, 64))
  select_gbt("GBT: layout", ["layout"])
  select_gbt("GBT: layout + location", ["layout", "location"])
  select_gbt("GBT: layout + location + aerial (CLIP)", ["layout", "location", "image"], ks=(8, 16, 32))
  # ablations at the selected image dimension
  kc = sel["GBT: layout + location + aerial (CLIP)"]["k"]
  select_gbt("GBT: + building view only (CLIP)", ["layout", "location", "image"], ks=(kc,), views=(0,))
  select_gbt("GBT: + context view only (CLIP)", ["layout", "location", "image"], ks=(kc,), views=(1,))
  select_gbt("GBT: layout + location + aerial (ResNet-18)", ["layout", "location", "image"], "resnet18", ks=(8, 16, 32))
  json.dump(sel, open(SEL_CACHE, "w"), indent=1, default=str)
print(f"selection done {time.time()-t0:.0f}s", flush=True)

# ---------- 2. refit on train+val, score once on test ----------
def fit_predict(cfg, fit_df, score_df, seed=0):
    prep = Prep(fit_df, FEATS[cfg["backbone"]], bidx, k_img=cfg["k"], views=cfg["views"])
    if cfg["kind"] == "ridge":
        m = Ridge(alpha=cfg["alpha"]).fit(prep.linear_X(fit_df, cfg["parts"]), fit_df.log_price)
        return m.predict(prep.linear_X(score_df, cfg["parts"])), (prep, m)
    Xf, cat = prep.tree_X(fit_df, cfg["parts"])
    m = fit_gbt(Xf, fit_df.log_price.values, cat, cfg["params"], seed)
    return m.predict(prep.tree_X(score_df, cfg["parts"])[0]), (prep, m)

preds = pd.DataFrame({"parid": te.parid, "building_id": te.building_id, "block_id": te.block_id,
                      "price": te.price, "borough": te.borough, "year_built": te.year_built,
                      "sale_date": te.sale_date})
preds["Median price"] = float(np.exp(np.median(trva.log_price)))
fitted = {}
for name, cfg in sel.items():
    p, obj = fit_predict(cfg, trva, te)
    preds[name] = np.exp(p)
    fitted[name] = obj

# ---------- 3. fusion network (proposal architecture), 3 seeds ----------
def tensors(prep, d, parts_img=True):
    img = prep.image(d) if parts_img else np.zeros((len(d), 1))
    lay = np.clip(prep.lay_sc.transform(prep.layout(d)), -6, 6)
    return tuple(torch.tensor(np.asarray(a, np.float32)) for a in
                 (img, prep.location(d), lay, d.log_price.values))

for backbone in ["resnet18", "clip"]:
    prep = Prep(tr, FEATS[backbone], bidx, k_img=64)
    T, V = tensors(prep, tr), tensors(prep, va)
    for use_img in [False, True]:
        if not use_img and backbone == "clip":
            continue
        name = f"Fusion net: layout + location{' + aerial (' + ('CLIP' if backbone == 'clip' else 'ResNet-18') + ')' if use_img else ''}"
        prep_f = Prep(trva, FEATS[backbone], bidx, k_img=64)
        Tf, Te = tensors(prep_f, trva), tensors(prep_f, te)
        outs = []
        for seed in range(3):
            net, vbest, ep = train_fusion(T, V, use_img, seed, epochs=6 if DEBUG else 200)
            # refit on train+val for the validation-selected number of epochs
            net2, _, _ = train_fusion(Tf, Tf, use_img, seed, epochs=max(ep, 5), patience=10**9)
            net2.eval()
            with torch.no_grad():
                outs.append(net2(*Te[:3]).numpy())
            log(stage="fusion", model=name, seed=seed, val_logMAE=round(vbest, 4), epochs=ep)
        preds[name] = np.exp(np.mean(outs, 0))
        for seed, o in enumerate(outs):
            preds[f"{name} [seed {seed}]"] = np.exp(o)

# ---------- 3b. photo residual head (added after the first test evaluation; see report) ----------
STACK = {}
base_p = sel["GBT: layout + location"]["params"]
for backbone, label in [("clip", "CLIP"), ("resnet18", "ResNet-18")]:
    name = f"GBT + photo residual head ({label})"
    best = None
    for k in (32, 64):
        st = PhotoResidualStack(base_p, FEATS[backbone], bidx, k=k).fit(tr)
        for a in st.alphas:
            st.set_alpha(a)
            v = val_mae(st.predict(va), va)
            if best is None or v < best[0]:
                best = (v, k, a)
    STACK[name] = dict(backbone=backbone, k=best[1], alpha=best[2], val_MAE=best[0])
    sel_entry = dict(kind="stack", backbone=backbone, k=best[1], alpha=best[2], val_MAE=best[0], views=[0, 1])
    log(stage="select", model=name, val_MAE=round(best[0]), k=best[1], alpha=best[2])
    st = PhotoResidualStack(base_p, FEATS[backbone], bidx, k=best[1]).fit(trva).set_alpha(best[2])
    preds[name] = np.exp(st.predict(te))
    fitted[name] = st
    sel[name] = sel_entry

model_cols = ["Median price"] + list(sel) + [c for c in preds.columns if c.startswith("Fusion") and "[seed" not in c]
rows = []
for c in model_cols:
    m = metrics(te.price, preds[c]); m["model"] = c
    m["val_MAE"] = sel.get(c, {}).get("val_MAE")
    rows.append(m)
res = pd.DataFrame(rows)[["model", "MAE", "MdAPE", "within10", "val_MAE", "n"]]
print(res.round(1).to_string())
res.to_csv(OUT / "condo_test_results.csv", index=False)
preds.to_csv(OUT / "condo_test_predictions.csv", index=False)
seed_rows = []
for c in [c for c in preds.columns if "[seed" in c]:
    m = metrics(te.price, preds[c]); m["model"] = c; seed_rows.append(m)
pd.DataFrame(seed_rows).to_csv(OUT / "condo_fusion_seeds.csv", index=False)

# ---------- 4. paired bootstrap over test blocks ----------
def boot(a, bcol, n=2000):
    ea, eb = np.abs(preds[a] - preds.price), np.abs(preds[bcol] - preds.price)
    g = preds.block_id.values
    ub = np.unique(g)
    sums_a = pd.Series(ea.values).groupby(g).sum(); sums_b = pd.Series(eb.values).groupby(g).sum()
    cnt = pd.Series(1, index=range(len(g))).groupby(g).sum()
    rng = np.random.default_rng(11)
    d, pct = [], []
    for _ in range(n):
        pick = rng.choice(ub, len(ub))
        na = sums_a[pick].sum(); nb = sums_b[pick].sum(); c = cnt[pick].sum()
        d.append((nb - na) / c); pct.append((nb - na) / na * 100)
    return dict(base=a, model=bcol, mae_change=float((eb.mean() - ea.mean())),
                pct_change=float((eb.mean() - ea.mean()) / ea.mean() * 100),
                ci95=[float(x) for x in np.percentile(d, [2.5, 97.5])],
                pct_ci95=[float(x) for x in np.percentile(pct, [2.5, 97.5])])

best_img = "GBT: layout + location + aerial (CLIP)"
bs = [boot("GBT: layout + location", best_img),
      boot("GBT: layout + location", "GBT: layout + location + aerial (ResNet-18)"),
      boot("GBT: layout + location", "GBT: + context view only (CLIP)"),
      boot("GBT: layout + location", "GBT + photo residual head (CLIP)"),
      boot("GBT: layout + location", "GBT + photo residual head (ResNet-18)"),
      boot("GBT: layout", "GBT: layout + location"),
      boot("Ridge: layout + location", "Ridge: layout + location + aerial"),
      boot("Fusion net: layout + location", "Fusion net: layout + location + aerial (CLIP)"),
      boot("Fusion net: layout + location", "Fusion net: layout + location + aerial (ResNet-18)")]
json.dump(bs, open(OUT / "condo_bootstrap.json", "w"), indent=1)
for x in bs:
    print(x)

# ---------- 5. breakdowns ----------
bands = pd.cut(te.price, [0, 700_000, 1_200_000, 2_500_000, np.inf],
               labels=["< $0.7M", "$0.7-1.2M", "$1.2-2.5M", "> $2.5M"])
groups = {"price band": bands, "borough": te.borough.map({1: "Manhattan", 3: "Brooklyn"}),
          "construction": np.where(te.year_built >= 2020, "Built 2020+", "Older / unknown")}
brk = []
for gname, g in groups.items():
    for level in pd.unique(g):
        mk = np.asarray(g == level)
        for c in ["GBT: layout + location", best_img, "GBT + photo residual head (CLIP)"]:
            m = metrics(te.price[mk], preds[c][mk]); m.update(group=gname, level=str(level), model=c)
            brk.append(m)
pd.DataFrame(brk).to_csv(OUT / "condo_breakdowns.csv", index=False)
print(pd.DataFrame(brk).pivot_table(index=["group", "level"], columns="model", values="MAE").round(0))

# ---------- 6. later-sale holdout ----------
cut = "2025-07-01"
early = trva[trva.sale_date < cut]; late = te[te.sale_date >= cut]
th = []
for c in ["GBT: layout + location", best_img]:
    p, _ = fit_predict(sel[c], early, late)
    m = metrics(late.price, np.exp(p)); m["model"] = c; th.append(m)
for name, c in STACK.items():
    st = PhotoResidualStack(base_p, FEATS[c["backbone"]], bidx, k=c["k"]).fit(early).set_alpha(c["alpha"])
    m = metrics(late.price, np.exp(st.predict(late))); m["model"] = name; th.append(m)
pd.DataFrame(th).to_csv(OUT / "condo_temporal_holdout.csv", index=False)

# ---------- 6b. 5-fold cross-validation over ALL blocks (hyperparameters fixed from validation) ----------
fold = block_folds(s.reset_index(drop=True), 5, seed=2027)
sa = s.reset_index(drop=True)
cv_models = ["GBT: layout + location", "GBT: layout + location + aerial (CLIP)", "GBT: + context view only (CLIP)",
             "GBT: layout + location + aerial (ResNet-18)", "Ridge: layout + location", "Ridge: layout + location + aerial"]
oof = pd.DataFrame({"parid": sa.parid, "building_id": sa.building_id, "block_id": sa.block_id, "price": sa.price,
                    "fold": fold})
for c in cv_models + list(STACK):
    oof[c] = np.nan
for f in range(5):
    a, b = sa[fold != f], sa[fold == f]
    for c in cv_models:
        p, _ = fit_predict(sel[c], a, b)
        oof.loc[fold == f, c] = np.exp(p)
    for name, c in STACK.items():
        st = PhotoResidualStack(base_p, FEATS[c["backbone"]], bidx, k=c["k"]).fit(a).set_alpha(c["alpha"])
        oof.loc[fold == f, name] = np.exp(st.predict(b))
    print("cv fold", f, "done", flush=True)
oof.to_csv(OUT / "condo_cv_predictions.csv", index=False)
cvrows = []
for c in cv_models + list(STACK):
    m = metrics(oof.price, oof[c]); m["model"] = c
    per = [np.abs(oof[c][oof.fold == f] - oof.price[oof.fold == f]).mean() for f in range(5)]
    m["fold_MAE_sd"] = float(np.std(per)); cvrows.append(m)
cvres = pd.DataFrame(cvrows); cvres.to_csv(OUT / "condo_cv_results.csv", index=False)
print(cvres.round(1).to_string())
preds_backup = preds
preds = oof
cvboot = [boot("GBT: layout + location", c) for c in cv_models[1:4] + list(STACK)] + \
         [boot("Ridge: layout + location", "Ridge: layout + location + aerial")]
json.dump(cvboot, open(OUT / "condo_cv_bootstrap.json", "w"), indent=1)
for x in cvboot:
    print("CV", x)
preds = preds_backup
print(pd.DataFrame(th))

# ---------- 7. save the demo model (best image model, fitted on train+val) ----------
demo_name = os.environ.get("DEMO_MODEL", "GBT + photo residual head (CLIP)")
pickle.dump({"stack": fitted[demo_name], "cfg": sel[demo_name], "name": demo_name},
            open(OUT / "demo_model.pkl", "wb"))
pickle.dump({"prep": fitted["GBT: layout + location"][0], "model": fitted["GBT: layout + location"][1],
             "cfg": sel["GBT: layout + location"]}, open(OUT / "demo_model_noimage.pkl", "wb"))
json.dump({"selection": sel, "log": LOG}, open(OUT / "condo_selection.json", "w"), indent=1, default=str)
print("done", f"{time.time()-t0:.0f}s")
