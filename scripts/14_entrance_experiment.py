"""Pre-registered evaluation of street-level entrance photos (docs/preregistration_street_entrances.md).

Features per building: 50 zero-shot CLIP description scores, a luxury-entrance score (similarity to the mean
entrance of the top 10% of TRAINING buildings by price per sq ft minus similarity to the bottom 10%, recomputed in
every fit), and a coverage flag. Baseline and evaluation protocol are identical to the aerial experiment."""
import itertools, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from propertylens.condo import Prep, fit_gbt, block_folds
from propertylens.evalutil import metrics

ROOT = Path(__file__).resolve().parents[1]
P, OUT = ROOT / "data" / "processed", ROOT / "results"
s = pd.read_csv(P / "condo_sales.csv", dtype={"zip_code": str, "parid": str})
b = pd.read_csv(P / "buildings.csv")
bidx = {x: i for i, x in enumerate(b.building_id)}
E = np.load(P / "street_clip.npy")
PS = pd.read_csv(P / "street_prompt_scores.csv").set_index("building_id")
PCOLS = list(PS.columns)
HAS = np.isfinite(E[:, 0])
sel = json.load(open(OUT / "condo_selection.json"))["selection"]
BASE_P = sel["GBT: layout + location"]["params"]
PARTS = ["layout", "location"]
tr, va, te = (s[s.split == k].reset_index(drop=True) for k in ["train", "val", "test"])
trva = pd.concat([tr, va], ignore_index=True)
t0 = time.time()


class EntranceFeatures:
    """Fitted on a training frame: prompt-score standardisation and the luxury prototypes."""

    def __init__(self, train):
        tb = train.groupby("building_id").apply(lambda g: np.median(g.price / g.sqft), include_groups=False)
        tb = tb[[HAS[bidx[x]] for x in tb.index]]
        hi, lo = tb.quantile(0.9), tb.quantile(0.1)
        top = E[[bidx[x] for x in tb[tb >= hi].index]].mean(0)
        bot = E[[bidx[x] for x in tb[tb <= lo].index]].mean(0)
        self.top, self.bot = top / np.linalg.norm(top), bot / np.linalg.norm(bot)
        self.top_ids = list(tb[tb >= hi].index)
        raw = self.raw(list(tb.index))
        self.mu, self.sd = np.nanmean(raw, 0), np.nanstd(raw, 0) + 1e-9

    def raw(self, building_ids):
        idx = [bidx[x] for x in building_ids]
        ps = PS.loc[building_ids, PCOLS].values
        lux = E[idx] @ self.top - E[idx] @ self.bot
        return np.c_[ps, lux]

    def matrix(self, building_ids, standardise=True):
        r = self.raw(building_ids)
        has = np.isfinite(r[:, 0]).astype(float)
        if standardise:
            r = np.nan_to_num((r - self.mu) / self.sd)   # missing -> training mean (0)
        return np.c_[r, has]


class EntranceStack:
    """Primary model: structured GBT + ridge 'entrance head' on out-of-fold building residuals."""

    def fit(self, d, seed=0):
        y = d.log_price.values
        oof = np.zeros(len(d))
        folds = block_folds(d, 5, seed=99)
        for f in range(5):
            a, bb = folds != f, folds == f
            prep = Prep(d[a], None, bidx, k_img=0)
            Xa, cat = prep.tree_X(d[a], PARTS)
            oof[bb] = fit_gbt(Xa, y[a], cat, BASE_P, seed).predict(prep.tree_X(d[bb], PARTS)[0])
        self.prep = Prep(d, None, bidx, k_img=0)
        X, cat = self.prep.tree_X(d, PARTS)
        self.base = fit_gbt(X, y, cat, BASE_P, seed)
        self.ef = EntranceFeatures(d)
        g = pd.DataFrame({"b": d.building_id.values, "r": y - oof}).groupby("b").r.agg(["mean", "size"])
        self.Zb, self.rb, self.wb = self.ef.matrix(list(g.index)), g["mean"].values, g["size"].values
        return self

    def set_alpha(self, a):
        self.head = Ridge(alpha=a).fit(self.Zb, self.rb, sample_weight=self.wb)
        return self

    def predict(self, d, parts_only=False):
        base = self.base.predict(self.prep.tree_X(d, PARTS)[0])
        adj = self.head.predict(self.ef.matrix(list(d.building_id)))
        return (base, adj) if parts_only else base + adj


def gbt_with_entrance(fit_df, score_df, params, seed=0):
    prep = Prep(fit_df, None, bidx, k_img=0)
    ef = EntranceFeatures(fit_df)
    Xf, cat = prep.tree_X(fit_df, PARTS)
    Xs, _ = prep.tree_X(score_df, PARTS)
    Xf = np.c_[Xf, ef.matrix(list(fit_df.building_id), standardise=False)]
    Xs = np.c_[Xs, ef.matrix(list(score_df.building_id), standardise=False)]
    return fit_gbt(Xf, fit_df.log_price.values, cat, params, seed).predict(Xs)


def base_gbt(fit_df, score_df):
    prep = Prep(fit_df, None, bidx, k_img=0)
    Xf, cat = prep.tree_X(fit_df, PARTS)
    return fit_gbt(Xf, fit_df.log_price.values, cat, BASE_P).predict(prep.tree_X(score_df, PARTS)[0])


def mae(p, d):
    return float(np.abs(np.exp(p) - d.price).mean())

# ---------- selection on validation ----------
ALPHAS = [10, 30, 100, 300, 1000, 3000, 10000]
st = EntranceStack().fit(tr)
vals = {a: mae(st.set_alpha(a).predict(va), va) for a in ALPHAS}
ALPHA = min(vals, key=vals.get)
GRID = [dict(lr=0.05, iters=it, leaves=lv, min_leaf=ml, l2=l2)
        for it, lv, ml, l2 in itertools.product([400, 800], [15, 31, 63], [20, 50], [0.0, 1.0])]
gvals = [(mae(gbt_with_entrance(tr, va, p), va), p) for p in GRID]
GV, GP = min(gvals, key=lambda x: x[0])
base_val = mae(base_gbt(tr, va), va)
print("val: base", round(base_val), "| head", round(vals[ALPHA]), "alpha", ALPHA, "| trees", round(GV), GP,
      f"{time.time()-t0:.0f}s", flush=True)
print("luxury reference buildings (train, top 10%):", len(st.ef.top_ids),
      "includes 220 CPS / 111 W 57:", [x for x in st.ef.top_ids if x in ("C102884", "C102985")], flush=True)

NAMES = {"base": "GBT: layout + location", "head": "GBT + entrance head (street photos)",
         "trees": "GBT + entrance features in trees"}

def run_all(fit_df, score_df):
    out = {"base": np.exp(base_gbt(fit_df, score_df))}
    sh = EntranceStack().fit(fit_df).set_alpha(ALPHA)
    base_p, adj = sh.predict(score_df, parts_only=True)
    out["head"] = np.exp(base_p + adj)
    out["trees"] = np.exp(gbt_with_entrance(fit_df, score_df, GP))
    return out, sh

# ---------- test ----------
tp, st_full = run_all(trva, te)
pred = te[["parid", "building_id", "block_id", "price", "borough", "sale_date"]].copy()
for k, v in tp.items():
    pred[NAMES[k]] = v
pred["has_street"] = [HAS[bidx[x]] for x in te.building_id]
pred.to_csv(OUT / "entrance_test_predictions.csv", index=False)

# ---------- 5-fold CV over all blocks ----------
sa = s.reset_index(drop=True)
fold = block_folds(sa, 5, seed=2027)
oof = sa[["parid", "building_id", "block_id", "price", "sale_date"]].copy()
oof["fold"] = fold
for k in NAMES.values():
    oof[k] = np.nan
for f in range(5):
    p, _ = run_all(sa[fold != f], sa[fold == f])
    for k, v in p.items():
        oof.loc[fold == f, NAMES[k]] = v
    print("cv fold", f, "done", f"{time.time()-t0:.0f}s", flush=True)
oof["has_street"] = [HAS[bidx[x]] for x in sa.building_id]
oof.to_csv(OUT / "entrance_cv_predictions.csv", index=False)

# ---------- temporal holdout ----------
cut = "2025-07-01"
early, late = trva[trva.sale_date < cut], te[te.sale_date >= cut]
lp, _ = run_all(early, late)

# ---------- metrics + bootstrap over blocks ----------
def boot(df, a, bcol, n=2000):
    ea, eb = np.abs(df[a] - df.price).values, np.abs(df[bcol] - df.price).values
    g = df.block_id.values
    sa_, sb_ = pd.Series(ea).groupby(g).sum(), pd.Series(eb).groupby(g).sum()
    ub = sa_.index.values
    rng = np.random.default_rng(11)
    pct = []
    for _ in range(n):
        pick = rng.choice(ub, len(ub))
        pct.append((sb_[pick].sum() - sa_[pick].sum()) / sa_[pick].sum() * 100)
    return dict(model=bcol, pct_change=float((eb.mean() - ea.mean()) / ea.mean() * 100),
                pct_ci95=[float(x) for x in np.percentile(pct, [2.5, 97.5])])

rows = []
for scope, df in [("test", pred), ("cv", oof), ("cv, buildings with street photo", oof[oof.has_street]),
                  ("test, buildings with street photo", pred[pred.has_street])]:
    for k in NAMES.values():
        m = metrics(df.price, df[k]); m.update(scope=scope, model=k)
        if k != NAMES["base"]:
            m.update(boot(df, NAMES["base"], k))
        rows.append(m)
for k, v in lp.items():
    m = metrics(late.price, v); m.update(scope="later-sale holdout", model=NAMES[k]); rows.append(m)
res = pd.DataFrame(rows)
res.to_csv(OUT / "entrance_results.csv", index=False)
pd.set_option("display.width", 220)
print(res[["scope", "model", "MAE", "MdAPE", "within10", "n", "pct_change", "pct_ci95"]].round(2).to_string())

# price bands (CV)
bands = pd.cut(oof.price, [0, 700_000, 1_200_000, 2_500_000, np.inf], labels=["<0.7M", "0.7-1.2M", "1.2-2.5M", ">2.5M"])
br = []
for lv in bands.cat.categories:
    mk = (bands == lv).values
    for k in NAMES.values():
        m = metrics(oof.price[mk], oof[k][mk]); m.update(band=lv, model=k); br.append(m)
pd.DataFrame(br).to_csv(OUT / "entrance_cv_bands.csv", index=False)
print(pd.DataFrame(br).pivot_table(index="band", columns="model", values="MdAPE").round(1))

# head coefficients: which descriptions push the estimate up or down (train+val fit)
from propertylens.entrance_prompts import PROMPTS
coef = pd.DataFrame({"feature": PROMPTS + ["luxury-entrance score", "has street photo"],
                     "coef_per_sd": st_full.head.coef_}).sort_values("coef_per_sd")
coef.to_csv(OUT / "entrance_head_coefficients.csv", index=False)
print(coef.head(6).to_string(), "\n", coef.tail(6).to_string())
json.dump({"alpha": ALPHA, "val": {"base": base_val, "head": vals[ALPHA], "trees": GV}, "tree_params": GP,
           "n_buildings_with_photo": int(HAS.sum()), "top_reference_ids": st_full.ef.top_ids},
          open(OUT / "entrance_selection.json", "w"), indent=1)
import pickle
pickle.dump(st_full, open(OUT / "entrance_model.pkl", "wb"))
print("done", f"{time.time()-t0:.0f}s")
