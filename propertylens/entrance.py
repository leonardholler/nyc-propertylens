"""Street-level entrance features and the entrance residual head (see docs/preregistration_street_entrances.md)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from propertylens.condo import Prep, fit_gbt, block_folds

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
b = pd.read_csv(P / "buildings.csv")
bidx = {x: i for i, x in enumerate(b.building_id)}
E = np.load(P / "street_clip.npy")
PS = pd.read_csv(P / "street_prompt_scores.csv").set_index("building_id")
PCOLS = list(PS.columns)
HAS = np.isfinite(E[:, 0])
BASE_P = json.load(open(ROOT / "results" / "condo_selection.json"))["selection"]["GBT: layout + location"]["params"]
PARTS = ["layout", "location"]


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


