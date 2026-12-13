"""Feature construction and models for the NYC condo experiment.

Every encoder, scaler, imputation value and PCA basis is fitted on the training rows passed in,
never on validation or test rows."""
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLASSES = ["R1", "R2", "R3", "R4", "R6"]


class Prep:
    """Turns the sales table into layout / location / image blocks, fitted on training rows."""

    def __init__(self, train: pd.DataFrame, img_feats: np.ndarray, bidx: dict, k_img=32, views=(0, 1)):
        self.bidx, self.k, self.views = bidx, k_img, list(views)
        self.floor_med = float(train.floor.median())
        self.rel_med = float((train.floor / train.stories.where(train.stories > 0)).median())
        self.stories_med = float(train.stories.where(train.stories > 0).median())
        self.yb_med = float(train.year_built.median())
        self.zip_cats = sorted(train.zip_code.astype(str).unique())
        self.nbh_cats = sorted(train.neighborhood.unique())
        lay = self.layout(train)
        self.lay_sc = StandardScaler().fit(lay)
        self.oh = OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False).fit(
            train[["zip_code", "neighborhood"]].astype(str))
        self.ll_sc = StandardScaler().fit(train[["lat", "lon"]].values)
        # image PCA fitted on distinct training buildings (one row per building, not per sale)
        self.img = img_feats
        if k_img:
            tb = sorted(set(train.building_id))
            F = self._img_raw(tb)
            self.img_sc = StandardScaler().fit(F)
            self.pca = PCA(k_img, random_state=0).fit(self.img_sc.transform(F))
            Z = self.pca.transform(self.img_sc.transform(F))
            self.z_scale = float(Z.std(0).mean())

    def _img_raw(self, building_ids):
        idx = [self.bidx[b] for b in building_ids]
        return self.img[idx][:, self.views, :].reshape(len(idx), -1)

    def layout(self, d):
        st = d.stories.where(d.stories > 0)
        fl = d.floor
        rel = (fl / st).clip(0, 1.2)
        yb = d.year_built
        cls = np.stack([(d.bldg_class == c).astype(float) for c in CLASSES], 1)
        return np.c_[
            np.log(d.sqft), fl.fillna(self.floor_med if hasattr(self, "floor_med") else 1), fl.isna(),
            rel.fillna(self.rel_med if hasattr(self, "rel_med") else 0.5), d.penthouse,
            np.log(st.fillna(self.stories_med if hasattr(self, "stories_med") else 6)), st.isna(),
            yb.fillna(self.yb_med if hasattr(self, "yb_med") else 1990), yb.isna(),
            (yb >= 2020).astype(float), np.log(d.building_units.clip(lower=1)), cls,
            d.month_index]

    def location(self, d):
        return np.c_[self.oh.transform(d[["zip_code", "neighborhood"]].astype(str)),
                     self.ll_sc.transform(d[["lat", "lon"]].values), (d.borough == 1).astype(float)]

    def image(self, d, raw=None):
        """PCA image features; `raw` (n, views*512) overrides the stored building features,
        which is how the demo scores a building that is not in the dataset."""
        F = self._img_raw(d.building_id) if raw is None else raw
        Z = self.pca.transform(self.img_sc.transform(F))
        return Z / self.z_scale

    def linear_X(self, d, parts):
        blocks = []
        if "layout" in parts:  # clipped so one bad record cannot drive a linear extrapolation
            blocks.append(np.clip(self.lay_sc.transform(self.layout(d)), -6, 6))
        if "location" in parts:
            blocks.append(self.location(d))
        if "image" in parts:
            blocks.append(self.image(d))
        return np.hstack(blocks)

    def tree_X(self, d, parts, raw=None):
        """Raw (unscaled) features for trees; ZIP and neighbourhood as integer categories."""
        blocks, cat = [], []
        if "layout" in parts:
            blocks.append(self.layout(d))
        if "location" in parts:
            z = pd.Categorical(d.zip_code.astype(str), categories=self.zip_cats).codes
            nb = pd.Categorical(d.neighborhood, categories=self.nbh_cats).codes
            start = sum(b.shape[1] for b in blocks)
            blocks.append(np.c_[d.lat, d.lon, np.where(z < 0, np.nan, z), np.where(nb < 0, np.nan, nb)])
            cat = [start + 2, start + 3]
        if "image" in parts:
            blocks.append(self.image(d, raw))
        return np.hstack(blocks).astype(float), cat


def fit_gbt(X, y, cat, params, seed=0):
    m = HistGradientBoostingRegressor(loss="absolute_error" if params.get("l1") else "squared_error",
                                      learning_rate=params["lr"], max_iter=params["iters"],
                                      max_leaf_nodes=params["leaves"], min_samples_leaf=params["min_leaf"],
                                      l2_regularization=params["l2"], categorical_features=cat or None,
                                      early_stopping=False, random_state=seed)
    return m.fit(X, y)


class FusionNet(torch.nn.Module):
    """Proposal architecture adapted to two aerial views: image, location and layout branches,
    concatenated, then a 32-unit ReLU layer with dropout 0.3 and one log-price output."""

    def __init__(self, d_img, d_loc, d_lay, use_img=True):
        super().__init__()
        self.use_img = use_img
        self.img = torch.nn.Sequential(torch.nn.Linear(d_img, 64), torch.nn.ReLU(), torch.nn.Dropout(0.3))
        self.loc = torch.nn.Sequential(torch.nn.Linear(d_loc, 16), torch.nn.ReLU())
        self.lay = torch.nn.Sequential(torch.nn.Linear(d_lay, 16), torch.nn.ReLU())
        d = 32 + (64 if use_img else 0)
        self.head = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                        torch.nn.Linear(32, 1))

    def forward(self, xi, xl, xy):
        h = [self.loc(xl), self.lay(xy)]
        if self.use_img:
            h.insert(0, self.img(xi))
        return self.head(torch.cat(h, 1)).squeeze(1)


def train_fusion(tr, va, use_img, seed, epochs=200, lr=1e-3, wd=1e-4, patience=20):
    """tr/va: tuples (img, loc, lay, y) of float32 tensors. Huber loss on log price, Adam,
    early stopping on validation MAE in log space; restores the best epoch."""
    torch.manual_seed(seed)
    net = FusionNet(tr[0].shape[1], tr[1].shape[1], tr[2].shape[1], use_img)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = torch.nn.HuberLoss(delta=0.25)
    best, best_state, bad, best_ep = 1e9, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    n = len(tr[3])
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 128):
            j = perm[i:i + 128]
            opt.zero_grad()
            loss = lossf(net(tr[0][j], tr[1][j], tr[2][j]), tr[3][j])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = (net(*va[:3]) - va[3]).abs().mean().item()
        if v < best - 1e-5:
            best, bad, best_ep = v, 0, ep + 1
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, best, best_ep


def block_folds(df, k=5, seed=2027):
    """Assign each tax block to one of k folds."""
    blocks = np.array(sorted(df.block_id.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    f = {b: i % k for i, b in enumerate(blocks)}
    return df.block_id.map(f).values


class PhotoResidualStack:
    """Two-stage model: a structured GBT, plus a ridge 'photo head' that predicts, per building,
    the GBT's out-of-fold log-price residual from the building's image embedding.
    The head sees one row per building (weighted by its number of sales), so it has
    ~2,500 training rows and 32-64 inputs instead of letting trees split on image features."""

    def __init__(self, base_params, feats, bidx, k=64, alphas=(10, 30, 100, 300, 1000, 3000), views=(0, 1)):
        self.p, self.feats, self.bidx, self.k, self.alphas, self.views = base_params, feats, bidx, k, alphas, views

    def fit(self, d, seed=0):
        parts = ["layout", "location"]
        y = d.log_price.values
        oof = np.zeros(len(d))
        folds = block_folds(d, 5, seed=99)
        for f in range(5):
            a, b = folds != f, folds == f
            prep = Prep(d[a], self.feats, self.bidx, k_img=0)
            Xa, cat = prep.tree_X(d[a], parts)
            oof[b] = fit_gbt(Xa, y[a], cat, self.p, seed).predict(prep.tree_X(d[b], parts)[0])
        self.prep = Prep(d, self.feats, self.bidx, k_img=self.k, views=self.views)
        X, cat = self.prep.tree_X(d, parts)
        self.base = fit_gbt(X, y, cat, self.p, seed)
        g = pd.DataFrame({"b": d.building_id.values, "r": y - oof}).groupby("b").r.agg(["mean", "size"])
        self.Zb = self.prep.image(pd.DataFrame({"building_id": g.index}))
        self.rb, self.wb = g["mean"].values, g["size"].values
        self.set_alpha(self.alphas[len(self.alphas) // 2])
        return self

    def set_alpha(self, alpha):
        self.alpha = alpha
        self.head = Ridge(alpha=alpha).fit(self.Zb, self.rb, sample_weight=self.wb)
        return self

    def predict(self, d, raw=None, parts_only=False):
        X, _ = self.prep.tree_X(d, ["layout", "location"])
        base = self.base.predict(X)
        adj = self.head.predict(self.prep.image(d, raw))
        return (base, adj) if parts_only else base + adj
