"""Secondary experiment: do listing photos help on the public 535-house benchmark?

Grouped 5-fold cross-validation repeated over 3 seeds. Houses that share any byte-identical photo
are placed in the same fold group so a copied photo can never appear in both training and test."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from propertylens.evalutil import metrics

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "data" / "houses"
ROOMS = ["frontal", "kitchen", "bedroom", "bathroom"]
d = pd.read_csv(H / "raw" / "HousesInfo.txt", sep=" ", header=None,
                names=["beds", "baths", "area", "zipcode", "price"])
n = len(d)

# union-find over houses sharing an identical image
parent = list(range(n))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
seen = {}
for i in range(n):
    for r in ROOMS:
        h = hashlib.md5((H / "raw" / f"{i+1}_{r}.jpg").read_bytes()).hexdigest()
        if h in seen:
            parent[find(i)] = find(seen[h])
        else:
            seen[h] = i
groups = np.array([find(i) for i in range(n)])
print("houses", n, "groups", len(set(groups)), "houses in shared-photo groups",
      int(sum(np.bincount(groups)[groups] > 1)))

feats = {b: np.load(H / f"feat_{b}.npy") for b in ["resnet18", "clip"]}
y = np.log(d.price.values)

def structured(tr, te):
    num = np.c_[np.log(d.area), d.beds, d.baths]
    sc = StandardScaler().fit(num[tr])
    oh = OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=False).fit(d[["zipcode"]].iloc[tr])
    X = np.c_[sc.transform(num), oh.transform(d[["zipcode"]])]
    return X[tr], X[te]

def photo(tr, te, backbone, rooms, k=32):
    f = feats[backbone][:, [ROOMS.index(r) for r in rooms], :].mean(1)
    sc = StandardScaler().fit(f[tr])
    p = PCA(k, random_state=0).fit(sc.transform(f[tr]))
    Z = p.transform(sc.transform(f))
    Z /= Z[tr].std(0, keepdims=True).mean()
    return Z[tr], Z[te]

ALPHAS = np.logspace(-2, 4, 25)
def run(kind, tr, te, backbone="clip", rooms=ROOMS, seed=0):
    if kind == "median":
        return np.full(len(te), np.median(y[tr]))
    if kind == "gbt_structured":
        X = np.c_[np.log(d.area), d.beds, d.baths, d.zipcode]
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=10,
                                          categorical_features=[3], random_state=seed)
        return m.fit(X[tr], y[tr]).predict(X[te])
    parts_tr, parts_te = [], []
    if kind in ("ridge_structured", "ridge_both"):
        a, b = structured(tr, te); parts_tr.append(a); parts_te.append(b)
    if kind in ("ridge_photos", "ridge_both"):
        a, b = photo(tr, te, backbone, rooms); parts_tr.append(a); parts_te.append(b)
    m = RidgeCV(alphas=ALPHAS).fit(np.hstack(parts_tr), y[tr])
    return m.predict(np.hstack(parts_te))

configs = [("Median price", "median", {}),
           ("Layout + ZIP, ridge", "ridge_structured", {}),
           ("Layout + ZIP, gradient-boosted trees", "gbt_structured", {}),
           ("Photos only (4 rooms, CLIP)", "ridge_photos", {}),
           ("Layout + ZIP + frontal photo (CLIP)", "ridge_both", {"rooms": ["frontal"]}),
           ("Layout + ZIP + 4 photos (ResNet-18)", "ridge_both", {"backbone": "resnet18"}),
           ("Layout + ZIP + 4 photos (CLIP)", "ridge_both", {})]
for r in ROOMS[1:]:
    configs.append((f"Layout + ZIP + {r} photo (CLIP)", "ridge_both", {"rooms": [r]}))

rows, oof_store = [], {}
for seed in range(3):
    rng = np.random.default_rng(100 + seed)
    ug = np.unique(groups); rng.shuffle(ug)
    fold_of = {g: i % 5 for i, g in enumerate(ug)}
    fold = np.array([fold_of[g] for g in groups])
    for label, kind, kw in configs:
        pred = np.zeros(n)
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            pred[te] = run(kind, tr, te, seed=seed, **kw)
        m = metrics(d.price, np.exp(pred)); m.update(model=label, seed=seed)
        rows.append(m); oof_store[(label, seed)] = np.exp(pred)

res = pd.DataFrame(rows)
summary = res.groupby("model", sort=False).agg(MAE=("MAE", "mean"), MAE_sd=("MAE", "std"),
                                               MdAPE=("MdAPE", "mean"), within10=("within10", "mean")).round(1)
print(summary.to_string())
out = ROOT / "results"
summary.to_csv(out / "houses_summary.csv")
res.to_csv(out / "houses_all_seeds.csv", index=False)

# paired bootstrap (over fold groups) of the MAE change from adding 4 CLIP photos, seed 0
a = oof_store[("Layout + ZIP, ridge", 0)]; b = oof_store[("Layout + ZIP + 4 photos (CLIP)", 0)]
ae_a, ae_b = np.abs(a - d.price.values), np.abs(b - d.price.values)
ug = np.unique(groups); rng = np.random.default_rng(7); diffs = []
idx_of = {g: np.where(groups == g)[0] for g in ug}
for _ in range(2000):
    pick = np.concatenate([idx_of[g] for g in rng.choice(ug, len(ug))])
    diffs.append(ae_b[pick].mean() - ae_a[pick].mean())
ci = np.percentile(diffs, [2.5, 97.5])
json.dump({"mae_change_4photos_vs_ridge": float(ae_b.mean() - ae_a.mean()),
           "ci95": [float(ci[0]), float(ci[1])],
           "n_groups": int(len(ug))}, open(out / "houses_bootstrap.json", "w"), indent=1)
print("MAE change from photos", round(ae_b.mean() - ae_a.mean()), "95% CI", ci.round())
