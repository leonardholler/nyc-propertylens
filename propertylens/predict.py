"""End-to-end prediction for one condo unit: address -> coordinates -> aerial photo -> estimate."""
import json
import pickle
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from propertylens import aerial
from propertylens.apt import parse_floor

ROOT = Path(__file__).resolve().parents[1]
P, RES = ROOT / "data" / "processed", ROOT / "results"


def geocode(text):
    """NYC Planning GeoSearch. Returns dict(lat, lon, label, zip, borough) or None."""
    url = "https://geosearch.planninglabs.nyc/v2/search?" + urllib.parse.urlencode({"text": text, "size": 1})
    with urllib.request.urlopen(url, timeout=30) as r:
        f = json.load(r)["features"]
    if not f:
        return None
    lon, lat = f[0]["geometry"]["coordinates"]
    pr = f[0]["properties"]
    return dict(lat=lat, lon=lon, label=pr.get("label"), zip=pr.get("postalcode"), borough=pr.get("borough"))


class Estimator:
    def __init__(self):
        self.m = pickle.load(open(RES / "demo_model.pkl", "rb"))
        self.sales = pd.read_csv(P / "condo_sales.csv", dtype={"zip_code": str, "parid": str})
        self.b = pd.read_csv(P / "buildings.csv")
        self.backbone = self.m["cfg"]["backbone"]
        self.feats = np.load(P / f"aerial_{self.backbone}.npy")
        self._enc = None
        bstats = self.sales.groupby("building_id").agg(
            stories=("stories", "median"), year_built=("year_built", "median"),
            building_units=("building_units", "median"), neighborhood=("neighborhood", "first"),
            zip_code=("zip_code", "first"), borough=("borough", "first"),
            ppsf=("price", lambda p: np.nan), split=("split", "first"))
        g = self.sales.assign(ppsf=self.sales.price / self.sales.sqft).groupby("building_id").ppsf.median()
        bstats["ppsf"] = g
        self.bstats = self.b.set_index("building_id").join(bstats.drop(columns="split"))

    @property
    def enc(self):
        if self._enc is None:
            from propertylens.features import Encoder
            self._enc = Encoder(self.backbone)
        return self._enc

    def crop_path(self, building_id, view):
        """Path of a stored 224-px crop; downloads and caches it if the images were not built yet."""
        path = ROOT / "data" / "images" / view / f"{building_id}.jpg"
        if not path.exists():
            row = self.b.set_index("building_id").loc[building_id]
            building, context = aerial.crops(aerial.fetch(row.lat, row.lon))
            for v, im in (("building", building), ("context", context)):
                (ROOT / "data" / "images" / v).mkdir(parents=True, exist_ok=True)
                im.save(ROOT / "data" / "images" / v / f"{building_id}.jpg", quality=92)
        return str(path)

    def nearest_building(self, lat, lon):
        d = np.hypot((self.b.lat - lat) * 111_000, (self.b.lon - lon) * 84_000)
        i = int(np.argmin(d))
        return self.bstats.iloc[i], float(d.iloc[i])

    def photo(self, lat, lon):
        full = aerial.fetch(lat, lon)
        building, context = aerial.crops(full)
        raw = np.concatenate([self.enc.embed([building], rotations=4), self.enc.embed([context], rotations=4)], 1)
        return building, context, raw

    def visual_comps(self, raw_context, k=4, exclude=None):
        """Nearest training buildings in the context-view embedding (cosine similarity)."""
        F = self.feats[:, 1, :]
        Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
        q = raw_context.ravel() / np.linalg.norm(raw_context)
        sim = Fn @ q
        train_mask = (self.b.split == "train").to_numpy().copy()
        if exclude is not None:
            train_mask &= (self.b.building_id != exclude).values
        sim[~train_mask] = -9
        idx = np.argsort(-sim)[:k]
        out = self.bstats.iloc[idx].copy()
        out["similarity"] = sim[idx]
        return out

    def row(self, lat, lon, zip_code, neighborhood, borough, sqft, apt, stories, year_built,
            building_units, bldg_class="R4", month_index=23):
        floor, ph = parse_floor(apt, stories)
        return pd.DataFrame([dict(lat=lat, lon=lon, zip_code=str(zip_code), neighborhood=neighborhood,
                                  borough=borough, sqft=float(sqft), floor=floor, penthouse=ph,
                                  stories=float(stories) if stories else 0.0,
                                  year_built=float(year_built) if year_built else np.nan,
                                  building_units=float(building_units or 1), bldg_class=bldg_class,
                                  month_index=month_index, building_id="__new__")])

    def estimate(self, d, raw):
        """Returns (estimate with photo, estimate without photo). raw: (1, 1024) building+context."""
        base, adj = self.m["stack"].predict(d, raw=raw, parts_only=True)
        return float(np.exp(base + adj)[0]), float(np.exp(base)[0])
