"""Find and download street-level entrance photos (Mapillary API v4) for every building, by the pre-registered rule.

1. Geocode each building's street address with NYC GeoSearch (address point on the frontage).
2. Query non-panoramic Mapillary images within 45 m; keep those facing the address point
   (|compass - bearing| <= 35 deg) and 6-40 m away; score = dAngle/35 + |dist-15|/25 - 0.3*(2019+); keep best 2.
3. Download the 1024-px thumbnails. Token is read from ~/.mapillary_token (never stored in the repo).
"""
import json, math, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P, IMG = ROOT / "data" / "processed", ROOT / "data" / "images" / "street"
IMG.mkdir(parents=True, exist_ok=True)
TOKEN = Path.home().joinpath(".mapillary_token").read_text().strip()
BORO = {1: "Manhattan", 3: "Brooklyn"}

def get(url, headers=None, tries=4):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if a == tries - 1:
                raise
            time.sleep(1.5 * 2 ** a)

s = pd.read_csv(P / "condo_sales.csv")
b = pd.read_csv(P / "buildings.csv")
first = s.groupby("building_id").agg(street=("address", lambda a: a.iloc[0].split(",")[0].strip()),
                                     borough=("borough", "first"))
b = b.join(first, on="building_id")

# ---- 1. address points ----
geo_file = P / "building_address_points.csv"
if geo_file.exists():
    g = pd.read_csv(geo_file)
else:
    def geo(row):
        q = f"{row.street}, {BORO[int(row.borough)]}"
        try:
            f = json.loads(get("https://geosearch.planninglabs.nyc/v2/search?" +
                               urllib.parse.urlencode({"text": q, "size": 1})))["features"]
        except Exception:
            f = []
        if not f:
            return (row.building_id, None, None, None)
        lon, lat = f[0]["geometry"]["coordinates"]
        return (row.building_id, lat, lon, f[0]["properties"].get("label"))
    with ThreadPoolExecutor(4) as ex:
        g = pd.DataFrame(list(ex.map(geo, b.itertuples())), columns=["building_id", "alat", "alon", "alabel"])
    g.to_csv(geo_file, index=False)
b = b.merge(g, on="building_id", how="left")
# an address point far from the tax-lot centroid means a bad match: fall back to the centroid
d_m = ((b.alat - b.lat) * 111_000) ** 2 + ((b.alon - b.lon) * 84_300) ** 2
bad = b.alat.isna() | (d_m ** 0.5 > 150)
b.loc[bad, "alat"], b.loc[bad, "alon"] = b.lat[bad], b.lon[bad]
print("address points:", (~bad).sum(), "geocoded,", bad.sum(), "fall back to lot centroid", flush=True)

# ---- 2. candidate images ----
def bearing(lat1, lon1, lat2, lon2):
    y = math.sin(math.radians(lon2 - lon1)) * math.cos(math.radians(lat2))
    x = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) -
         math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(math.radians(lon2 - lon1)))
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def dist(lat1, lon1, lat2, lon2):
    return math.hypot((lat2 - lat1) * 111_000, (lon2 - lon1) * 111_000 * math.cos(math.radians(lat1)))

def candidates(row):
    dlat, dlon = 45 / 111_000, 45 / (111_000 * math.cos(math.radians(row.alat)))
    bbox = f"{row.alon-dlon},{row.alat-dlat},{row.alon+dlon},{row.alat+dlat}"
    url = ("https://graph.mapillary.com/images?" + urllib.parse.urlencode(
        {"fields": "id,computed_compass_angle,compass_angle,computed_geometry,geometry,captured_at,is_pano,thumb_1024_url",
         "bbox": bbox, "limit": 500}))
    try:
        data = json.loads(get(url, {"Authorization": f"OAuth {TOKEN}"})).get("data", [])
    except Exception as exc:
        return row.building_id, [], str(exc)
    out = []
    for im in data:
        if im.get("is_pano"):
            continue
        geom = (im.get("computed_geometry") or im.get("geometry") or {}).get("coordinates")
        ang = im.get("computed_compass_angle", im.get("compass_angle"))
        if not geom or ang is None or not im.get("thumb_1024_url"):
            continue
        lon, lat = geom
        dd = dist(lat, lon, row.alat, row.alon)
        da = abs((bearing(lat, lon, row.alat, row.alon) - ang + 180) % 360 - 180)
        if 6 <= dd <= 40 and da <= 35:
            year = time.gmtime(im["captured_at"] / 1000).tm_year
            score = da / 35 + abs(dd - 15) / 25 - 0.3 * (year >= 2019)
            out.append(dict(building_id=row.building_id, image_id=im["id"], dist_m=round(dd, 1),
                            angle_diff=round(da, 1), year=year, score=score, url=im["thumb_1024_url"]))
    out.sort(key=lambda r: r["score"])
    return row.building_id, out[:2], None

sel_file = P / "street_images.csv"
if sel_file.exists():
    sel = pd.read_csv(sel_file)
else:
    rows, errs = [], 0
    with ThreadPoolExecutor(6) as ex:
        for i, (bid, best, err) in enumerate(ex.map(candidates, b.itertuples())):
            rows += best
            errs += err is not None
            if (i + 1) % 500 == 0:
                print("searched", i + 1, "buildings; images so far", len(rows), "errors", errs, flush=True)
    sel = pd.DataFrame(rows)
    sel.to_csv(sel_file, index=False)
print("buildings with a street image:", sel.building_id.nunique(), "of", len(b), flush=True)

# ---- 3. download ----
def dl(r):
    out = IMG / f"{r.image_id}.jpg"
    if out.exists():
        return 1
    try:
        out.write_bytes(get(r.url))
        return 1
    except Exception:
        return 0
with ThreadPoolExecutor(8) as ex:
    ok = sum(ex.map(dl, sel.itertuples()))
print("downloaded", ok, "of", len(sel), flush=True)
