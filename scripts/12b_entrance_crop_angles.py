"""Amendment 1: signed angle from camera heading to the address, for cropping toward the building."""
import json, math, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
TOKEN = Path.home().joinpath(".mapillary_token").read_text().strip()
sel = pd.read_csv(P / "street_images.csv")
pts = pd.read_csv(P / "building_address_points.csv").set_index("building_id")
b = pd.read_csv(P / "buildings.csv").set_index("building_id")

def meta(image_id):
    url = f"https://graph.mapillary.com/{image_id}?fields=computed_geometry,geometry,computed_compass_angle,compass_angle"
    for a in range(4):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"OAuth {TOKEN}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(1.5 * 2 ** a)
    return {}

with ThreadPoolExecutor(8) as ex:
    metas = list(ex.map(meta, sel.image_id))
rel = []
for r, m in zip(sel.itertuples(), metas):
    geom = (m.get("computed_geometry") or m.get("geometry") or {}).get("coordinates")
    ang = m.get("computed_compass_angle", m.get("compass_angle"))
    p = pts.loc[r.building_id]
    alat, alon = (p.alat, p.alon) if pd.notna(p.alat) else (b.at[r.building_id, "lat"], b.at[r.building_id, "lon"])
    if not geom or ang is None:
        rel.append(float("nan")); continue
    lon, lat = geom
    y = math.sin(math.radians(alon - lon)) * math.cos(math.radians(alat))
    x = (math.cos(math.radians(lat)) * math.sin(math.radians(alat)) -
         math.sin(math.radians(lat)) * math.cos(math.radians(alat)) * math.cos(math.radians(alon - lon)))
    brg = (math.degrees(math.atan2(y, x)) + 360) % 360
    rel.append((brg - ang + 180) % 360 - 180)
sel["rel_angle"] = rel
sel.to_csv(P / "street_images.csv", index=False)
print("signed angles:", sel.rel_angle.notna().sum(), "of", len(sel), "| median |rel|", sel.rel_angle.abs().median())
