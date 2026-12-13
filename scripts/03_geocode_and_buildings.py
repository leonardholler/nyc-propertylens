"""Fill missing coordinates with NYC Planning GeoSearch and build the building table
(one location per building = median of its sales' coordinates)."""
import json, time, urllib.parse, urllib.request
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
s = pd.read_csv(P / "condo_sales.csv", dtype={"zip_code": str, "parid": str})
BORO = {1: "Manhattan", 3: "Brooklyn"}

def geosearch(text):
    url = "https://geosearch.planninglabs.nyc/v2/search?" + urllib.parse.urlencode({"text": text, "size": 1})
    with urllib.request.urlopen(url, timeout=30) as r:
        f = json.load(r)["features"]
    if not f:
        return None, None, None
    lon, lat = f[0]["geometry"]["coordinates"]
    return lat, lon, f[0]["properties"].get("label")

miss = s.lat.isna()
cache = {}
for i in s[miss].index:
    street = s.at[i, "address"].split(",")[0]
    q = f"{street}, {BORO[int(s.at[i, 'borough'])]}"
    if q not in cache:
        cache[q] = geosearch(q); time.sleep(0.2)
    lat, lon, label = cache[q]
    s.at[i, "lat"], s.at[i, "lon"] = lat, lon
print("geocoded", miss.sum(), "rows;", s.lat.isna().sum(), "still missing")
s = s[s.lat.notna()].copy()
s.to_csv(P / "condo_sales.csv", index=False)
b = s.groupby("building_id").agg(lat=("lat", "median"), lon=("lon", "median"), n_sales=("price", "size"),
                                 address=("address", lambda a: a.iloc[0].split(",")[0]),
                                 split=("split", "first")).reset_index()
b.to_csv(P / "buildings.csv", index=False)
print(len(b), "buildings")
