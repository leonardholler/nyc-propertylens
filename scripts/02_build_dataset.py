"""Join recorded condo sales to unit records, apply exclusions, and assign building-grouped splits.

Output: data/processed/condo_sales.csv (one row per retained sale) and
        data/processed/exclusions.csv (counts per exclusion rule, in order).
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from propertylens.apt import parse_floor

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

s = pd.read_csv(RAW / "dof_sales_condo_2024_2025.csv", dtype=str)
pv = pd.concat([pd.read_csv(RAW / "dof_pvad_condo_units_2024_2026.csv", dtype=str),
                pd.read_csv(RAW / "dof_pvad_condo_units_2027_missing.csv", dtype=str)])
s["parid"] = s.borough + s.block.str.zfill(5) + s.lot.str.zfill(4)
s["price"] = pd.to_numeric(s.sale_price, errors="coerce")
s["date"] = pd.to_datetime(s.sale_date)
s["sale_year"] = s.date.dt.year

# one unit record per parid and roll year: final-roll period 3 preferred over tentative period 1
for c in ["gross_sqft", "bld_story", "year", "period", "yrbuilt"]:
    pv[c] = pd.to_numeric(pv[c], errors="coerce")
pv = pv.sort_values(["parid", "year", "period"]).drop_duplicates(["parid", "year"], keep="last")

log = []
def keep(df, mask, rule):
    log.append({"rule": rule, "removed": int((~mask).sum()), "remaining": int(mask.sum())})
    return df[mask].copy()

log.append({"rule": "Recorded Manhattan/Brooklyn residential condo unit sales 2024-2025 "
                    "(classes R1,R2,R3,R4,R6)", "removed": 0, "remaining": len(s)})
s = keep(s, s.price >= 100_000, "Price below $100,000 (zero, nominal or non-market transfer)")

# bundled transfers: one deed price recorded against several units of the same building/day
key = ["borough", "block", "sale_date", "price"]
bundle = s.groupby(key).parid.transform("count") > 1
s = keep(s, ~bundle, "Same price, date and tax block recorded for several units (bundled sale)")

# join the unit record from the roll year nearest the sale (sale year + 1 preferred: that roll's
# physical description is current at the sale date)
pv["roll_year"] = pv.year
cand = s[["parid", "sale_year"]].reset_index().merge(pv, on="parid", how="left")
cand["dist"] = (cand.roll_year - (cand.sale_year + 1)).abs() + 0.1 * (cand.roll_year < cand.sale_year + 1)
cand = cand.sort_values(["index", "dist"]).drop_duplicates("index").set_index("index")
for c in ["aptno", "gross_sqft", "bld_story", "condo_number", "appt_lot", "yrbuilt", "roll_year",
          "housenum_lo", "street_name"]:
    s[c] = cand[c]
s = keep(s, s.gross_sqft.notna(), "No unit record on the 2024-2027 assessment rolls")
s = keep(s, s.gross_sqft.between(250, 10_000), "Unit area outside 250-10,000 sq ft")
apt_ok = ~s.aptno.fillna("").str.upper().str.match(r"^(RES|COM|COMM|STOR|PARK|PKG|S\d)")
s = keep(s, apt_ok, "Non-dwelling unit label (RES/COM/storage/parking)")
ppsf = s.price / s.gross_sqft
s = keep(s, ppsf.between(150, 20_000), "Price per sq ft outside $150-$20,000 (data-entry check)")

# coordinates: from the sales file; rows without them are geocoded in script 03
s["lat"] = pd.to_numeric(s.latitude, errors="coerce")
s["lon"] = pd.to_numeric(s.longitude, errors="coerce")

# building identity: DOF condominium number; fallback borough-block-apportionment lot
s["building_id"] = np.where(s.condo_number.notna() & (s.condo_number != "0"),
                            "C" + s.condo_number.astype(str),
                            "B" + s.borough + "-" + s.block + "-" + s.appt_lot.astype(str))
s["block_id"] = s.borough + "-" + s.block.str.zfill(5)

# building height: values above 110 stories are roll data-entry errors (e.g. 342.59); treat as missing
s["bld_story"] = s.bld_story.where(s.bld_story <= 110, 0)
yb = pd.to_numeric(s.year_built, errors="coerce")
yb = yb.where(yb > 1800, s.yrbuilt.where(s.yrbuilt > 1800))
s["year_built_num"] = yb
fp = [parse_floor(a, st) for a, st in zip(s.aptno, s.bld_story)]
s["floor"] = [f for f, _ in fp]
s["penthouse"] = [p for _, p in fp]
s["month_index"] = (s.date.dt.year - 2024) * 12 + s.date.dt.month - 1
s["log_price"] = np.log(s.price)

# building-block grouped split 70/15/15: every sale of every building on a tax block shares a split
rng = np.random.default_rng(4995)
blocks = np.array(sorted(s.block_id.unique()))
rng.shuffle(blocks)
n = len(blocks)
split_of = {b: ("train" if i < 0.70 * n else "val" if i < 0.85 * n else "test") for i, b in enumerate(blocks)}
s["split"] = s.block_id.map(split_of)

cols = ["parid", "building_id", "block_id", "borough", "neighborhood", "zip_code", "address",
        "aptno", "building_class_at_time_of", "sale_date", "sale_year", "month_index", "price",
        "log_price", "gross_sqft", "bld_story", "floor", "penthouse", "year_built_num",
        "residential_units", "lat", "lon", "nta", "roll_year", "housenum_lo", "street_name", "split"]
s = s[cols].rename(columns={"building_class_at_time_of": "bldg_class", "gross_sqft": "sqft",
                            "bld_story": "stories", "year_built_num": "year_built"})
s.to_csv(OUT / "condo_sales.csv", index=False)
pd.DataFrame(log).to_csv(OUT / "exclusions.csv", index=False)
print(pd.DataFrame(log).to_string())
print(s.split.value_counts().to_dict(), "buildings", s.building_id.nunique(), "blocks", s.block_id.nunique())
print("missing lat", s.lat.isna().sum(), "floor parsed", s.floor.notna().mean().round(3))
