"""Fetch the 2027 assessment roll rows for sold units that are not yet on the 2024-2026 rolls
(mostly new developments whose unit lots were created after 2025)."""
import pandas as pd
from pathlib import Path
from propertylens.socrata import query

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
s = pd.read_csv(RAW / "dof_sales_condo_2024_2025.csv", dtype=str)
s["parid"] = s.borough + s.block.str.zfill(5) + s.lot.str.zfill(4)
pv = pd.read_csv(RAW / "dof_pvad_condo_units_2024_2026.csv", dtype=str)
missing = sorted(set(s.parid) - set(pv.parid))
fields = ("parid,boro,block,lot,year,period,bldg_class,aptno,gross_sqft,residential_area_gross,"
          "bld_story,yrbuilt,units,housenum_lo,street_name,zip_code,condo_number,appt_lot,"
          "lot_frt,lot_dep,num_bldgs")
rows = []
for i in range(0, len(missing), 150):
    ids = ",".join(f"'{p}'" for p in missing[i:i + 150])
    rows += query("8y4t-faws", select=fields, where=f"parid in ({ids}) AND year='2027'")
out = pd.DataFrame(rows)
out.to_csv(RAW / "dof_pvad_condo_units_2027_missing.csv", index=False)
print(len(missing), "missing parids;", out.parid.nunique() if len(out) else 0, "found on 2027 roll")
