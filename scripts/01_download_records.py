"""Download the two official NYC record sets used for the condo dataset.

1. DOF citywide annualized sales (NYC Open Data w2pb-icbu): recorded condo unit sales,
   2024-01-01 to 2025-12-31, Manhattan (1) and Brooklyn (3), residential condo unit classes.
2. DOF Property Valuation and Assessment Data (8y4t-faws): one row per condo unit and roll year,
   giving unit gross square feet, apartment number and building stories.
   Market and assessed values are deliberately NOT downloaded (they are automated valuations).
"""
import pandas as pd
from pathlib import Path
from propertylens.socrata import query

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
CLASSES = ("R1", "R2", "R3", "R4", "R6")
cls = ",".join(f"'{c}'" for c in CLASSES)

sales = query(
    "w2pb-icbu",
    where=(f"sale_date >= '2024-01-01' AND sale_date < '2026-01-01' AND borough in ('1','3') "
           f"AND building_class_at_time_of in ({cls})"),
    order="sale_date, bbl",
)
sales = pd.DataFrame(sales)
sales.to_csv(RAW / "dof_sales_condo_2024_2025.csv", index=False)
print("sales rows", len(sales))

fields = ("parid,boro,block,lot,year,period,bldg_class,aptno,gross_sqft,residential_area_gross,"
          "bld_story,yrbuilt,units,housenum_lo,street_name,zip_code,condo_number,appt_lot,"
          "lot_frt,lot_dep,num_bldgs")
pv = query(
    "8y4t-faws",
    select=fields,
    where=f"boro in ('1','3') AND bldg_class in ({cls}) AND year in ('2024','2025','2026')",
    order="parid, year, period",
)
pv = pd.DataFrame(pv)
pv.to_csv(RAW / "dof_pvad_condo_units_2024_2026.csv", index=False)
print("assessment rows", len(pv))
