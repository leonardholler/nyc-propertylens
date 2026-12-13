"""Add a building-size attribute: number of residential condo units in the building (DOF roll),
counted per condominium number. No price or valuation fields are used."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, P = ROOT / "data" / "raw", ROOT / "data" / "processed"
pv = pd.concat([pd.read_csv(RAW / "dof_pvad_condo_units_2024_2026.csv", dtype=str),
                pd.read_csv(RAW / "dof_pvad_condo_units_2027_missing.csv", dtype=str)])
pv = pv[pv.condo_number.notna() & (pv.condo_number != "0")]
units = pv.groupby("condo_number").parid.nunique()
s = pd.read_csv(P / "condo_sales.csv", dtype={"zip_code": str, "parid": str})
cn = s.building_id.str.extract(r"^C(\d+)")[0]
s["building_units"] = cn.map(units)
s.to_csv(P / "condo_sales.csv", index=False)
print(s.building_units.describe().round(1).to_dict(), "missing", s.building_units.isna().sum())
