"""NYC PropertyLens demo: value a Manhattan or Brooklyn condo from its address, layout and an
aerial photo of the building. Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from propertylens.predict import Estimator, geocode  # noqa: E402

st.set_page_config(page_title="NYC PropertyLens", page_icon="🏙️", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1280px;}
  h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0;}
  .sub {color:#666; font-size: 1.05rem; margin-top: .2rem; margin-bottom: 1.2rem;}
  .big {font-size: 2.6rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1;}
  .lbl {color:#666; font-size: .85rem; text-transform: uppercase; letter-spacing: .06em;}
  .card {border:1px solid #e6e6e6; border-radius: 10px; padding: 14px 18px; background:#fff;}
  .pos {color:#1b64be; font-weight:600;} .neg {color:#c2410c; font-weight:600;}
  [data-testid="stToolbar"], [data-testid="stDecoration"], header[data-testid="stHeader"] {display:none !important;}
  .tag {display:inline-block; padding:2px 10px; border-radius: 999px; font-size:.8rem;
        background:#eef4fd; color:#1757ac; margin-right:6px;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return Estimator()


E = load()
TEST = pd.read_csv(ROOT / "results" / "condo_test_predictions.csv", dtype={"parid": str})
TEST_SALES = E.sales[E.sales.split == "test"].reset_index(drop=True)  # same row order as TEST
BEST = E.m["name"]
BASE = "GBT: layout + location"  # the same structured model without the photo head
RES = pd.read_csv(ROOT / "results" / "condo_test_results.csv").set_index("model")
MDAPE = RES.at[BEST, "MdAPE"]

st.markdown("# NYC PropertyLens")
st.markdown('<div class="sub">Condo sale-price estimates from address, layout and an aerial photo '
            'of the building &middot; trained on 17,014 recorded Manhattan and Brooklyn sales (2024-2025)</div>',
            unsafe_allow_html=True)
tab1, tab2 = st.tabs(["Value a condo", "Held-out test sales"])


def money(x):
    return f"${x/1e6:,.2f}M" if x >= 1e6 else f"${x/1e3:,.0f}K"


def nice(a):
    import re
    return re.sub(r"(\d)([A-Z])", lambda m: m.group(1) + m.group(2).lower(), str(a).title())


with tab1:
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    address = c1.text_input("Address", "200 Riverside Boulevard, Manhattan")
    apt = c2.text_input("Apartment", "12C")
    sqft = c3.number_input("Interior sq ft", 250, 10000, 1250, step=25)
    go = c4.button("Estimate", type="primary", width="stretch")
    if go or "res" in st.session_state:
        if go:
            with st.spinner("Finding the address and downloading the aerial photo..."):
                g = geocode(address)
                if g is None:
                    st.error("Address not found by NYC GeoSearch."); st.stop()
                nb, dist = E.nearest_building(g["lat"], g["lon"])
                building, context, raw = E.photo(g["lat"], g["lon"])
            st.session_state.res = dict(g=g, nb=nb, dist=dist, building=building, context=context, raw=raw,
                                        apt=apt, sqft=sqft)
        r = st.session_state.res
        g, nb, dist = r["g"], r["nb"], r["dist"]
        known = dist < 40
        with st.expander("Building details (filled from DOF records when the building is known)", expanded=False):
            k1, k2, k3 = st.columns(3)
            stories = k1.number_input("Building stories", 1, 120, int(nb.stories) if known and nb.stories > 0 else 12)
            yb = k2.number_input("Year built", 1850, 2026, int(nb.year_built) if known and nb.year_built > 0 else 2000)
            units = k3.number_input("Units in building", 1, 2000, int(nb.building_units) if known else 50)
        d = E.row(g["lat"], g["lon"], g["zip"] or nb.zip_code, nb.neighborhood, int(nb.borough), r["sqft"], r["apt"],
                  stories, yb, units)
        est, base = E.estimate(d, r["raw"])
        left, right = st.columns([1.25, 1])
        with left:
            i1, i2 = st.columns(2)
            i1.image(r["building"], caption="Building view (80 m)", width="stretch")
            i2.image(r["context"], caption="Neighborhood view (256 m)", width="stretch")
            st.caption("NYS ITS orthoimagery, 12-inch, 2022-2025")
        with right:
            st.markdown(f'<span class="tag">{nice(g["label"].split(",")[0])}</span>'
                        f'<span class="tag">{nice(nb.neighborhood)}</span>'
                        f'<span class="tag">{"Known building" if known else "New building"}'
                        f'{" · in test set" if known and nb.name in set(TEST.building_id) else ""}</span>',
                        unsafe_allow_html=True)
            st.markdown('<div class="lbl" style="margin-top:14px">Estimated sale price</div>'
                        f'<div class="big">{money(est)}</div>'
                        f'<div class="sub">${est/d.sqft[0]:,.0f}/sq ft &middot; half of held-out estimates fall within &plusmn;{MDAPE:.0f}%</div>',
                        unsafe_allow_html=True)
            delta = est / base - 1
            st.markdown(f'<div class="card">Without the photo: <b>{money(base)}</b><br>'
                        f'The aerial photo moves the estimate '
                        f'<span class="{"pos" if delta >= 0 else "neg"}">{delta:+.1%}</span></div>',
                        unsafe_allow_html=True)
        st.markdown("#### Visually similar training buildings")
        comps = E.visual_comps(r["raw"][:, 512:], k=4, exclude=nb.name if known else None)
        cols = st.columns(4)
        for col, (bid, row) in zip(cols, comps.iterrows()):
            col.image(E.crop_path(bid, "context"), width="stretch")
            col.markdown(f"**{nice(row.address)}**  \n{nice(row.neighborhood)} · median ${row.ppsf:,.0f}/sq ft")

with tab2:
    st.markdown("Every sale below is in a tax block the model never saw during training or tuning.")
    assert (TEST_SALES.parid.values == TEST.parid.values).all()
    TEST["label"] = [f"{nice(a.split(',')[0])}, {a.split(',')[1].strip() if ',' in a else ''}  ·  sold {str(d)[:10]}  ·  {money(pr)}"
                     for a, d, pr in zip(TEST_SALES.address, TEST_SALES.sale_date, TEST.price)]
    order = TEST.sort_values("price", ascending=False).index.tolist()
    ape = (TEST[BEST] / TEST.price - 1).abs()
    default = int(ape[(TEST.price > 1.5e6) & (TEST.price < 4e6)].sub(ape.median()).abs().idxmin())
    pick = st.selectbox("Choose a held-out sale", order, index=order.index(default), format_func=lambda i: TEST.label[i])
    t = TEST.loc[pick]
    srow = TEST_SALES.loc[pick]
    a, bcol, ccol = st.columns([1, 1, 1.2])
    a.image(E.crop_path(t.building_id, "building"), caption="Building view",
            width="stretch")
    bcol.image(E.crop_path(t.building_id, "context"), caption="Neighborhood view",
               width="stretch")
    with ccol:
        err = t[BEST] / t.price - 1
        st.markdown(f'<div class="lbl">Recorded closing price</div><div class="big">{money(t.price)}</div>'
                    f'<div class="lbl" style="margin-top:12px">PropertyLens estimate</div>'
                    f'<div class="big" style="color:#1b64be">{money(t[BEST])}</div>'
                    f'<div class="sub">Error {err:+.1%} &middot; without photo {money(t[BASE])} '
                    f'({t[BASE]/t.price-1:+.1%})</div>', unsafe_allow_html=True)
        fl = "" if pd.isna(srow.floor) else f"floor {int(srow.floor)} of "
        st.markdown(f"{srow.sqft:,.0f} sq ft · {fl}{int(srow.stories) if srow.stories > 0 else '?'} stories · built "
                    f"{'' if pd.isna(srow.year_built) else int(srow.year_built)} · sold {str(srow.sale_date)[:10]}")
