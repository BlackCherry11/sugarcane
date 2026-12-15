"""
Lumora — Mahonda harvest tracker: which fields were cut this season and when, how they are
regrowing, and which fields look unhealthy. Reads data/processed/dashboard/mahonda_harvest_tracker.csv
and mahonda_crop_health.csv, written by scripts/sugarcane/harvest_and_health.py.
"""

import json
import os

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

D = "data/processed/dashboard"
STATUS_STYLE = {   # colour, plain-language meaning
    "Standing": ("#16a34a", "not cut this season"),
    "Cut (regrowing)": ("#38bdf8", "cut, and green again"),
    "Cut (bare)": ("#d97706", "cut, not green yet"),
    "Partly cut?": ("#a855f7", "radar fell a little: part of the field may be cut"),
}

st.set_page_config(page_title="Mahonda Harvest Tracker", page_icon="🌾", layout="wide",
                   initial_sidebar_state="collapsed")

need = [f"{D}/mahonda_harvest_tracker.csv", f"{D}/mahonda_blocks_fields.geojson"]
if not all(os.path.exists(p) for p in need):
    st.error("No harvest data yet: run `python scripts/sugarcane/harvest_and_health.py` (or update_data.py).")
    st.stop()


@st.cache_data
def load():
    t = pd.read_csv(f"{D}/mahonda_harvest_tracker.csv")
    h = pd.read_csv(f"{D}/mahonda_crop_health.csv") if os.path.exists(f"{D}/mahonda_crop_health.csv") else None
    with open(f"{D}/mahonda_blocks_fields.geojson") as f:
        gj = json.load(f)
    return t, h, gj


t, health, gj = load()
st.title("🌾 Harvest tracker")
st.caption(
    "Which fields were cut this season and when, worked out from satellite photos (greenness) and radar. "
    "**These are satellite estimates, not the estate's records.** Once the estate shares its harvest "
    "schedule, any cut that is not on it can be flagged as unplanned."
)

c = st.columns(4)
for col, s in zip(c, STATUS_STYLE):
    sub = t[t.status == s]
    col.metric(s, f"{len(sub)} fields", help=STATUS_STYLE[s][1])
    col.caption(f"{sub.area_ha.sum():.0f} ha · {STATUS_STYLE[s][1]}")

col_map, col_chart = st.columns([3, 2])
by_id = t.set_index("field_id")
for f in gj["features"]:
    fid = f["properties"]["block_id"]
    r = by_id.loc[fid] if fid in by_id.index else None
    f["properties"]["Field"] = f"Field {fid}"
    f["properties"]["Status"] = r.status if r is not None else "?"
    f["properties"]["Cut"] = (f"{r.cut_from} to {r.cut_to} ({r.cut_source})"
                              if r is not None and isinstance(r.cut_to, str) else "not cut")
    f["properties"]["Now"] = f"NDVI {r.ndvi_now} on {r.ndvi_now_date}" if r is not None else ""

with col_map:
    m = folium.Map(tiles=None, control_scale=True, max_zoom=19)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics", name="Satellite Photo", max_zoom=19).add_to(m)
    layer = folium.GeoJson(
        gj, name="Fields",
        style_function=lambda f: {"color": "#ffffff", "weight": 1, "fillOpacity": 0.65,
                                  "fillColor": STATUS_STYLE.get(f["properties"]["Status"], ("#888",))[0]},
        tooltip=folium.GeoJsonTooltip(fields=["Field", "Status", "Cut", "Now"], aliases=["", "", "Cut:", "Now:"]),
    ).add_to(m)
    m.fit_bounds(layer.get_bounds())
    st_folium(m, height=520, use_container_width=True, key="harvest_map", returned_objects=[])
    st.caption("  ·  ".join(f"<span style='color:{c}'>■</span> {s}" for s, (c, _) in STATUS_STYLE.items()),
               unsafe_allow_html=True)

with col_chart:
    cut = t[t.cut_to.notna() & t.status.str.startswith("Cut")].copy()
    if len(cut):
        cut["month"] = pd.to_datetime(cut.cut_to).dt.to_period("M").dt.to_timestamp()
        per = cut.groupby("month").agg(fields=("field_id", "count"), ha=("area_ha", "sum")).reset_index()
        fig = px.bar(per, x="month", y="ha", text="fields", labels={"month": "", "ha": "hectares cut"},
                     title="Area cut per month (label = number of fields)")
        fig.update_traces(marker_color="#38bdf8", textposition="outside")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), xaxis_tickformat="%b %Y",
                          yaxis_range=[0, per.ha.max() * 1.18])
        st.plotly_chart(fig, width="stretch")
    if health is not None:
        flagged = health[health.check.fillna("") != ""]
        st.markdown(f"#### 🩺 Crop health: {len(flagged)} field(s) to look at")
        if len(flagged):
            for r in flagged.itertuples():
                st.markdown(f"- **Field {r.field_id}** ({r.check}): {r.reason}")
        else:
            st.write("No standing field is clearly behind the others.")
        st.caption("Slow regrowth after a cut can be cattle grazing on the young cane, replanting or a failed "
                   "ratoon. A standing field falling behind can be drought, pests, waterlogging or weeds.")

st.subheader("📋 All fields")
show = t[["field_id", "area_ha", "status", "cut_from", "cut_to", "cut_source", "radar_drop_db", "ndvi_now",
          "ndvi_now_date", "weeks_since_cut"]]
st.dataframe(show, width="stretch", hide_index=True,
             column_config={"cut_from": "last green photo", "cut_to": "first cut photo",
                            "radar_drop_db": st.column_config.NumberColumn("radar fall (dB)", format="%.1f")})
st.download_button("📥 Download (CSV)", t.to_csv(index=False).encode(), "mahonda_harvest_tracker.csv", "text/csv")

with st.expander("How this is worked out"):
    st.markdown("""
- **Cut:** greenness (NDVI) falls from above 0.5 to below 0.35 between two clear photos. The cut
  happened somewhere between them. If the radar also dropped by 2.5 dB or more over the same days,
  the cut is **confirmed by radar**. When clouds hid the cut, a radar drop of 3.5 dB or more on its
  own counts too.
- **Regrowing:** the latest clear photo shows NDVI back above 0.5.
- **Partly cut?:** the radar fell by 1.5 to 3.5 dB with no clear cut in the photos. Part of the
  field may have been cut, or the cane lodged.
- **Crop health** compares each standing field with all the other standing fields on the same
  clear dates. It also flags cut fields that are regrowing much more slowly than fields cut in the
  same month.
""")
