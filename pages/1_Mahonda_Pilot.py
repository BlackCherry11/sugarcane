import glob
import json
import os
import re
from datetime import datetime

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
import streamlit as st
from branca.colormap import LinearColormap
from folium.plugins import Draw
from plotly.subplots import make_subplots
from pyproj import Transformer
from rasterio.transform import rowcol
from streamlit_folium import st_folium

D = "data/processed/dashboard"
BLOCKS_TIF = "data/processed/nisar_mahonda_fields.tif"
SCENES = "data/processed/nisar_mahonda/*.tif"
SAVE = f"{D}/marked_spots.csv"
MIN_PIXELS = 9  # 3 x 3 radar pixels = 30 x 30 m

st.set_page_config(page_title="Mahonda fields", layout="wide",
                   initial_sidebar_state="collapsed")


# ---------------------------------------------------------------- helpers
def fmt(d):
    return pd.Timestamp(d).strftime("%d %b")


def med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


@st.cache_data
def load():
    with open(f"{D}/mahonda_blocks_fields.geojson") as f:
        gj = json.load(f)
    hv = pd.read_csv(f"{D}/mahonda_hv_fields.csv", parse_dates=["date"])
    nd = pd.read_csv(f"{D}/mahonda_ndvi_fields.csv", parse_dates=["date"])
    return gj, hv, nd


@st.cache_resource
def load_stack():
    """All 20 radar pictures as arrays, for spot-level maths."""
    with rasterio.open(BLOCKS_TIF) as src:
        blocks = src.read(1).astype("int32")
        tf, crs = src.transform, src.crs
    recs = []
    for f in sorted(glob.glob(SCENES)):
        base = os.path.basename(f)
        m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", base)
        date = pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
        p = base.replace(".tif", "").split("_")[2]
        with rasterio.open(f) as src:
            arr = src.read(2).astype("float32")
        arr[~np.isfinite(arr)] = np.nan
        recs.append((date, p, arr))
    dates = sorted({r[0] for r in recs})
    A = np.full((len(dates), *blocks.shape), np.nan, "float32")
    Dd = np.full((len(dates), *blocks.shape), np.nan, "float32")
    for date, p, arr in recs:
        (A if p == "A" else Dd)[dates.index(date)] = arr
    return blocks, tf, crs, dates, A, Dd


def feat_bounds(gj, bid):
    f = next(f for f in gj["features"] if f["properties"]["block_id"] == bid)
    pts = []

    def walk(c):
        if isinstance(c[0], (int, float)):
            pts.append(c)
        else:
            for x in c:
                walk(x)

    walk(f["geometry"]["coordinates"])
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [[min(ys), min(xs)], [max(ys), max(xs)]]


def rect_mask(bounds, blocks, tf, crs):
    w, s, e, n = bounds
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    pts = [to_utm(x, y) for x, y in [(w, s), (w, n), (e, s), (e, n)]]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ra, ca = rowcol(tf, min(xs), max(ys))
    rb, cb = rowcol(tf, max(xs), min(ys))
    H, W = blocks.shape
    r0, r1 = max(min(int(ra), int(rb)), 0), min(max(int(ra), int(rb)), H - 1)
    c0, c1 = max(min(int(ca), int(cb)), 0), min(max(int(ca), int(cb)), W - 1)
    m = np.zeros(blocks.shape, bool)
    if r0 <= r1 and c0 <= c1:
        m[r0:r1 + 1, c0:c1 + 1] = True
    return m


def hv_series(mask, A, Dd, dates):
    rows = [(d, med(A[i][mask]), med(Dd[i][mask])) for i, d in enumerate(dates)]
    df = pd.DataFrame(rows, columns=["date", "A", "D"]).set_index("date")
    df["both"] = df[["A", "D"]].mean(axis=1)
    return df


def radar_story(s):
    s = s.dropna()
    if len(s) < 3:
        return "unknown", "Not enough satellite pictures to say anything about this field."
    d = s.diff().dropna()
    drop = -float(d.min())
    end = d.idxmin()
    start = s.index[s.index.get_loc(end) - 1]
    if drop >= 3:
        return "big", (
            f"Between {fmt(start)} and {fmt(end)} the radar plant signal fell by {drop:.1f} dB "
            "(3 dB means the signal was cut in half). That is a big, sudden drop. It usually "
            "means the crop was cut or the field was cleared, but only the factory's own "
            "records can confirm that.")
    if drop >= 1.5:
        return "some", (
            f"The radar plant signal fell by up to {drop:.1f} dB between {fmt(start)} and "
            f"{fmt(end)}. That is a moderate change, not a sudden one.")
    return "steady", ("The radar plant signal stayed fairly steady, with no sudden change "
                      "during the period covered.")


def spot_story(gap):
    g = gap.dropna()
    if len(g) < 2:
        return "Not enough data to compare this spot with the rest of its field."
    now, first = g.iloc[-1], g.iloc[0]
    word = lambda v: "lower" if v < 0 else "higher"
    text = (f"On {fmt(g.index[-1])} the spot's plant signal is **{abs(now):.1f} dB "
            f"{word(now)}** than the rest of the field (on {fmt(g.index[0])} the "
            f"difference was {abs(first):.1f} dB {word(first)}). ")
    flagged = g.abs() >= 3
    if bool((flagged & flagged.shift(1, fill_value=False)).any()):
        text += ("🟠 The spot has differed from the rest of the field by 3 dB or more on at "
                 "least two dates in a row. That fits grazed, dug-up or cleared ground, but "
                 "also fits a different crop age or soil. Worth a visit or a photo.")
    else:
        text += "🟢 No lasting difference from the rest of the field."
    return text


# ---------------------------------------------------------------- page top
st.title("Mahonda fields: what is changing?")
st.warning(
    "**Early test version.** We are assuming these fields are sugarcane (not confirmed). "
    "The radar data come from a first, provisional release. This page shows what changed "
    "and when. It cannot prove what caused a change.")
st.info(
    "**How to use this page:** 1) Open Settings and pick a date. 2) Click a field on the map. "
    "3) Read the summary and graphs on the right and below. "
    "To check a smaller spot inside a field, use the square tool at the top-left of the map "
    "and drag a rectangle over it.")

need = [f"{D}/mahonda_blocks_fields.geojson", f"{D}/mahonda_hv_fields.csv", f"{D}/mahonda_ndvi_fields.csv", BLOCKS_TIF]
if not all(os.path.exists(p) for p in need):
    st.error("Page data missing. From the repo root run: "
             "python scripts/sugarcane/build_dashboard_data.py")
    st.stop()

gj, hv, nd = load()
ids = sorted(f["properties"]["block_id"] for f in gj["features"])
dates = [pd.Timestamp(d) for d in sorted(hv["date"].unique())]

ss = st.session_state
ss.setdefault("block", ids[0])
ss.setdefault("last_click", None)
ss.setdefault("rects", [])
ss.setdefault("map_key", 0)

# ---------------------------------------------------------------- settings
CHANGE = "Change since 23 June"
LEVEL = "Strength on the chosen date"
P = {"Both combined": None, "Morning pass": "A", "Evening pass": "D"}

with st.expander("Settings: which picture to show", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    pass_label = c1.radio(
        "Which satellite pass?", list(P),
        help="The radar satellite flies over twice a day on different paths: a morning pass "
             "going north and an evening pass going south. 'Both combined' averages them "
             "and is the safest choice.")
    metric = c2.radio(
        "What should the map colours show?", [CHANGE, LEVEL],
        help="'Change' shows how much each field's plant signal moved since the first "
             "picture on 23 June. 'Strength' shows the signal itself on the chosen date.")
    date = c3.select_slider(
        "Date of the satellite picture", options=dates, value=dates[-1],
        format_func=lambda d: d.strftime("%d %b %Y"),
        help="The radar satellite takes a picture about every 12 days.")
    picked = c4.selectbox("Field block", ids, index=ids.index(ss.block),
                          help="A field block is a shape the computer drew around an area "
                               "that behaves alike. You can also click one on the map.")
    ss.block = picked
    zoom = st.toggle("Zoom in on the selected field (easier for drawing spots)", value=False)

p = P[pass_label]
col = {None: "both", "A": "A", "D": "D"}[p]
h = (hv.groupby(["block_id", "date"], as_index=False)["hv_db"].mean()
     if p is None else hv[hv["pass"] == p])
piv = h.pivot(index="block_id", columns="date", values="hv_db")

if metric == CHANGE:
    vals = (piv[date] - piv[piv.columns[0]]).to_dict()
    cmap = LinearColormap(["#b2182b", "#f7f7f7", "#2166ac"], index=[-8, 0, 4], vmin=-8, vmax=4)
else:
    vals = piv[date].to_dict()
    cmap = LinearColormap(["#440154", "#21908d", "#fde725"], vmin=-20, vmax=-12)


def style(feat):
    b = feat["properties"]["block_id"]
    v = vals.get(b)
    sel = b == ss.block
    return {"fillColor": cmap(v) if pd.notna(v) else "#888888",
            "color": "#ffffff" if sel else "#333333",
            "weight": 4 if sel else 0.5, "fillOpacity": 0.65}


# ---------------------------------------------------------------- map
m = folium.Map(tiles=None, control_scale=True, max_zoom=19)
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri, Maxar, Earthstar Geographics", name="Satellite photo", max_zoom=19).add_to(m)
folium.TileLayer("CartoDB positron", name="Street map", show=False).add_to(m)
layer = folium.GeoJson(
    gj, style_function=style, name="Field blocks",
    tooltip=folium.GeoJsonTooltip(fields=["block_id", "area_ha"],
                                  aliases=["Field block", "Size (hectares)"]))
layer.add_to(m)
for (w, s_, e, n_) in ss.rects:
    folium.Rectangle([[s_, w], [n_, e]], color="#ff3b30", weight=3, fill=False,
                     dash_array="6").add_to(m)
Draw(export=False, position="topleft",
     draw_options={"rectangle": {"shapeOptions": {"color": "#ff3b30"}}, "polyline": False,
                   "polygon": False, "circle": False, "marker": False, "circlemarker": False},
     edit_options={"edit": False, "remove": False}).add_to(m)
folium.LayerControl().add_to(m)
m.fit_bounds(feat_bounds(gj, ss.block) if zoom else layer.get_bounds())

left, right = st.columns([3, 2])

with left:
    st.caption(f"Showing {date:%d %b %Y} | {pass_label}. Click a field to select it.")
    out = st_folium(m, height=640, use_container_width=True, key=f"map_{ss.map_key}",
                    returned_objects=["last_active_drawing", "all_drawings"]) or {}

    if metric == CHANGE:
        bar = "linear-gradient(to right,#b2182b 0%,#f7f7f7 66.7%,#2166ac 100%)"
        note = ("Red: the radar plant signal dropped (plants cut, cleared or sparser). "
                "Pale: about the same. Blue: the signal rose (more plants).")
    else:
        bar = "linear-gradient(to right,#440154,#21908d,#fde725)"
        note = ("Purple: weak signal (bare ground or few plants). "
                "Yellow: strong signal (lots of plant material).")
    st.markdown(f'<div style="height:12px;border-radius:6px;background:{bar}"></div>',
                unsafe_allow_html=True)
    st.caption(note)

    drawing = out.get("last_active_drawing") or {}
    bid = (drawing.get("properties") or {}).get("block_id")
    if bid is not None and bid != ss.last_click:
        ss.last_click = bid
        if bid != ss.block:
            ss.block = bid
            st.rerun()

    added = False
    for f in out.get("all_drawings") or []:
        g = f.get("geometry") or {}
        if g.get("type") == "Polygon":
            xs = [q[0] for q in g["coordinates"][0]]
            ys = [q[1] for q in g["coordinates"][0]]
            bnd = (round(min(xs), 6), round(min(ys), 6), round(max(xs), 6), round(max(ys), 6))
            if bnd not in ss.rects:
                ss.rects.append(bnd)
                added = True
    if added:
        st.rerun()

# ---------------------------------------------------------------- right panel
with right:
    b = ss.block
    props = next(f["properties"] for f in gj["features"] if f["properties"]["block_id"] == b)
    ha = props["area_ha"]
    st.subheader(f"Field block {b}")
    st.write(f"Size: **{ha} hectares** (about {round(ha * 1.4)} football pitches). "
             f"{int(props['share_in_polygon'] * 100)}% of it lies inside the area we outlined "
             "by hand around the factory's fields.")

    s_hv = (hv[hv["block_id"] == b] if p is None else
            hv[(hv["block_id"] == b) & (hv["pass"] == p)]).groupby("date")["hv_db"].mean().sort_index()
    n = nd[nd["block_id"] == b].sort_values("date")

    level, story = radar_story(s_hv)
    icon = {"big": "🔴", "some": "🟠", "steady": "🟢", "unknown": "⚪"}[level]
    label = {"big": "Big change", "some": "Some change", "steady": "Steady", "unknown": "Not enough data"}[level]
    st.markdown(f"#### {icon} {label}")
    st.write(story)
    if len(n):
        st.write(f"Greenness (from satellite photos) ranged from {n['ndvi'].min():.2f} to "
                 f"{n['ndvi'].max():.2f}. Above 0.6 means thick green plants. Below 0.3 "
                 "means mostly bare ground.")
    st.caption("The 3 dB and 1.5 dB limits used for these labels are rough rules of thumb "
               "for this early version.")

    st.markdown("---")
    st.markdown("#### Check a smaller spot")
    spot_df = rest_df = None
    if not ss.rects:
        st.write("To check a possible grazed patch or sand pit: click the square tool at the "
                 "top-left of the map, then drag a rectangle inside the field. Tick "
                 "'Zoom in on the selected field' in Settings first to make this easier. "
                 "Tip: draw at least 30 × 30 m. Bigger is more reliable, because a single "
                 "radar pixel (10 × 10 m) is noisy.")
    else:
        idx = len(ss.rects) - 1
        if len(ss.rects) > 1:
            idx = st.selectbox("Which marked spot?", list(range(len(ss.rects))), index=idx,
                               format_func=lambda i: f"Spot {i + 1}")
        with st.spinner("Reading the radar pictures (slow only the first time)..."):
            blocks, tf, crs, dts, A, Dd = load_stack()
        bm = blocks == b
        rm = rect_mask(ss.rects[idx], blocks, tf, crs)
        spot_m, rest_m = rm & bm, bm & ~rm
        n_spot = int(spot_m.sum())
        if n_spot == 0:
            st.warning("This rectangle is not inside the selected field. Select the field "
                       "it sits in, or draw it again.")
        elif n_spot < MIN_PIXELS:
            st.warning(f"This spot covers only {n_spot} radar pixel(s). Too small to trust. "
                       "Draw at least 30 × 30 m.")
        else:
            if n_spot < 0.6 * int(rm.sum()):
                st.info("Part of this rectangle lies outside the selected field. Only the "
                        "part inside is used.")
            spot_df = hv_series(spot_m, A, Dd, dts)
            rest_df = hv_series(rest_m, A, Dd, dts)
            st.write(f"Spot size: about {n_spot * 100:,} m² ({n_spot} radar pixels).")
            st.write(spot_story(spot_df[col] - rest_df[col]))
            st.caption("The '3 dB on two dates in a row' test is an early rule of thumb. "
                       "It has not yet been checked against real grazing or mining patches. "
                       "A field block that joins several real fields will also show "
                       "differences that are not problems.")
            with st.form("save_spot"):
                kind = st.selectbox("What do you think this spot is?", [
                    "Illegal grazing", "Sand mining", "Young cane on sandy soil (normal)",
                    "Other / not sure"])
                note_txt = st.text_input("Note (optional)")
                if st.form_submit_button("Save this spot"):
                    w, s_, e, n_ = ss.rects[idx]
                    row = pd.DataFrame([{
                        "saved_at": datetime.now().isoformat(timespec="seconds"),
                        "block_id": b, "kind": kind, "west": w, "south": s_, "east": e,
                        "north": n_, "pixels": n_spot, "note": note_txt}])
                    os.makedirs(D, exist_ok=True)
                    row.to_csv(SAVE, mode="a", header=not os.path.exists(SAVE), index=False)
                    st.success("Saved to data/processed/dashboard/marked_spots.csv")
        if st.button("Clear marked spots"):
            ss.rects = []
            ss.map_key += 1
            st.rerun()

# ---------------------------------------------------------------- big chart
st.markdown("---")
st.subheader(f"Field block {b}: greenness and plant signal over time"
             + (" (with your marked spot)" if spot_df is not None else ""))

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16,
    subplot_titles=("Greenness from satellite photos (higher = greener)"
                    + (" – whole field" if spot_df is not None else ""),
                    "Plant signal from radar (higher = more plant material)"))
fig.add_trace(go.Scatter(
    x=n["date"], y=n["ndvi"], mode="lines+markers", name="Greenness",
    line=dict(color="#2ca02c", width=4), marker=dict(size=9),
    hovertemplate="%{y:.2f}"), row=1, col=1)
fig.add_hrect(y0=0.6, y1=1, fillcolor="green", opacity=0.08, line_width=0,
              annotation_text="Thick green plants", annotation_position="top left",
              row=1, col=1)
fig.add_hrect(y0=0, y1=0.25, fillcolor="grey", opacity=0.12, line_width=0,
              annotation_text="Mostly bare ground", annotation_position="bottom left",
              row=1, col=1)

if spot_df is None:
    fig.add_trace(go.Scatter(
        x=s_hv.index, y=s_hv.values, mode="lines+markers",
        name=f"Radar plant signal ({pass_label.lower()})",
        line=dict(color="#1f77b4", width=4), marker=dict(size=9),
        hovertemplate="%{y:.1f} dB"), row=2, col=1)
else:
    fig.add_trace(go.Scatter(
        x=rest_df.index, y=rest_df[col], mode="lines+markers",
        name="Rest of the field", line=dict(color="#1f77b4", width=4),
        marker=dict(size=9), hovertemplate="%{y:.1f} dB"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=spot_df.index, y=spot_df[col], mode="lines+markers",
        name="Your marked spot", line=dict(color="#ff7f0e", width=5),
        marker=dict(size=10), hovertemplate="%{y:.1f} dB"), row=2, col=1)

for r in (1, 2):
    fig.add_vline(x=date.timestamp() * 1000, line_dash="dot", line_color="grey",
                  row=r, col=1)
fig.update_yaxes(range=[0, 1], title_text="Greenness (0 to 1)", row=1, col=1)
fig.update_yaxes(range=[-22, -10], title_text="Signal (dB)", row=2, col=1)
fig.update_xaxes(tickformat="%d %b", showticklabels=True)
fig.update_annotations(font_size=17)
fig.update_layout(height=760, hovermode="x unified", font=dict(size=15),
                  legend=dict(orientation="h", y=1.1, x=0, font_size=16),
                  margin=dict(l=10, r=10, t=100, b=10))
st.plotly_chart(fig, use_container_width=True)
st.caption("The dotted line marks the date chosen in Settings. Both graphs use fixed "
           "scales, so a small wobble looks small and a real drop looks large. "
           "A fall in greenness and radar fits a harvest, but also ploughing, clearing or "
           "a short-season crop. Only the factory's records can say which.")

with st.expander("What do these words mean?"):
    st.markdown("""
- **Field block:** a shape the computer drew around an area that behaves alike. These are not official field boundaries, and one block can contain several real fields.
- **Hectare:** a unit of land area, 10,000 m². One hectare is a bit under 1.5 football pitches.
- **Greenness:** a score from 0 to 1 worked out from ordinary satellite photos. Near 0.6 or more means thick green plants. Near 0.2 means bare ground. Clouds block the photos, so some weeks have no point.
- **Radar plant signal:** a second satellite sends radar pulses down and measures what bounces back. Leaves and stems send back more, so a stronger signal means more plant material. Radar works through clouds and at night.
- **dB (decibels):** the unit for radar strength. Numbers are negative, and higher (closer to zero) means stronger, so −12 is stronger than −18. A drop of 3 dB means the signal was cut in half.
- **Morning pass and evening pass:** the radar satellite passes twice a day on different paths and sees the ground from slightly different angles. Their numbers differ a little. Combining them is the safest default.
- **Marked spot:** a rectangle you draw yourself. The page compares it with the rest of the same field.
- **Radar pixel:** the smallest square the radar picture is made of, about 10 × 10 m on the ground. One pixel on its own is noisy, so spots work best at 3 × 3 pixels (30 × 30 m) or bigger.
- **Provisional data:** the radar agencies call this a first, draft release. Numbers could be corrected later.
""")