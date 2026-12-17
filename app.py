"""
Lumora — Mahonda Sugarcane Estate Monitor
Plain-language satellite monitoring of the hand-drawn estate fields around the
Mahonda Sugar Mill, Zanzibar. Field count and area are read from the data.
"""

import json
import os
from datetime import datetime

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from branca.colormap import LinearColormap
from plotly.subplots import make_subplots
import streamlit as st
from streamlit_folium import st_folium

from sugarcane_rules import AGREE_DB, CHANGED_DB, NDVI_FELL, SHARP_DB, field_status

# ---------------------------------------------------------------- Configuration
D = "data/processed/dashboard"
COMPARISON_CSV = "data/processed/fields_ndvi_hv_comparison.csv"
SCOUT_LOG_CSV = f"{D}/field_scout_logs.csv"

# Status colours. Amber is #fbb315 (not a darker orange) so it stays distinct from
# red for every reader; it needs dark text and always appears with its label.
STATUS_COLOURS = {"Changed sharply": "#dc2626", "Changed": "#fbb315", "No change": "#16a34a"}
# Continuous map views use their own scales so they can't be mistaken for status:
# diverging red-grey-blue for change, one-hue blue for signal strength.
CHANGE_COLOURS = ["#b3261e", "#f4a6a6", "#efefef", "#84b9f3", "#1757ac"]
SIGNAL_COLOURS = ["#b6d5f8", "#338ced", "#0e3d7e"]

# The status rule (thresholds and logic) lives in sugarcane_rules.py, shared with
# the data pipeline in scripts/sugarcane/.
FEW_PHOTOS = 6      # fewer fully clear photos than this: greenness is less certain

st.set_page_config(
    page_title="Mahonda Sugarcane Monitor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------- Styling (Dark & Light Mode Adaptive)
st.markdown("""
<style>
    .metric-card {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-card .title {
        font-size: 0.85rem;
        opacity: 0.8;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .metric-card .value {
        font-size: 1.45rem;
        font-weight: 700;
    }
    .metric-card .sub {
        font-size: 0.75rem;
        opacity: 0.7;
        margin-top: 2px;
    }
    .badge-sharp {
        background-color: #dc2626;
        color: #ffffff !important;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .badge-changed {
        background-color: #fbb315;
        color: #0b0b0b !important;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .badge-steady {
        background-color: #16a34a;
        color: #ffffff !important;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .legend-box {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.9rem;
    }
    .legend-badge {
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 4px;
        color: #fff !important;
        display: inline-block;
        margin-right: 4px;
    }
    .legend-badge.amber {
        color: #0b0b0b !important;  /* Streamlit strips inline colour styles */
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- Data Helpers
def fmt_date(d):
    return pd.Timestamp(d).strftime("%d %b %Y")


def fmt_short(d):
    return pd.Timestamp(d).strftime("%d %b")


def signal_left(db):
    """Plain words for how much radar signal is left after a drop of `db` dB."""
    r = 10 ** (db / 10)
    for v, w in [(3 / 4, "three quarters"), (2 / 3, "two thirds"), (1 / 2, "half"),
                 (1 / 3, "a third"), (1 / 4, "a quarter"), (1 / 5, "a fifth")]:
        if abs(r - v) <= 0.04:
            return f"about {w}"
    return f"about {r:.0%}"


def nice_window(w):
    return str(w).replace("-", "–")


def between(w):
    """'17 Jul–10 Aug' -> 'between 17 Jul and 10 Aug'."""
    return "between " + w.replace("–", " and ")


@st.cache_data
def load_dashboard_data():
    with open(f"{D}/mahonda_blocks_fields.geojson") as f:
        gj = json.load(f)
    hv = pd.read_csv(f"{D}/mahonda_hv_fields.csv", parse_dates=["date"])
    nd = pd.read_csv(f"{D}/mahonda_ndvi_fields.csv", parse_dates=["date"])
    
    cmp = None
    if os.path.exists(COMPARISON_CSV):
        cmp = pd.read_csv(COMPARISON_CSV)
    
    return gj, hv, nd, cmp


def get_field_bounds(gj, field_id):
    feature = next(f for f in gj["features"] if f["properties"]["block_id"] == field_id)
    coords = []

    def extract_pts(c):
        if isinstance(c[0], (int, float)):
            coords.append(c)
        else:
            for item in c:
                extract_pts(item)

    extract_pts(feature["geometry"]["coordinates"])
    lons = [p[0] for p in coords]
    lats = [p[1] for p in coords]
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


# Load core data
need_files = [
    f"{D}/mahonda_blocks_fields.geojson",
    f"{D}/mahonda_hv_fields.csv",
    f"{D}/mahonda_ndvi_fields.csv",
]
if not all(os.path.exists(p) for p in need_files):
    st.error("Dashboard data files missing. Please run `python scripts/sugarcane/build_fields_for_pilot_page.py`.")
    st.stop()

gj, hv, nd, cmp_df = load_dashboard_data()

all_field_ids = sorted(f["properties"]["block_id"] for f in gj["features"])
dates = [pd.Timestamp(d) for d in sorted(hv["date"].unique())]

# Which NASA release each radar date comes from (the pipeline records it per scene)
if "release" in hv:
    _rel = hv.groupby("release")["date"].agg(["min", "max"]).sort_values("min")
    RELEASE_TEXT = ", ".join(f"{rel} ({fmt_short(a)}–{fmt_short(b)})" for rel, (a, b) in _rel.iterrows())
else:
    RELEASE_TEXT = "not recorded"

VIEW_STATUS = "Field status (whole season)"
VIEW_CHANGE = f"Radar change since {fmt_short(dates[0])}, on the chosen date"
VIEW_SIGNAL = "Radar signal on the chosen date"

# ---------------------------------------------------------------- Field Status (rule at the top of the file)
ICONS = {"Changed sharply": "🔴", "Changed": "🟠", "No change": "🟢"}
BADGES = {"Changed sharply": "badge-sharp", "Changed": "badge-changed", "No change": "badge-steady"}

field_meta = {}
for f in gj["features"]:
    bid = f["properties"]["block_id"]
    ha = f["properties"]["area_ha"]
    row = cmp_df[cmp_df["field_id"] == bid] if cmp_df is not None else []
    has_data = len(row) > 0

    if has_data:
        r = row.iloc[0]
        real, drop_db, corr = bool(r["real_drop"]), float(r["hv_drop_db"]), float(r["corr"])
        window, ndvi_window = nice_window(r["hv_window"]), nice_window(r["ndvi_window"])
        ndvi_drop, n_clear = float(r["ndvi_drop"]), int(r["n_clear"])
    else:
        real, drop_db, corr, window, ndvi_window, ndvi_drop, n_clear = False, 0.0, 0.0, "", "", 0.0, 0

    category = field_status(drop_db, real)
    greenness_fell = ndvi_drop <= NDVI_FELL
    if not has_data:
        note = " · not enough data"
    elif category == "No change" and greenness_fell:
        note = " · greenness fell"
    else:
        note = ""

    field_meta[bid] = {
        "label": f"{ICONS[category]} Field {bid} ({ha:.1f} ha) — {category}{note}",
        "status": f"{category}{note}",
        "category": category,
        "badge_class": BADGES[category],
        "icon": ICONS[category],
        "ha": ha,
        "has_data": has_data,
        "real_drop": real,
        "drop_db": drop_db,
        "corr": corr,
        "window": window,
        "ndvi_drop": ndvi_drop,
        "ndvi_window": ndvi_window,
        "n_clear": n_clear,
        "greenness_fell": greenness_fell,
    }

# Inject display properties directly into GeoJSON for folium popup/tooltip
for f in gj["features"]:
    bid = f["properties"]["block_id"]
    f["properties"]["Field"] = f"Field {bid}"
    f["properties"]["Size"] = f"{f['properties']['area_ha']:.1f} ha"
    f["properties"]["Status"] = field_meta[bid]["status"]

# ---------------------------------------------------------------- Session State
ss = st.session_state
ss.setdefault("selected_field", 59)  # Field 59: a clear drop seen by both radar and photos
ss.setdefault("last_click", None)

# ---------------------------------------------------------------- Header
total_ha = sum(f["properties"]["area_ha"] for f in gj["features"])
last_radar = dates[-1]
last_photo = pd.Timestamp(nd["date"].max())
first_seen = min(dates[0], pd.Timestamp(nd["date"].min()))

st.title("🌾 Mahonda Sugarcane Monitor")
st.page_link("pages/2_Alerts.py", label="Alerts: places to check for sand digging, unplanned cutting and grazing", icon="🚩")
st.page_link("pages/3_Harvest_tracker.py", label="Harvest tracker: which fields were cut and when, and crop health", icon="🌾")
st.caption(
    f"Monitoring {len(all_field_ids)} hand-drawn estate fields ({total_ha:.0f} hectares) around the Mahonda Sugar Mill. "
    "Combines regular satellite photos (greenness) with cloud-penetrating radar."
)

# Top KPI row (Three-state distribution)
c_kpi1, c_kpi2, c_kpi3, c_kpi4 = st.columns(4)
sharp_count = sum(1 for v in field_meta.values() if v["category"] == "Changed sharply")
changed_count = sum(1 for v in field_meta.values() if v["category"] == "Changed")
steady_count = sum(1 for v in field_meta.values() if v["category"] == "No change")
steady_fell = sum(1 for v in field_meta.values() if v["category"] == "No change" and v["greenness_fell"])
sharp_agree = sum(1 for v in field_meta.values() if v["category"] == "Changed sharply" and v["real_drop"])

with c_kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">Fields Monitored</div>
        <div class="value">{len(all_field_ids)} Fields</div>
        <div class="sub">{total_ha:.0f} hectares in total</div>
    </div>
    """, unsafe_allow_html=True)

with c_kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">🔴 Changed sharply</div>
        <div class="value">{sharp_count} Fields</div>
        <div class="sub">Big drop: likely harvest or clearing</div>
    </div>
    """, unsafe_allow_html=True)

with c_kpi3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">🟠 Changed</div>
        <div class="value">{changed_count} Fields</div>
        <div class="sub">Moderate drop: worth a check</div>
    </div>
    """, unsafe_allow_html=True)

with c_kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">🟢 No change</div>
        <div class="value">{steady_count} Fields</div>
        <div class="sub">No big radar drop · {steady_fell} lost greenness</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------- Quick Jump Bar
# Four clear drops seen by both satellites, one moderate drop, and two large
# fields with no big drop in radar or photos (and 10+ clear photos each).
# Labels come from the data, so they can't drift from what the field shows.
EXAMPLE_FIELDS = [59, 68, 60, 67, 12, 34, 45]


def example_detail(bid):
    m = field_meta[bid]
    if m["category"] != "No change":
        return f"drop {m['window']}"
    return "greenness fell" if m["greenness_fell"] else "steady"


st.markdown("##### ⚡ Quick Jump: Example Fields to Review")
examples = [b for b in EXAMPLE_FIELDS if b in field_meta]
# Buttons hold only the field number (longer labels get cut off); the details
# go in one line underneath, grouped so repeated drop dates are shown once.
for col, bid in zip(st.columns(len(examples)), examples):
    with col:
        if st.button(f"{field_meta[bid]['icon']} Field {bid}", key=f"jump_{bid}",
                     help=example_detail(bid), width="stretch"):
            ss.selected_field = bid
            st.rerun()
groups = {}
for bid in examples:
    groups.setdefault((field_meta[bid]["icon"], example_detail(bid)), []).append(str(bid))
st.caption(" · ".join(f"{icon} {', '.join(ids)}: {detail}" for (icon, detail), ids in groups.items()))

# ---------------------------------------------------------------- Plain Language Settings
with st.expander("⚙️ Observation Date & Map View", expanded=False):
    s_col1, s_col2 = st.columns([2, 1])
    
    with s_col1:
        selected_date = st.select_slider(
            "📅 Satellite Observation Date",
            options=dates,
            value=dates[-1],
            format_func=lambda d: f"{d:%d %b %Y}" + (" (latest radar pass)" if d == dates[-1] else ""),
            help="Satellites pass over Mahonda about every 12 days."
        )
    
    with s_col2:
        view_metric = st.radio(
            "What should the map colours show?",
            [VIEW_STATUS, VIEW_CHANGE, VIEW_SIGNAL],
            index=0,
            help="Field status uses the whole season. The two radar views use the date chosen on the left.",
        )

# Both radar passes averaged per date
h_data = hv.groupby(["block_id", "date"], as_index=False)["hv_db"].mean()
piv_hv = h_data.pivot(index="block_id", columns="date", values="hv_db")

# ---------------------------------------------------------------- Map colours
map_vals, cmap = {}, None
if view_metric == VIEW_CHANGE:
    map_vals = (piv_hv[selected_date] - piv_hv[dates[0]]).to_dict()
    cmap = LinearColormap(CHANGE_COLOURS, index=[-6, -3, 0, 3, 6], vmin=-6, vmax=6)
elif view_metric == VIEW_SIGNAL:
    map_vals = piv_hv[selected_date].to_dict()
    cmap = LinearColormap(SIGNAL_COLOURS, vmin=-20, vmax=-12)


def style_feature(feat):
    bid = feat["properties"]["block_id"]
    is_selected = (bid == ss.selected_field)
    if cmap is None:
        fill = STATUS_COLOURS[field_meta[bid]["category"]]
    else:
        val = map_vals.get(bid)
        fill = cmap(val) if pd.notna(val) else "#9ca3af"

    return {
        "fillColor": fill,
        "color": "#ffffff" if is_selected else "#1f2937",  # white: yellow would read as amber
        "weight": 4 if is_selected else 1.0,
        "fillOpacity": 0.85 if is_selected else 0.65,
    }


# ---------------------------------------------------------------- Main Layout
col_map, col_info = st.columns([3, 2])

# Left Column: Map
with col_map:
    field_options = [f["properties"]["block_id"] for f in gj["features"]]
    
    c_sel1, c_sel2 = st.columns([3, 1])
    with c_sel1:
        current_idx = field_options.index(ss.selected_field) if ss.selected_field in field_options else 0
        new_field = st.selectbox(
            "Select Field (or click directly on the map)",
            options=field_options,
            index=current_idx,
            format_func=lambda bid: field_meta[bid]["label"],
        )
        if new_field != ss.selected_field:
            ss.selected_field = new_field
            st.rerun()
            
    with c_sel2:
        auto_zoom = st.toggle("Zoom to field", value=False, help="Zoom into the chosen field boundary.")

    # Folium Map
    m = folium.Map(tiles=None, control_scale=True, max_zoom=19)
    
    # Satellite Photo default
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics",
        name="Satellite Photo",
        max_zoom=19,
    ).add_to(m)
    folium.TileLayer("CartoDB positron", name="Street Map", show=False).add_to(m)

    # Hand-drawn Fields Layer with Popup Dialog & Tooltip
    geo_layer = folium.GeoJson(
        gj,
        style_function=style_feature,
        name="Fields",
        tooltip=folium.GeoJsonTooltip(
            fields=["Field", "Size", "Status"],
            aliases=["", "", "State:"],
            style="background-color: #1f2937; color: #ffffff; font-family: sans-serif; font-size: 13px; padding: 6px; border-radius: 4px;",
        ),
        popup=folium.GeoJsonPopup(
            fields=["Field", "Size", "Status"],
            aliases=["Selected:", "Area:", "Status:"],
            style="font-family: sans-serif; font-size: 14px; min-width: 140px;",
        ),
    )
    geo_layer.add_to(m)
    folium.LayerControl(position="topright").add_to(m)

    # Fit bounds
    if auto_zoom:
        m.fit_bounds(get_field_bounds(gj, ss.selected_field))
    else:
        m.fit_bounds(geo_layer.get_bounds())

    map_output = st_folium(
        m,
        height=580,
        use_container_width=True,  # st_folium's own option, not the deprecated Streamlit one
        key="mahonda_estate_map",
        returned_objects=["last_active_drawing"],
    ) or {}

    # Map legend: one per view, so a colour never means two things
    if view_metric == VIEW_STATUS:
        st.markdown(f"""
        <div class="legend-box">
            <strong>Field status (whole season):</strong> &nbsp;
            <span class="legend-badge" style="background:{STATUS_COLOURS['Changed sharply']};">🔴 Changed sharply</span> big drop &nbsp; | &nbsp;
            <span class="legend-badge amber" style="background:{STATUS_COLOURS['Changed']};">🟠 Changed</span> moderate drop &nbsp; | &nbsp;
            <span class="legend-badge" style="background:{STATUS_COLOURS['No change']};">🟢 No change</span> no big drop
        </div>
        """, unsafe_allow_html=True)
    else:
        if view_metric == VIEW_CHANGE:
            title = f"Radar signal on {fmt_date(selected_date)} compared with {fmt_short(dates[0])}"
            ends = ["Much weaker", "About the same", "Stronger"]
            colours = CHANGE_COLOURS
        else:
            title = f"Radar signal on {fmt_date(selected_date)}"
            ends = ["Weaker (usually bare or cut ground)", "", "Stronger (usually more standing plants)"]
            colours = SIGNAL_COLOURS
        st.markdown(f"""
        <div class="legend-box">
            <strong>{title}</strong>
            <div style="height:12px; border-radius:4px; margin:6px 0 2px;
                        background:linear-gradient(to right, {', '.join(colours)});"></div>
            <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
                <span>{ends[0]}</span><span>{ends[1]}</span><span>{ends[2]}</span>
            </div>
            <div style="font-size:0.8rem; opacity:0.75; margin-top:4px;">
                These colours compare radar readings only. They are not the field status.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Handle map clicks
    clicked_drawing = map_output.get("last_active_drawing") or {}
    clicked_bid = (clicked_drawing.get("properties") or {}).get("block_id")
    if clicked_bid is not None and clicked_bid != ss.selected_field:
        ss.selected_field = clicked_bid
        st.rerun()

# Right Column: Plain Language Field Card
with col_info:
    active_field = ss.selected_field
    field_props = next(f["properties"] for f in gj["features"] if f["properties"]["block_id"] == active_field)
    meta = field_meta[active_field]
    area_ha = field_props["area_ha"]
    pitches = round(area_ha * 1.4)
    
    st.markdown(f"### Field {active_field}")
    st.markdown(
        f"**Size:** `{area_ha:.1f} hectares` (about `{pitches} football pitches`) &nbsp;·&nbsp; "
        f"<span class='{meta['badge_class']}'>{meta['category']}</span>",
        unsafe_allow_html=True
    )

    s_hv = hv[hv["block_id"] == active_field].groupby("date")["hv_db"].mean().sort_index()
    s_nd = nd[nd["block_id"] == active_field].sort_values("date")

    # Plain English Narrative Callout
    st.markdown("#### 📋 Field Summary")
    
    radar_line = (f"- **Radar:** the signal fell to {signal_left(meta['drop_db'])} of its earlier "
                  f"strength {between(meta['window'])}.\n")
    photo_fell = (f"- **Satellite photos:** greenness fell by {-meta['ndvi_drop']:.2f} (on a 0–1 scale) "
                  f"{between(meta['ndvi_window'])}.\n")
    unconfirmed = "- **Not yet confirmed by the estate.** A note from the field below helps confirm it."

    if not meta["has_data"]:
        st.info("**Not enough data**\n\nThere are too few readings for this field to judge any change.")
    elif meta["category"] == "Changed sharply":
        st.error(
            "**Big drop: likely harvest or clearing**\n\n"
            + radar_line
            + (photo_fell + "- Two separate satellites agree, so a real change on the ground is likely.\n"
               if meta["real_drop"] else
               "- **Satellite photos:** no matching drop in greenness, so only the radar saw this.\n")
            + unconfirmed
        )
    elif meta["category"] == "Changed":
        st.warning(
            "**Moderate drop: worth a check**\n\n"
            + radar_line
            + (photo_fell if meta["greenness_fell"] else "- **Satellite photos:** no clear drop in greenness.\n")
            + "- **What it could be:** partial cutting, thinning, or normal changes such as wetter or "
              "drier soil. Check on the ground before drawing conclusions."
        )
    elif meta["greenness_fell"]:
        st.info(
            "**No big radar drop, but greenness fell**\n\n"
            "- **Radar:** the signal never fell by much between two passes.\n"
            + photo_fell
            + "- The two satellites disagree here, so this field is worth a look on the ground."
        )
    else:
        st.success(
            "**No big drop**\n\n"
            "- **Radar:** the signal never fell by much between two passes.\n"
            "- **Satellite photos:** no big drop in greenness either."
        )
    if meta["has_data"] and meta["n_clear"] < FEW_PHOTOS:
        st.caption(f"⚠️ Only {meta['n_clear']} fully clear satellite photos of this field (clouds), "
                   "so the greenness reading is less certain.")

    # Collapsed box for technical specialists
    with st.expander("🔍 Details for specialists (dB, raw indices, sensors)"):
        st.markdown(f"""
- **Radar:** NISAR L-band GCOV, HV polarisation, 10 m, UTM 37S. Field median inside a 20 m inner buffer; ascending and descending passes averaged per date.
- **NASA radar release:** {RELEASE_TEXT}.
- **Optical:** Sentinel-2 Level-2A, SCL cloud mask, NDVI field median. Drops use photos that are at least 95% clear.
- **Biggest radar drop between consecutive dates:** `{meta['drop_db']:.1f} dB` ({meta['window']}).
- **Biggest NDVI drop between consecutive clear photos:** `{meta['ndvi_drop']:.2f}` ({meta['ndvi_window']}; {meta['n_clear']} clear photos).
- **Radar–NDVI correlation over the season (r):** `{meta['corr']:.2f}`.
- **Status rule:** red if the radar drop is ≤ {SHARP_DB} dB, or ≤ {AGREE_DB} dB together with an NDVI drop of at least {-NDVI_FELL:.2f}; amber if ≤ {CHANGED_DB} dB; green otherwise.
- **False-alarm rate for these statuses:** not measured yet; that needs ground records from the estate. The spot test in `false_alarm_test.py` (3 dB: 7.6% of 30 m spots flagged; 4 dB on both passes: about 0.5% of 50 m spots) compares small spots with the rest of their field and does not apply to whole-field status.
""")

    st.markdown("---")
    
    # Ground Scout Logger
    st.markdown("#### 📝 Field Inspection Log")
    with st.form(f"scout_form_{active_field}"):
        scout_type = st.selectbox(
            "What did you observe on the ground?",
            [
                "Confirmed cane harvest",
                "Normal standing mature cane",
                "Young cane / ratoon sprouting",
                "Cattle grazing damage",
                "Sand digging / pit",
                "Fallow / bare ground",
                "Other / not sure",
            ]
        )
        scout_notes = st.text_input("Notes from the field", placeholder="e.g. Eastern section harvested; rest still standing")
        submit_log = st.form_submit_button("Save Inspection Note", width="stretch")
        st.caption("On the online version, saved notes are kept only until the app restarts. "
                   "Download them (button below) after each field visit.")

        if submit_log:
            new_log = pd.DataFrame([{
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "field_id": active_field,
                "area_ha": area_ha,
                "observation": scout_type,
                "notes": scout_notes,
                "satellite_date": fmt_short(selected_date),
            }])
            os.makedirs(D, exist_ok=True)
            new_log.to_csv(SCOUT_LOG_CSV, mode="a", header=not os.path.exists(SCOUT_LOG_CSV), index=False)
            st.success(f"Inspection note saved for Field {active_field}!")

    if os.path.exists(SCOUT_LOG_CSV):
        logs_df = pd.read_csv(SCOUT_LOG_CSV)
        this_field_logs = logs_df[logs_df["field_id"] == active_field]
        if len(this_field_logs):
            st.caption(f"Saved notes for Field {active_field} ({len(this_field_logs)} recorded):")
            st.dataframe(this_field_logs[["timestamp", "observation", "notes"]].tail(3), width="stretch")
            
            csv_data = logs_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Field Inspection Report (CSV)",
                data=csv_data,
                file_name="mahonda_field_inspection_report.csv",
                mime="text/csv",
                width="stretch"
            )

# ---------------------------------------------------------------- Plain Dual Charts
st.markdown("---")
st.subheader(f"📊 Field {active_field}: Greenness and Radar Signal Over Time "
             f"({first_seen:%B} – {max(last_radar, last_photo):%B %Y})")
st.caption(
    "How the field changed across the season. "
    "When both lines drop together, the field was most likely cut or cleared."
)

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
    subplot_titles=(
        "🌿 How green the field is (from satellite photos)",
        "📡 Radar signal (stronger usually means more standing plants; sees through clouds)"
    )
)

# Plot 1: How green the field is (0 to 1)
fig.add_trace(
    go.Scatter(
        x=s_nd["date"],
        y=s_nd["ndvi"],
        mode="lines+markers",
        name="Greenness",
        line=dict(color="#16a34a", width=3.5),
        marker=dict(size=8, color="#15803d"),
        hovertemplate="Date: %{x|%d %b %Y}<br>Greenness: %{y:.2f}<extra></extra>",
    ),
    row=1, col=1
)

fig.add_hrect(
    y0=0.6, y1=1.0, fillcolor="#16a34a", opacity=0.08, line_width=0,
    annotation_text="Thick green plants", annotation_position="top left",
    row=1, col=1
)
fig.add_hrect(
    y0=0.0, y1=0.25, fillcolor="#6b7280", opacity=0.08, line_width=0,
    annotation_text="Mostly bare ground", annotation_position="bottom left",
    row=1, col=1
)

# Plot 2: Radar signal (both passes averaged)
fig.add_trace(
    go.Scatter(
        x=s_hv.index,
        y=s_hv.values,
        mode="lines+markers",
        name="Radar signal",
        line=dict(color="#2563eb", width=3.5),
        marker=dict(size=8, color="#1d4ed8"),
        hovertemplate="Date: %{x|%d %b %Y}<br>Radar signal: %{y:.1f} dB<extra></extra>",
    ),
    row=2, col=1
)

fig.add_hrect(
    y0=-14.0, y1=-10.0, fillcolor="#2563eb", opacity=0.08, line_width=0,
    annotation_text="Strong signal: usually standing cane", annotation_position="top left",
    row=2, col=1
)
fig.add_hrect(
    y0=-22.0, y1=-18.0, fillcolor="#6b7280", opacity=0.08, line_width=0,
    annotation_text="Weak signal: usually bare or cut ground", annotation_position="bottom left",
    row=2, col=1
)

# Vertical marker for selected date
for r in (1, 2):
    fig.add_vline(
        x=selected_date.timestamp() * 1000,
        line_dash="dash",
        line_color="#9ca3af",
        line_width=2,
        annotation_text="Chosen date" if r == 1 else "",
        annotation_position="top right",
        row=r, col=1
    )

fig.update_yaxes(range=[0, 1.0], title_text="Greenness (0 to 1)", row=1, col=1)
fig.update_yaxes(
    range=[-22, -10],
    title_text="Radar signal",
    tickvals=[-21, -11],
    ticktext=["Weaker", "Stronger"],
    row=2, col=1
)
fig.update_xaxes(tickformat="%d %b", showticklabels=True)
fig.update_layout(
    height=600,
    hovermode="x unified",
    showlegend=False,  # one line per panel; the panel titles name them
    margin=dict(l=10, r=10, t=60, b=10),
)

st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Plain Language Guide Drawer
agree_text = (f"In all {sharp_count} of these fields" if sharp_agree == sharp_count
              else f"In {sharp_agree} of these {sharp_count} fields")
gaps = pd.Series(dates).diff().dt.days
long_gap = (f", except one {int(gaps.max())}-day gap from {fmt_short(dates[int(gaps.idxmax()) - 1])} "
            f"to {fmt_short(dates[int(gaps.idxmax())])}") if gaps.max() > 12 else ""

with st.expander("📖 What do these words mean? (Plain language guide)"):
    st.markdown(f"""
- **Field:** one of the {len(all_field_ids)} fields traced by hand over satellite photos of the Mahonda estate. They cover part of the estate, not all of it.
- **Hectare:** a unit of land area (10,000 m²), equal to roughly 1.4 football pitches.
- **How green the field is:** worked out from satellite photos (Sentinel-2) on a scale from 0 to 1. Around 0.6 or higher usually means thick green leaves; around 0.2 or lower usually means bare ground or dry soil. Clouds block these photos, so some weeks have no points.
- **Radar signal:** a radar satellite (NISAR) sends pulses down and measures how much bounces back. More standing stalks and leaves usually give a stronger signal, but wet soil and rain can change it too. Radar sees through clouds, so there is a reading on every pass: about every 12 days{long_gap}.
- **🔴 Changed sharply:** between two passes, the radar signal fell to about half or less of its earlier strength. {agree_text} the satellite photos also lost greenness. This usually means harvest or clearing.
- **🟠 Changed:** a smaller radar drop (the signal fell to between about 45% and 70% of its earlier strength). It could be partial cutting, thinning, or normal changes such as soil moisture, so check on the ground before drawing conclusions.
- **🟢 No change:** no big radar drop between any two passes. Fields marked "greenness fell" lost greenness in the photos anyway and are worth a look.
- **How reliable are these colours?** They have not yet been checked against records from the estate, so no error rate can be given yet. Notes saved in the Field Inspection Log help with that.
""")
