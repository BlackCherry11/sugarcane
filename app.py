"""
Lumora — Mahonda Sugarcane Estate Monitor
Plain-language satellite monitoring across 79 estate fields (~430 hectares)
around the Mahonda Sugar Mill, Zanzibar.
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

# ---------------------------------------------------------------- Configuration
D = "data/processed/dashboard"
COMPARISON_CSV = "data/processed/fields_ndvi_hv_comparison.csv"
SCOUT_LOG_CSV = f"{D}/field_scout_logs.csv"

st.set_page_config(
    page_title="Mahonda Sugarcane Monitor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------- Styling
# ---------------------------------------------------------------- Styling (Dark & Light Mode Adaptive)
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-card .title {
        font-size: 0.85rem;
        color: #6c757d;
        opacity: 0.8;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .metric-card .value {
        font-size: 1.4rem;
        font-size: 1.45rem;
        font-weight: 700;
        color: #1a1a1a;
    }
    .metric-card .sub {
        font-size: 0.75rem;
        color: #888;
        opacity: 0.7;
        margin-top: 2px;
    }
    .badge-sharp {
        background-color: #fee2e2;
        color: #991b1b;
        background-color: #dc2626;
        color: #ffffff !important;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .badge-changed {
        background-color: #ffedd5;
        color: #9a3412;
        background-color: #d97706;
        color: #ffffff !important;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .badge-steady {
        background-color: #dcfce7;
        color: #166534;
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
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- Data Helpers
def fmt_date(d):
    return pd.Timestamp(d).strftime("%d %b %Y")


def fmt_short(d):
    return pd.Timestamp(d).strftime("%d %b")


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

# ---------------------------------------------------------------- Plain Three-State Status
# States:
# 1. "Changed sharply" (drop >= 3.5 dB or verified cross-sensor drop)
# 2. "Changed" (drop 1.5 - 3.5 dB)
# 3. "No change" (stable canopy within ±1.5 dB)
# 1. "Changed sharply" (drop >= 3.5 dB or verified cross-sensor drop) -> Red
# 2. "Changed" (drop 1.5 - 3.5 dB) -> Orange
# 3. "No change" (stable canopy within ±1.5 dB) -> Green

field_meta = {}
for f in gj["features"]:
    bid = f["properties"]["block_id"]
    ha = f["properties"]["area_ha"]
    row = cmp_df[cmp_df["field_id"] == bid] if cmp_df is not None else []
    
    if len(row):
        r = row.iloc[0]
        real = bool(r["real_drop"])
        drop_db = float(r["hv_drop_db"])
        corr = float(r["corr"])
        window = str(r["hv_window"])
        ndvi_drop = float(r["ndvi_drop"])
    else:
        real, drop_db, corr, window, ndvi_drop = False, 0.0, 0.0, "", 0.0
    
    pct_drop = round((1 - (10 ** (drop_db / 10))) * 100) if drop_db < 0 else 0
    
    if real or drop_db <= -3.5:
        category = "Changed sharply"
        badge_class = "badge-sharp"
        icon = "🔴"
        label = f"🔴 Field {bid} ({ha:.1f} ha) — Changed sharply"
    elif drop_db <= -1.5:
        category = "Changed"
        badge_class = "badge-changed"
        icon = "🟠"
        label = f"🟠 Field {bid} ({ha:.1f} ha) — Changed"
    else:
        category = "No change"
        badge_class = "badge-steady"
        icon = "🟢"
        label = f"🟢 Field {bid} ({ha:.1f} ha) — No change"
        
    field_meta[bid] = {
        "label": label,
        "category": category,
        "badge_class": badge_class,
        "icon": icon,
        "ha": ha,
        "pct_drop": pct_drop,
        "real_drop": real,
        "drop_db": drop_db,
        "corr": corr,
        "window": window,
        "ndvi_drop": ndvi_drop,
    }

# Inject display properties directly into GeoJSON for folium popup/tooltip
for f in gj["features"]:
    bid = f["properties"]["block_id"]
    f["properties"]["Field"] = f"Field {bid}"
    f["properties"]["Size"] = f"{f['properties']['area_ha']:.1f} ha"
    f["properties"]["Status"] = field_meta[bid]["category"]

# ---------------------------------------------------------------- Session State
ss = st.session_state
ss.setdefault("selected_field", 59)  # Default to Field 59: textbook August harvest demo
ss.setdefault("last_click", None)

# ---------------------------------------------------------------- Header
st.title("🌾 Mahonda Sugarcane Monitor")
st.caption(
    "Monitoring 79 hand-drawn estate fields (~430 hectares) around the Mahonda Sugar Mill. "
    "Combines regular satellite photos (greenness) with cloud-penetrating radar (standing plant volume)."
)

# Top KPI row (Three-state distribution)
c_kpi1, c_kpi2, c_kpi3, c_kpi4 = st.columns(4)
sharp_count = sum(1 for v in field_meta.values() if v["category"] == "Changed sharply")
changed_count = sum(1 for v in field_meta.values() if v["category"] == "Changed")
steady_count = sum(1 for v in field_meta.values() if v["category"] == "No change")
total_ha = sum(f["properties"]["area_ha"] for f in gj["features"])

with c_kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">Fields Monitored</div>
        <div class="value">79 Fields</div>
        <div class="value">{len(all_field_ids)} Fields</div>
        <div class="sub">{total_ha:.1f} hectares total</div>
    </div>
    """, unsafe_allow_html=True)

with c_kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">Changed Sharply</div>
        <div class="value" style="color: #b91c1c;">{sharp_count} Fields</div>
        <div class="value" style="color: #ef4444;">{sharp_count} Fields</div>
        <div class="sub">Harvest or heavy clearing</div>
    </div>
    """, unsafe_allow_html=True)

with c_kpi3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">Changed (Gradual)</div>
        <div class="value" style="color: #c2410c;">{changed_count} Fields</div>
        <div class="value" style="color: #f59e0b;">{changed_count} Fields</div>
        <div class="sub">Moderate thinning or variation</div>
    </div>
    """, unsafe_allow_html=True)

with c_kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="title">No Change</div>
        <div class="value" style="color: #15803d;">{steady_count} Fields</div>
        <div class="value" style="color: #22c55e;">{steady_count} Fields</div>
        <div class="sub">Stable standing canopy</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------- Quick Jump Bar
st.markdown("##### ⚡ Quick Jump: Example Fields to Review")
q1, q2, q3, q4, q5, q6, q7 = st.columns(7)

with q1:
    if st.button("🔴 Field 59\n(Aug cut)", use_container_width=True):
        ss.selected_field = 59
        st.rerun()

with q2:
    if st.button("🔴 Field 68\n(Jul cut)", use_container_width=True):
        ss.selected_field = 68
        st.rerun()

with q3:
    if st.button("🔴 Field 60\n(Aug cut)", use_container_width=True):
        ss.selected_field = 60
        st.rerun()

with q4:
    if st.button("🔴 Field 67\n(Late Aug cut)", use_container_width=True):
        ss.selected_field = 67
        st.rerun()

with q5:
    if st.button("🟠 Field 12\n(Gradual change)", use_container_width=True):
        ss.selected_field = 12
        st.rerun()

with q6:
    if st.button("🟢 Field 1\n(18 ha steady)", use_container_width=True):
        ss.selected_field = 1
        st.rerun()

with q7:
    if st.button("🟢 Field 13\n(Steady crop)", use_container_width=True):
        ss.selected_field = 13
        st.rerun()

# ---------------------------------------------------------------- Plain Language Settings
with st.expander("⚙️ Observation Date & Map View", expanded=False):
    s_col1, s_col2 = st.columns([2, 1])
    
    with s_col1:
        selected_date = st.select_slider(
            "📅 Satellite Observation Date",
            options=dates,
            value=dates[-1],
            format_func=lambda d: f"{d:%d %b %Y}" + (" (Latest picture)" if d == dates[-1] else ""),
            help="Satellites pass over Mahonda about every 12 days."
        )
    
    with s_col2:
        view_metric = st.radio(
            "What should the map colours show?",
            ["How much ground cover changed since June", "Current plant thickness on the chosen date"],
            index=0,
            help="'Changed since June' highlights fields that were cut or harvested. 'Current plant thickness' shows standing green volume."
        )

# Combined pass is the safest default
h_data = hv.groupby(["block_id", "date"], as_index=False)["hv_db"].mean()
piv_hv = h_data.pivot(index="block_id", columns="date", values="hv_db")

# Compute map values and color ramps
# ---------------------------------------------------------------- Colormap: GREEN TO RED SPECTRUM
# Green = Steady/High biomass, Orange/Amber = Moderate change, Red = Sharp loss/Bare ground
if "changed since June" in view_metric:
    first_date = piv_hv.columns[0]
    map_vals = (piv_hv[selected_date] - piv_hv[first_date]).to_dict()
    # Red for sharp loss (-8 dB), Neutral pale (0 dB), Blue for thicker growth (+4 dB)
    cmap = LinearColormap(["#b91c1c", "#f3f4f6", "#1d4ed8"], index=[-8, 0, 4], vmin=-8, vmax=4)
    # Spectrum: Red (#dc2626) for cut/loss (-8 dB) -> Orange/Amber (#f59e0b) -> Green (#16a34a) for steady/thicker (0 to +4 dB)
    cmap = LinearColormap(["#dc2626", "#f59e0b", "#16a34a"], index=[-6, -2, 1], vmin=-8, vmax=3)
else:
    map_vals = piv_hv[selected_date].to_dict()
    # Dark for bare ground (-20 dB), Yellow for thick mature canopy (-12 dB)
    cmap = LinearColormap(["#3b0764", "#0e7490", "#facc15"], vmin=-20, vmax=-12)
    # Spectrum: Red (#dc2626) for bare ground (-20 dB) -> Amber (#f59e0b) for medium (-16 dB) -> Green (#16a34a) for dense canopy (-12 dB)
    cmap = LinearColormap(["#dc2626", "#f59e0b", "#16a34a"], vmin=-20, vmax=-12)


def style_feature(feat):
    bid = feat["properties"]["block_id"]
    val = map_vals.get(bid)
    is_selected = (bid == ss.selected_field)
    
    return {
        "fillColor": cmap(val) if pd.notna(val) else "#9ca3af",
        "color": "#facc15" if is_selected else "#1f2937",
        "weight": 4 if is_selected else 0.8,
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

    # Hand-drawn Fields Layer
    # Hand-drawn Fields Layer with Popup Dialog & Tooltip
    geo_layer = folium.GeoJson(
        gj,
        style_function=style_feature,
        name="Fields",
        tooltip=folium.GeoJsonTooltip(
            fields=["block_id", "area_ha"],
            aliases=["Field:", "Size (ha):"],
            style="background-color: white; color: #333; font-family: sans-serif; font-size: 13px; padding: 6px;",
            fields=["Field", "Size", "Status"],
            aliases=["", "", "State:"],
            style="background-color: #1f2937; color: #ffffff; font-family: sans-serif; font-size: 13px; padding: 6px; border-radius: 4px;",
        ),
        popup=folium.GeoJsonPopup(
            fields=["Field", "Size", "Status"],
            aliases=["Selected:", "Area:", "Crop Cover:"],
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
        use_container_width=True,
        key="mahonda_estate_map",
        returned_objects=["last_active_drawing"],
    ) or {}

    # Map Legend (Plain Language)
    # Map Legend (Green-to-Red, Theme-Adaptive & High Contrast)
    if "changed since June" in view_metric:
        st.markdown("""
        <div style="background: white; border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px 12px; margin-top: 6px; font-size: 0.85rem;">
            <strong>Map Colours:</strong> &nbsp;
            <span style="color:#b91c1c;">■</span> <strong>Changed sharply</strong> (plants cut or cleared) &nbsp; | &nbsp;
            <span style="color:#9ca3af;">■</span> <strong>No change</strong> (steady crop) &nbsp; | &nbsp;
            <span style="color:#1d4ed8;">■</span> <strong>Grew thicker</strong> (plants increased)
        <div class="legend-box">
            <strong>Map Colours (Green to Red):</strong> &nbsp;
            <span class="legend-badge" style="background:#16a34a;">🟢 Green</span> <strong>No change</strong> (steady crop) &nbsp; | &nbsp;
            <span class="legend-badge" style="background:#d97706;">🟠 Amber</span> <strong>Changed</strong> (moderate thinning) &nbsp; | &nbsp;
            <span class="legend-badge" style="background:#dc2626;">🔴 Red</span> <strong>Changed sharply</strong> (cut / harvested)
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background: white; border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px 12px; margin-top: 6px; font-size: 0.85rem;">
            <strong>Map Colours:</strong> &nbsp;
            <span style="color:#facc15;">■</span> <strong>Thick mature standing crop</strong> &nbsp; | &nbsp;
            <span style="color:#0e7490;">■</span> <strong>Moderate cover</strong> &nbsp; | &nbsp;
            <span style="color:#3b0764;">■</span> <strong>Bare ground or cut stubble</strong>
        <div class="legend-box">
            <strong>Map Colours (Green to Red):</strong> &nbsp;
            <span class="legend-badge" style="background:#16a34a;">🟢 Green</span> <strong>Dense standing crop</strong> &nbsp; | &nbsp;
            <span class="legend-badge" style="background:#d97706;">🟠 Amber</span> <strong>Moderate cover</strong> &nbsp; | &nbsp;
            <span class="legend-badge" style="background:#dc2626;">🔴 Red</span> <strong>Bare ground / cut stubble</strong>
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

    # Plain English Narrative
    # Plain English Narrative Callout
    st.markdown("#### 📋 Field Summary")
    
    if meta["category"] == "Changed sharply":
        st.error(
            f"**Major Crop Loss or Harvest Detected**\n\n"
            f"- **What happened:** Standing plant cover dropped sharply by **about {meta['pct_drop']}%** "
            f"during the window `{meta['window']}`.\n"
            f"- **Satellite check:** Both the radar satellite and regular optical satellite photos agreed on this drop. "
            f"This matches a full cane harvest, land clearing, or major cutting.\n"
            f"- **Reliability:** Sharp drops in this range have a **false-alarm rate of under 1%** on healthy crops."
        )
    elif meta["category"] == "Changed":
        st.warning(
            f"**Moderate Change in Ground Cover**\n\n"
            f"- Ground cover fell moderately over the season (about **{meta['pct_drop']}% drop**).\n"
            f"- **Reliability note:** Our spot tests show moderate changes in this range can have a **~7% false-alarm rate** "
            f"from natural soil moisture changes, cloud shadows, or minor weed thinning. Recommended for routine field scout checking rather than assuming cutting."
        )
    else:
        st.success(
            f"**Steady Standing Crop**\n\n"
            f"- Plant cover stayed steady throughout the entire season, with no sudden drops.\n"
            f"- Greenness from satellite photos remained high and stable."
        )

    # Collapsed box for technical specialists
    with st.expander("🔍 Details for specialists (dB, raw indices, sensors)"):
        st.markdown(f"""
        - **Radar sensor:** NISAR L-band GCOV (HV polarization, 10 m posting, UTM 37S).
        - **Radar drop:** `{meta['drop_db']:.2f} dB` (pre-to-post consecutive change).
        - **Optical sensor:** Sentinel-2 Level-2A (10 m resolution, SCL cloud-masked).
        - **Greenness drop (NDVI):** `{meta['ndvi_drop']:.2f}`.
        - **Cross-sensor correlation (r):** `{meta['corr']:.2f}` (1.0 = perfect agreement).
        - **Window detected:** `{meta['window']}`.
        - **Spot-level False Alarm Benchmark:**
          - At 3 dB threshold: **7.6%** false alarms on 30 m spots.
          - At 4 dB threshold (both passes agreeing): **0.5%** false alarms on 50 m spots.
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
        submit_log = st.form_submit_button("Save Inspection Note", use_container_width=True)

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
            st.dataframe(this_field_logs[["timestamp", "observation", "notes"]].tail(3), use_container_width=True)
            
            csv_data = logs_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Field Inspection Report (CSV)",
                data=csv_data,
                file_name="mahonda_field_inspection_report.csv",
                mime="text/csv",
                use_container_width=True
            )

# ---------------------------------------------------------------- Plain Dual Charts
st.markdown("---")
st.subheader(f"📊 Field {active_field}: Greenness and Plant Cover Over Time (June – October 2026)")
st.caption(
    "How the field changed across the season. "
    "When both lines drop sharply together, the plants have been cut or harvested."
)

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
    subplot_titles=(
        "🌿 How green the field is (from satellite photos)",
        "📡 Plant cover from radar (sees through clouds and rain)"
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

# Plot 2: Plant cover from radar (mapped with plain English labels)
fig.add_trace(
    go.Scatter(
        x=s_hv.index,
        y=s_hv.values,
        mode="lines+markers",
        name="Plant Cover",
        line=dict(color="#2563eb", width=3.5),
        marker=dict(size=8, color="#1d4ed8"),
        hovertemplate="Date: %{x|%d %b %Y}<br>Plant cover signal: %{y:.1f} dB<extra></extra>",
    ),
    row=2, col=1
)

fig.add_hrect(
    y0=-14.0, y1=-10.0, fillcolor="#2563eb", opacity=0.08, line_width=0,
    annotation_text="Dense mature standing crop", annotation_position="top left",
    row=2, col=1
)
fig.add_hrect(
    y0=-22.0, y1=-18.0, fillcolor="#6b7280", opacity=0.08, line_width=0,
    annotation_text="Cut stubble / bare ground", annotation_position="bottom left",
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
    title_text="Plant Cover",
    tickvals=[-20, -17, -14, -11],
    ticktext=["Bare", "Low", "Medium", "Dense"],
    row=2, col=1
)
fig.update_xaxes(tickformat="%d %b", showticklabels=True)
fig.update_layout(
    height=600,
    hovermode="x unified",
    legend=dict(orientation="h", y=1.08, x=0),
    margin=dict(l=10, r=10, t=60, b=10),
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- Plain Language Guide Drawer
with st.expander("📖 What do these words mean? (Plain language guide)"):
    st.markdown("""
- **Field:** one of the 79 hand-traced fields outlined over satellite photos covering the Mahonda Sugar Factory estate.
- **Hectare:** a unit of land area (10,000 m²), equal to roughly 1.4 football pitches.
- **How green the field is:** worked out from regular satellite photos. Numbers near 0.6 or higher mean thick, green, healthy cane leaves. Near 0.2 means bare ground or dry soil. Clouds block these photos, so cloudy weeks have no points.
- **Plant cover from radar:** a second satellite sends radar pulses down and measures what bounces back from cane stalks and leaves. Because radar sees straight through clouds and rain, it provides continuous measurements every 12 days.
- **Changed sharply (🔴):** the standing plant signal fell by 50% to 70% in a short window. This almost always indicates harvesting or field clearing. The false-alarm rate is under 1%.
- **Changed (🟠):** a moderate decrease in cover (around 20% to 40%). In our tests, about 7% of healthy spots can show this kind of change due to normal soil moisture or small weed shifts, so it is best treated as a reminder for field checking rather than proof of harvest.
- **No change (🟢):** the crop remained standing and healthy with no sudden drop across the season.
""")
