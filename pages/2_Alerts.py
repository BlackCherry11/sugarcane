"""
Lumora — Mahonda Alerts: places for scouts to check (possible sand pits, new clearing,
cut patches inside fields, weak field edges). Reads data/processed/dashboard/mahonda_alerts.csv,
written by scripts/sugarcane/build_alerts.py. Nothing here has been checked on the ground yet;
the scout log on this page is how that starts.
"""

import json
import os
from datetime import datetime

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

D = "data/processed/dashboard"
ALERTS_CSV = f"{D}/mahonda_alerts.csv"
PATCHES_GEOJSON = f"{D}/mahonda_bare_patches.geojson"
FIELDS_GEOJSON = f"{D}/mahonda_blocks_fields.geojson"
ALERT_LOG_CSV = f"{D}/alert_scout_logs.csv"

# One colour per kind; confidence is shown by size and in the list, never by colour alone.
KIND_STYLE = {
    "Possible sand pit": ("#dc2626", "⛏️"),
    "New clearing since June": ("#f97316", "🆕"),
    "Cut patch in field": ("#a855f7", "✂️"),
    "Field left bare": ("#eab308", "🟫"),
    "Fire scar": ("#b91c1c", "🔥"),
    "Slow regrowth": ("#22d3ee", "🐄"),
    "Falling behind": ("#84cc16", "🩺"),
    "Gaps in cane": ("#fde047", "🕳️"),
    "Weak field edge": ("#0ea5e9", "〰️"),
    "Radar-only clearing": ("#94a3b8", "📡"),
    "New building": ("#64748b", "🏠"),
}
CONF_ORDER = ["high", "medium", "low", "info"]
CONF_RADIUS = {"high": 9, "medium": 7, "low": 5, "info": 5}
FINDINGS = [
    "Sand digging / pit confirmed",
    "Cattle grazing damage",
    "Gaps / dead cane in the field",
    "Cane cut, not on the harvest plan (theft?)",
    "Planned harvest",
    "New building / construction",
    "Road or track",
    "Fire / burnt ground",
    "Nothing unusual found",
    "Could not reach the spot",
    "Other",
]

st.set_page_config(page_title="Mahonda Alerts", page_icon="🚩", layout="wide",
                   initial_sidebar_state="collapsed")


@st.cache_data
def load():
    a = pd.read_csv(ALERTS_CSV)
    with open(FIELDS_GEOJSON) as f:
        fields = json.load(f)
    patches = None
    if os.path.exists(PATCHES_GEOJSON):
        with open(PATCHES_GEOJSON) as f:
            patches = json.load(f)
    return a, fields, patches


if not os.path.exists(ALERTS_CSV):
    st.error("No alerts yet: run `python scripts/sugarcane/build_alerts.py` (or update_data.py).")
    st.stop()

alerts, fields_gj, patches_gj = load()
logs = pd.read_csv(ALERT_LOG_CSV) if os.path.exists(ALERT_LOG_CSV) else pd.DataFrame(
    columns=["timestamp", "alert_id", "kind", "lat", "lon", "finding", "notes", "scout"])
checked = set(logs.alert_id)

st.title("🚩 Mahonda Alerts: places to check")
run_date = alerts.first_flagged.max()
st.caption(
    "Spots where the satellites saw something that could be a threat to the estate, from the run of "
    f"{pd.Timestamp(run_date):%d %B %Y}. **None has been checked on the ground yet.** Each one is a reason to "
    "look, not proof. Log what you find below; that is how the alerts get better."
)

# ---------------------------------------------------------------- Counts
c = st.columns(5)
c[0].metric("High-priority spots", int((alerts.confidence == "high").sum()))
c[1].metric("Possible sand pits", int((alerts.kind == "Possible sand pit").sum()),
            help="Bare for 9+ months, no plants or buildings on radar, outside the fields.")
c[2].metric("New since last run", int(alerts.change.isin(["new"]).sum()) if "first run" not in set(alerts.change) else "first run")
c[3].metric("Growing", int((alerts.change == "growing").sum()))
c[4].metric("Checked by scouts", len(checked & set(alerts.alert_id)))

# ---------------------------------------------------------------- Filters
f1, f2, f3 = st.columns([2, 2, 1])
with f1:
    kinds = st.multiselect("What to show", list(KIND_STYLE), default=[k for k in KIND_STYLE if k not in
                           ("Radar-only clearing", "New building")])
with f2:
    confs = st.multiselect("How sure", CONF_ORDER, default=["high", "medium"],
                           help="high: two satellites agree or the site is large or flooded. "
                                "low: one signal only. info: buildings, shown for completeness.")
with f3:
    hide_checked = st.toggle("Hide checked", value=False)
view = alerts[alerts.kind.isin(kinds) & alerts.confidence.isin(confs)]
if hide_checked:
    view = view[~view.alert_id.isin(checked)]

if "alert" not in st.session_state or st.session_state.alert not in set(view.alert_id):
    st.session_state.alert = view.alert_id.iloc[0] if len(view) else None

# ---------------------------------------------------------------- Map + detail
col_map, col_info = st.columns([3, 2])
with col_map:
    m = folium.Map(tiles=None, control_scale=True, max_zoom=19)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics", name="Satellite Photo", max_zoom=19).add_to(m)
    folium.TileLayer("CartoDB positron", name="Street Map", show=False).add_to(m)
    folium.GeoJson(fields_gj, name="Estate fields",
                   style_function=lambda f: {"color": "#4ade80", "weight": 1, "fillOpacity": 0.03},
                   tooltip=folium.GeoJsonTooltip(fields=["block_id"], aliases=["Field"])).add_to(m)
    if patches_gj is not None:
        folium.GeoJson(patches_gj, name="Bare-ground outlines",
                       style_function=lambda f: {"color": "#ffffff", "weight": 1, "fillOpacity": 0.0}).add_to(m)
    for r in view.itertuples():
        colour, icon = KIND_STYLE.get(r.kind, ("#ffffff", "•"))
        sel = r.alert_id == st.session_state.alert
        folium.CircleMarker(
            [r.lat, r.lon], radius=CONF_RADIUS.get(r.confidence, 5) + (4 if sel else 0),
            color="#ffffff" if sel else colour, weight=3 if sel else 1, fill=True, fill_color=colour,
            fill_opacity=0.9, tooltip=f"{r.alert_id} · {icon} {r.kind} ({r.confidence})",
        ).add_to(m)
    folium.LayerControl(position="topright").add_to(m)
    if len(view):
        m.fit_bounds([[view.lat.min() - 0.002, view.lon.min() - 0.002], [view.lat.max() + 0.002, view.lon.max() + 0.002]])
    out = st_folium(m, height=560, use_container_width=True, key="alerts_map",
                    returned_objects=["last_object_clicked"]) or {}
    click = out.get("last_object_clicked")
    if click and len(view):
        d = (view.lat - click["lat"]) ** 2 + (view.lon - click["lng"]) ** 2
        hit = view.alert_id.iloc[int(d.values.argmin())]
        if hit != st.session_state.alert and d.min() < 1e-7:
            st.session_state.alert = hit
            st.rerun()
    st.caption(" · ".join(f"{KIND_STYLE[k][1]} <span style='color:{KIND_STYLE[k][0]}'>●</span> {k}"
                          for k in kinds), unsafe_allow_html=True)

with col_info:
    if st.session_state.alert is None:
        st.info("No alerts match the filters.")
    else:
        ids = list(view.alert_id)
        pick = st.selectbox("Alert (or click a dot on the map)", ids, index=ids.index(st.session_state.alert),
                            format_func=lambda i: "{} · {} ({})".format(
                                i, *alerts.set_index("alert_id").loc[i, ["kind", "confidence"]]))
        if pick != st.session_state.alert:
            st.session_state.alert = pick
            st.rerun()
        a = alerts.set_index("alert_id").loc[st.session_state.alert]
        colour, icon = KIND_STYLE.get(a.kind, ("#888", "•"))
        st.markdown(f"### {icon} {a.kind}")
        st.markdown(f"**How sure:** {a.confidence} · **Seen since:** {a.seen_since}"
                    + (f" · **Size:** {a.area_ha:.2f} ha" if pd.notna(a.area_ha) else "")
                    + (f" · **Field:** {int(a.field_id)}" if a.field_id else " · outside the fields"))
        change = {"new": "🆕 New since the last run", "growing": f"📈 Growing (was {a.prev_area_ha} ha)",
                  "same": "Unchanged since the last run", "first run": "Found in the first run"}.get(a.change, a.change)
        st.markdown(f"**Change:** {change} · first flagged {a.first_flagged}")
        st.write(a.detail)
        st.markdown(f"**Go to:** `{a.lat:.5f}, {a.lon:.5f}` · "
                    f"[Open in Google Maps](https://www.google.com/maps/search/?api=1&query={a.lat},{a.lon}) · "
                    f"[Google Earth (history)](https://earth.google.com/web/@{a.lat},{a.lon},120a,800d,35y,0h,0t,0r)")

        st.markdown("---")
        st.markdown("#### 📝 What did you find?")
        with st.form(f"alert_form_{st.session_state.alert}"):
            finding = st.selectbox("Finding", FINDINGS)
            notes = st.text_input("Notes", placeholder="e.g. lorry loading sand, pit about 3 m deep, fresh tracks")
            scout = st.text_input("Your name (optional)")
            st.caption("On the online version, saved findings are kept only until the app restarts. "
                       "Download them at the bottom of the page after each visit.")
            if st.form_submit_button("Save", width="stretch"):
                row = pd.DataFrame([{"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                     "alert_id": st.session_state.alert, "kind": a.kind, "lat": a.lat, "lon": a.lon,
                                     "finding": finding, "notes": notes, "scout": scout}])
                os.makedirs(D, exist_ok=True)
                row.to_csv(ALERT_LOG_CSV, mode="a", header=not os.path.exists(ALERT_LOG_CSV), index=False)
                st.success("Saved.")
                st.rerun()
        mine = logs[logs.alert_id == st.session_state.alert]
        if len(mine):
            st.caption("Earlier visits to this spot:")
            st.dataframe(mine[["timestamp", "finding", "notes", "scout"]], width="stretch", hide_index=True)

# ---------------------------------------------------------------- Pit growth timeline
TIMELINE = f"{D}/timeline"
TIMELINE_SITES = {"north_pit": "Main pit, north-west of the estate",
                  "south_cluster": "Pit cluster, south-west of the estate"}
if os.path.exists(f"{TIMELINE}/pit_timeline.csv"):
    st.subheader("⛏️ How the biggest pits grew since 2019")
    tl = pd.read_csv(f"{TIMELINE}/pit_timeline.csv")
    key = st.radio("Site", list(TIMELINE_SITES), format_func=TIMELINE_SITES.get, horizontal=True)
    t = tl[tl.site == key]
    first, last = t.opened_ha.iloc[0], t.opened_ha.iloc[-1]
    m1, m2, m3 = st.columns(3)
    m1.metric("Open ground now", f"{last:.1f} ha")
    m2.metric("Already open in Jan 2019", f"{first:.1f} ha")
    m3.metric("Opened since 2019", f"{last - first:.1f} ha")
    c1, c2 = st.columns([1, 1.4])
    gif = f"{TIMELINE}/{key}_timeline.gif"
    if os.path.exists(gif):
        c1.image(gif, caption="One frame per clear month (Sentinel-2, 2 km across, north up). Red: the pit today.")
    chart = t.assign(month=pd.PeriodIndex(t.month, freq="M").to_timestamp()).set_index("month")
    c2.line_chart(chart.rename(columns={"opened_ha": "opened for good (ha)",
                                        "open_ha_seen": "open in that month's photos (ha)"})[
        ["opened for good (ha)", "open in that month's photos (ha)"]], height=320)
    c2.caption("A pixel counts as opened for good from the month after which it stayed bare or under water "
               "in at least 80% of its clear photos. Cloudy months have no grey value. Not checked on the ground.")
    png = f"{TIMELINE}/{key}_growth.png"
    if os.path.exists(png):
        with st.expander("Map: the year each part of the pit opened"):
            st.image(png)
    pdf = f"{TIMELINE}/mahonda_pit_timeline.pdf"
    if os.path.exists(pdf):
        with open(pdf, "rb") as f:
            st.download_button("📥 Download the pit growth timeline (PDF)", f.read(), "mahonda_pit_timeline.pdf",
                               "application/pdf")

# ---------------------------------------------------------------- Sharper look (PlanetScope)
PLANET = f"{D}/planet"
if os.path.exists(f"{PLANET}/planet_scenes.csv"):
    ps = pd.read_csv(f"{PLANET}/planet_scenes.csv")
    if len(ps):
        st.subheader("🛰️ Sharper look at the pits (PlanetScope, 3 m)")
        pkey = st.radio("Site", list(TIMELINE_SITES), format_func=TIMELINE_SITES.get, horizontal=True,
                        key="planet_site")
        p = ps[(ps.site == pkey) & ps.pit_ha.notna()].sort_values("date")
        newg = pd.read_csv(f"{PLANET}/planet_new_ground.csv") if os.path.exists(
            f"{PLANET}/planet_new_ground.csv") else pd.DataFrame()
        if len(p):
            m1, m2, m3 = st.columns(3)
            m1.metric("Latest clear image", p.date.iloc[-1])
            m2.metric("Pit area then", f"{p.pit_ha.iloc[-1]:.1f} ha",
                      f"{p.pit_ha.iloc[-1] - p.pit_ha.iloc[-2]:+.1f} ha since {p.date.iloc[-2]}" if len(p) > 1 else None)
            m3.metric("Usable images so far", len(p))
            c1, c2 = st.columns([1.4, 1])
            latest = f"{PLANET}/{pkey}_latest.jpg"
            if os.path.exists(latest):
                c1.image(latest, caption="The two latest usable images, 2 km across, north up. Yellow: the pit at "
                                         "the earlier image. Red: where the pit grew since.")
            gif = f"{PLANET}/{pkey}_planet.gif"
            if os.path.exists(gif):
                c2.image(gif, caption="The usable images in order. Red: the pit at each image.")
            chart = p.assign(date=pd.to_datetime(p.date)).set_index("date")
            cols = {"pit_ha": "pit (ha), bare in 2 of the last 3 images", "pit_ha_image": "bare in that image alone (ha)"}
            st.line_chart(chart.rename(columns=cols)[[c for c in cols.values() if c in chart.rename(columns=cols)]],
                          height=260)
            st.caption("One image alone under-reads the pit after rain, when grass greens its floor, so the "
                       "pit area counts ground that was bare or under water in at least half of the last "
                       "three usable images.")
        else:
            st.info("No PlanetScope image clear enough over this site yet.")
        mine = newg[newg.site == pkey] if len(newg) else newg
        if len(mine):
            st.caption("Where the pit grew between consecutive usable images (patches of 0.1 ha or more).")
            st.dataframe(mine.drop(columns="site"), width="stretch", hide_index=True,
                         column_config={"area_ha": st.column_config.NumberColumn("ha", format="%.2f")})
        st.caption("PlanetScope imagery comes through Planet's Education and Research program, which releases "
                   "each image 30 days after it is taken, so the newest image here is about a month old. "
                   "Images © Planet Labs PBC. Not checked on the ground.")

# ---------------------------------------------------------------- List + downloads
st.subheader(f"📋 Check list ({len(view)} spots)")
table = view.assign(checked=view.alert_id.isin(checked))[
    ["alert_id", "kind", "confidence", "change", "area_ha", "field_id", "seen_since", "lat", "lon", "checked"]]
st.dataframe(table, width="stretch", hide_index=True,
             column_config={"area_ha": st.column_config.NumberColumn("ha", format="%.2f"),
                            "field_id": st.column_config.NumberColumn("field", help="0 = outside the fields")})
d1, d2 = st.columns(2)
d1.download_button("📥 Download this check list (CSV)", view.to_csv(index=False).encode(),
                   "mahonda_alerts_checklist.csv", "text/csv", width="stretch")
if len(logs):
    d2.download_button("📥 Download scout findings (CSV)", logs.to_csv(index=False).encode(),
                       "mahonda_alert_findings.csv", "text/csv", width="stretch")

with st.expander("How these alerts are made"):
    st.markdown("""
- **Possible sand pit:** in Sentinel-2 photos, the ground has been bare for at least three quarters
  (9 months), after being green before. A harvested cane field grows back sooner than that.
  NISAR radar confirms that no plants or buildings are standing there. All of these are outside
  the estate fields.
- **New clearing since June:** radar shows the ground going bare after June 2026 on both of its
  passes, and the latest photos agree.
- **Cut patch in field:** a 50 m patch of a field has dropped well below the rest of that field on
  radar. That could be a partial harvest or theft. The estate's harvest schedule tells them apart.
- **Weak field edge:** a field's edge has become less green than its middle, which is unusual for
  that field. It could be grazing, but it could also be dust or a road. This is the least certain
  kind of alert.
- **Fire scar:** ground that turned dark and charred in at least two clear photos. Outside the
  fields it is a bush or grass fire. Inside a field it is often a planned burn before harvest, so
  it is kept at low priority until the harvest schedule shows it wasn't planned.
- **Slow regrowth:** a field cut more than 10 weeks ago that is still not green, while fields cut
  in the same month have grown back. Cattle grazing on the young cane is a common cause, but so
  are replanting and a failed ratoon.
- **Falling behind:** a standing field that is clearly less green than the estate's other standing
  fields. It could be drought, pests, waterlogging or weeds.
- **Gaps in cane:** bare patches that cover at least 8% of a field (and 0.25 ha) while the rest
  of it is green, in standing cane or at least 8 weeks after a cut. High priority when the radar
  also sees less cane in the patch. Dead stools in an old ratoon, grazing, a wet or dry spot or a
  partial cut are possible causes. Patches smaller than about 20 m across can't be seen.
- **Change** compares each alert with the previous monthly run. Scout findings are saved on the
  computer running this app and are not shared yet.
""")
