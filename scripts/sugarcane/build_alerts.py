"""One list of places for scouts to check, compared with the previous run (the monthly watch).

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/build_alerts.py

Reads what the other scripts wrote to data/processed/dashboard/ (any that are missing are skipped):
  mahonda_bare_patches_radar.csv  (radar_check_patches.py, from bare_ground_patches.py)
  mahonda_radar_new_bare.csv      (radar_check_patches.py)
  mahonda_disturbances.csv        (scan_field_spots.py)
  mahonda_field_edges.csv         (field_edges.py)
  mahonda_fire_scars.csv          (fire_scars.py)
  mahonda_crop_health.csv         (harvest_and_health.py)
  mahonda_regrowth_gaps.csv       (regrowth_gaps.py)
and writes mahonda_alerts.csv, which the Alerts page of app.py reads. Before overwriting, it compares
each alert with the previous file. A match is the same kind of alert within MATCH_M metres. Each
alert keeps the date it was first flagged and gets a change:
  new        not in the previous run
  growing    area up by more than 20% (and at least 0.05 ha) since the previous run
  same       otherwise
Alerts from the previous run that are no longer found are listed at the end of the run.

Kinds, with how sure the data can be (no alert has been checked on the ground yet):
  Possible sand pit         ground bare in photos for 9+ months, radar sees no plants or buildings,
                            outside the fields. High if part of it is water or it is 0.5 ha or more
  New clearing since June   radar and photos agree that the ground went bare after June (high)
  Radar-only clearing       radar says bare since June, latest photos still green (low)
  Cut patch in field        50 m patch in a field 4 dB below the rest, still there on the last radar
                            date. A partial harvest or theft: the harvest schedule tells them apart
  Field left bare           bare in photos for 9+ months inside a field (medium)
  New building              bare in photos, radar sees walls or roofs (info)
  Weak field edge           edge less green than the middle, unusual for that field: possible
                            grazing (low)
  Fire scar                 burned ground in two or more photos. Outside the fields: bush or grass
                            fire (medium, high with a FIRMS hot spot). Inside a field: often a planned
                            pre-harvest burn, so low until the harvest schedule says otherwise
  Slow regrowth             cut 10+ weeks ago and still not green while fields cut the same month
                            are: grazing on the young cane, replanting or a failed ratoon (medium)
  Falling behind            standing field well below the estate's other standing fields (medium)
  Gaps in cane              bare patches covering 8%+ of an otherwise green field, 8+ weeks after a cut
                            or in standing cane: dead stools, grazing, a wet or dry spot. High when the
                            radar also sees less cane there, medium otherwise
"""
from datetime import date

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR

OUT = DASHBOARD_DIR / "mahonda_alerts.csv"
MATCH_M = 60
COLUMNS = ["alert_id", "kind", "confidence", "lat", "lon", "area_ha", "field_id", "seen_since", "detail",
           "first_flagged", "change", "prev_area_ha"]


def read(name):
    p = DASHBOARD_DIR / name
    return pd.read_csv(p) if p.exists() else None


def quarter_text(q):
    """'2025Q3' -> 'Jul–Sep 2025'"""
    months = {"1": "Jan–Mar", "2": "Apr–Jun", "3": "Jul–Sep", "4": "Oct–Dec"}
    return f"{months[q[-1]]} {q[:4]}"


def collect():
    rows = []
    p = read("mahonda_bare_patches_radar.csv")
    if p is not None:
        for r in p.itertuples():
            water = f", {r.water_now:.0%} water now" if r.water_now >= 0.1 else ""
            radar = (f"Radar HV {r.hv_last} dB, HH {r.hh_last} dB." if pd.notna(getattr(r, "hv_last", np.nan))
                     else "Too small for radar.")
            base = dict(lat=r.lat, lon=r.lon, area_ha=r.area_ha, field_id=int(r.in_field),
                        seen_since=quarter_text(r.bare_since))
            text = (f"Bare in satellite photos since {quarter_text(r.bare_since)} "
                    f"({int(r.quarters_bare)} quarters){water}. Green before (NDVI {r.ndvi_before}). {radar}")
            if r.radar_hint == "building":
                rows.append(dict(base, kind="New building", confidence="info", detail=text))
            elif r.radar_hint == "vegetated?":
                continue                                  # photos and radar disagree: too weak to send a scout
            elif r.in_field > 0:
                rows.append(dict(base, kind="Field left bare", confidence="medium", detail=text))
            else:
                high = r.water_now >= 0.3 or r.area_ha >= 0.5
                rows.append(dict(base, kind="Possible sand pit", confidence="high" if high else "medium", detail=text))
    n = read("mahonda_radar_new_bare.csv")
    if n is not None:
        for r in n.itertuples():
            agree = bool(getattr(r, "both_agree", False))
            nd = getattr(r, "ndvi_last_quarter", np.nan)
            rows.append(dict(lat=r.lat, lon=r.lon, area_ha=r.area_ha, field_id=0, seen_since="after June 2026",
                             kind="New clearing since June" if agree else "Radar-only clearing",
                             confidence="high" if agree else "low",
                             detail=f"Radar HV fell {r.drop_db} dB since June on both passes, now {r.hv_last} dB. "
                                    f"Latest photos: NDVI {nd}."))
    d = read("mahonda_disturbances.csv")
    if d is not None:
        for r in d[d.still_present].itertuples():
            first = pd.to_datetime(str(r.first_seen)).strftime("%d %b %Y")
            rows.append(dict(lat=r.lat, lon=r.lon, area_ha=r.size_m ** 2 / 1e4, field_id=int(r.field_id),
                             seen_since=first, kind="Cut patch in field", confidence="medium",
                             detail=f"A {r.size_m} m patch of field {r.field_id} is {r.strength_db} dB below the rest "
                                    f"of the field on both radar passes since {first}. Planned harvest or theft? "
                                    "Check against the harvest schedule."))
    e = read("mahonda_field_edges.csv")
    if e is not None:
        for r in e[e.flagged].itertuples():
            rows.append(dict(lat=r.lat, lon=r.lon, area_ha=np.nan, field_id=int(r.field_id),
                             seen_since="last 2 quarters", kind="Weak field edge", confidence="low",
                             detail=f"The edge of field {r.field_id} is less green than its middle "
                                    f"(gap {r.gap_last:+.2f} NDVI vs usual {r.gap_usual:+.2f}). Possible grazing; "
                                    "the point marks the weakest stretch of edge."))
    fs = read("mahonda_fire_scars.csv")
    if fs is not None:
        for r in fs.itertuples():
            inside = r.field_id > 0 or r.share_in_fields >= 0.5
            conf = "high" if r.hotspot else "low" if inside else "medium"
            where = (f"inside field {r.field_id}" if r.field_id > 0 else "mostly inside estate fields" if inside
                     else "outside the fields")
            rows.append(dict(lat=r.lat, lon=r.lon, area_ha=r.area_ha, field_id=int(r.field_id),
                             seen_since=pd.Timestamp(r.burned_on).strftime("%d %b %Y"), kind="Fire scar",
                             confidence=conf,
                             detail=f"Burned ground first seen on {pd.Timestamp(r.burned_on):%d %b %Y}, {where} "
                                    f"(burn strength dNBR {r.dnbr})."
                                    + (" A NASA FIRMS fire hot spot was recorded nearby." if r.hotspot else "")
                                    + (" Cane is often burned before harvest: check the schedule." if inside else "")))
    ch = read("mahonda_crop_health.csv")
    if ch is not None:
        centre = field_centres()
        for r in ch[ch.check.fillna("") != ""].itertuples():
            lat, lon = centre.get(int(r.field_id), (np.nan, np.nan))
            kind = "Slow regrowth" if r.check == "slow regrowth" else "Falling behind"
            rows.append(dict(lat=lat, lon=lon, area_ha=r.area_ha, field_id=int(r.field_id), seen_since=r.ndvi_now_date,
                             kind=kind, confidence="medium",
                             detail=f"Field {r.field_id}: {r.reason}. "
                                    + ("Possible grazing on the young cane, replanting or a failed ratoon."
                                       if kind == "Slow regrowth" else
                                       "Possible drought stress, pests, waterlogging or weeds.")))
    gp = read("mahonda_regrowth_gaps.csv")
    if gp is not None:
        for r in gp[gp.check.fillna("") == "gappy"].itertuples():
            agrees = pd.notna(r.radar_gap_db) and r.radar_gap_db <= -2
            rows.append(dict(lat=r.lat, lon=r.lon, area_ha=r.gap_ha, field_id=int(r.field_id),
                             seen_since=str(r.window).split(" to ")[-1], kind="Gaps in cane",
                             confidence="high" if agrees else "medium",
                             detail=f"Field {r.field_id}: {r.reason}. The point marks the biggest gap. Possible dead "
                                    "stools in an old ratoon, grazing, a wet or dry spot, or a partial cut."))
    return pd.DataFrame(rows)


def field_centres():
    import json

    p = DASHBOARD_DIR / "mahonda_blocks_fields.geojson"
    out = {}
    for f in json.loads(p.read_text())["features"]:
        pts = np.array([c for ring in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "Polygon"
                                       else [r for poly in f["geometry"]["coordinates"] for r in poly])
                        for c in ring])
        out[int(f["properties"]["block_id"])] = (round(float(pts[:, 1].mean()), 6), round(float(pts[:, 0].mean()), 6))
    return out


def metres(lat1, lon1, lat2, lon2):
    k = 111_320
    return np.hypot((lat1 - lat2) * k, (lon1 - lon2) * k * np.cos(np.radians(lat1)))


def compare(now, prev, today):
    now["first_flagged"], now["change"], now["prev_area_ha"] = today, "new", np.nan
    if prev is None or prev.empty:
        now["change"] = "first run"
        return now, pd.DataFrame()
    matched = set()
    for i, r in now.iterrows():
        same = prev[prev.kind == r.kind]
        if same.empty:
            continue
        dist = metres(r.lat, r.lon, same.lat.values, same.lon.values)
        j = int(np.argmin(dist))
        if dist[j] > MATCH_M:
            continue
        p = same.iloc[j]
        matched.add(p.name)
        now.loc[i, "first_flagged"], now.loc[i, "prev_area_ha"] = p.first_flagged, p.area_ha
        grew = pd.notna(r.area_ha) and pd.notna(p.area_ha) and r.area_ha > max(p.area_ha * 1.2, p.area_ha + 0.05)
        now.loc[i, "change"] = "growing" if grew else "same"
    return now, prev.drop(index=list(matched))


def main(today=None):
    today = today or date.today().isoformat()
    now = collect()
    prev = pd.read_csv(OUT) if OUT.exists() else None
    if now.empty:
        print("no alerts")
        return now
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    now = now.assign(o=now.confidence.map(order)).sort_values(["o", "area_ha"], ascending=[True, False]).drop(columns="o")
    now, gone = compare(now.reset_index(drop=True), prev, today)
    now["alert_id"] = [f"A{i + 1:03d}" for i in range(len(now))]
    now["area_ha"] = now.area_ha.round(2)
    now[COLUMNS].to_csv(OUT, index=False)
    print(f"{len(now)} alerts:", now.kind.value_counts().to_dict())
    print("change since last run:", now.change.value_counts().to_dict())
    if len(gone):
        print(f"{len(gone)} alerts from the last run are no longer found:")
        print(gone[["kind", "lat", "lon", "area_ha", "first_flagged"]].to_string(index=False))
    return now


if __name__ == "__main__":
    main()
