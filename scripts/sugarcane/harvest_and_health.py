"""Harvest tracker and crop health, per field, from the photos and radar already on disk.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/harvest_and_health.py

Harvest tracker. Greenness (field median NDVI) falls from about 0.6 to under 0.3 within a few days when
cane is cut, then climbs back as the ratoon regrows. So for each field:
  cut     the first clear photo with NDVI < CUT_NDVI that follows a clear photo with NDVI >= GREEN_NDVI.
          The cut happened between those two photos ("cut_from" to "cut_to").
  radar   whether the radar (both passes averaged) fell by at least RADAR_CUT_DB across the same
          window, give or take one radar date. Then the cut is "confirmed by radar".
  If the photos show no cut but the radar fell by at least RADAR_ONLY_DB between two dates, the field
  is listed as cut from radar alone, which happens when clouds hid the cut.
  Fields with a radar fall of RADAR_PARTLY_DB to RADAR_ONLY_DB and no clear cut are "partly cut?".
  Status: Cut (regrowing) when the latest clear NDVI is back above GREEN_NDVI, Cut (bare) otherwise,
  Partly cut?, or Standing.
Crop health, for standing fields only (fields cut this season are expected to look different):
  For each of the latest LAST_N clear dates, the field's NDVI is compared with the median of all
  standing fields on that date. A field is "falling behind" when it is at least BEHIND below that
  median on every one of those dates, or it has dropped at least DECLINE from its own season peak
  without a cut. A low field can mean drought stress, pests or disease, waterlogging, weeds, or a
  younger crop. Scouts tell which.
Slow regrowth, for fields cut this season: cane is usually green again (NDVI >= GREEN_NDVI) within
about two months of cutting. A field cut at least REGROW_WEEKS ago that is still below REGROW_NDVI,
while most fields cut in the same month have regrown, is flagged. Grazing on the young ratoon is a
common cause; replanting, fallowing or a failed ratoon are others.

Output (data/processed/dashboard/):
  mahonda_harvest_tracker.csv  field_id, area_ha, status, cut_from, cut_to, cut_source, radar_drop_db,
                               ndvi_before, ndvi_after, ndvi_now, ndvi_now_date, weeks_since_cut
  mahonda_crop_health.csv      field_id, area_ha, check ("falling behind", "slow regrowth" or ""),
                               reason, ndvi_now, estate_median_now, gap_now, season_peak,
                               decline_from_peak, ndvi_now_date
"""
import json

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, HV_SERIES, NDVI_CSV

MIN_CLEAR = 0.9       # share of the field that must be clear for a photo to count
GREEN_NDVI = 0.5
CUT_NDVI = 0.35
RADAR_CUT_DB = 2.5
RADAR_ONLY_DB = 3.5
RADAR_PARTLY_DB = 1.5
LAST_N = 2
BEHIND = 0.12
DECLINE = 0.2
REGROW_WEEKS = 10
REGROW_NDVI = 0.45
OUT_HARVEST = DASHBOARD_DIR / "mahonda_harvest_tracker.csv"
OUT_HEALTH = DASHBOARD_DIR / "mahonda_crop_health.csv"


def load():
    hv = pd.read_csv(HV_SERIES, parse_dates=["date"]).groupby(["field_id", "date"]).hv_db.mean().reset_index()
    nd = pd.read_csv(NDVI_CSV, parse_dates=["date"])
    nd = nd[(nd.valid_frac >= MIN_CLEAR) & nd.ndvi.notna()].sort_values(["field_id", "date"])
    with open(DASHBOARD_DIR / "mahonda_blocks_fields.geojson") as f:
        area = {ft["properties"]["block_id"]: ft["properties"]["area_ha"] for ft in json.load(f)["features"]}
    return hv, nd, area


def radar_fall(h, t0, t1):
    """Largest fall in field radar from the last date before t0 to the first date after t1 (one date of slack)."""
    h = h.sort_values("date").reset_index(drop=True)
    i0 = max(int((h.date <= t0).sum()) - 2, 0)
    i1 = min(int((h.date < t1).sum()) + 1, len(h) - 1)
    seg = h.hv_db.values[i0:i1 + 1]
    if len(seg) < 2:
        return np.nan
    return float(np.min(seg[1:] - np.maximum.accumulate(seg)[:-1]))


def biggest_radar_fall(h):
    v = h.sort_values("date")
    d = np.diff(v.hv_db.values)
    k = int(np.argmin(d))
    return float(d[k]), v.date.values[k], v.date.values[k + 1]


def harvest(hv, nd, area, today):
    rows = []
    for fid in sorted(hv.field_id.unique()):
        h, n = hv[hv.field_id == fid], nd[nd.field_id == fid]
        row = {"field_id": int(fid), "area_ha": area.get(fid, np.nan), "status": "Standing", "cut_from": None,
               "cut_to": None, "cut_source": None, "radar_drop_db": np.nan, "ndvi_before": np.nan,
               "ndvi_after": np.nan}
        v, t = n.ndvi.values, n.date.values
        cut = None
        for i in range(1, len(v)):
            if v[i] < CUT_NDVI and v[:i].max() >= GREEN_NDVI and v[i - 1] >= CUT_NDVI:
                j = i - 1
                while j > 0 and v[j] < GREEN_NDVI:          # last green photo before the cut
                    j -= 1
                cut = (j, i)
                break
        if cut:
            j, i = cut
            fall = radar_fall(h, t[j], t[i])
            row.update(cut_from=pd.Timestamp(t[j]), cut_to=pd.Timestamp(t[i]), ndvi_before=v[j], ndvi_after=v[i],
                       radar_drop_db=round(fall, 1),
                       cut_source="photos + radar" if fall <= -RADAR_CUT_DB else "photos")
        else:
            fall, a, b = biggest_radar_fall(h)
            if fall <= -RADAR_ONLY_DB:
                row.update(cut_from=pd.Timestamp(a), cut_to=pd.Timestamp(b), radar_drop_db=round(fall, 1),
                           cut_source="radar only")
            elif fall <= -RADAR_PARTLY_DB:
                row.update(status="Partly cut?", radar_drop_db=round(fall, 1),
                           cut_from=pd.Timestamp(a), cut_to=pd.Timestamp(b), cut_source="radar only")
        row["ndvi_now"] = round(float(v[-1]), 2) if len(v) else np.nan
        row["ndvi_now_date"] = pd.Timestamp(t[-1]).strftime("%Y-%m-%d") if len(v) else None
        if row["cut_source"] and row["status"] != "Partly cut?":
            row["status"] = "Cut (regrowing)" if row["ndvi_now"] >= GREEN_NDVI and pd.Timestamp(t[-1]) > row["cut_to"] \
                else "Cut (bare)"
        if row["cut_to"] is not None:
            row["weeks_since_cut"] = int((today - row["cut_to"]).days // 7)
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in ("cut_from", "cut_to"):
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    out["weeks_since_cut"] = out.weeks_since_cut.astype("Int64")
    for c in ("ndvi_before", "ndvi_after"):
        out[c] = out[c].astype(float).round(2)
    return out


def health(nd, tracker, area):
    standing = set(tracker.field_id[tracker.status == "Standing"])
    s = nd[nd.field_id.isin(standing)]
    # dates on which most standing fields were clear, so the estate median is fair
    cover = s.groupby("date").field_id.nunique()
    good = cover[cover >= 0.6 * len(standing)].index.sort_values()
    last = good[-LAST_N:]
    med = s[s.date.isin(good)].groupby("date").ndvi.median()
    rows = []
    for fid in sorted(standing):
        f = s[s.field_id == fid].set_index("date").ndvi
        gaps = [(f[d] - med[d]) for d in last if d in f.index]
        peak = f.max() if len(f) else np.nan
        now_date = f.index.max() if len(f) else None
        now = f[now_date] if now_date is not None else np.nan
        behind = len(gaps) == len(last) and all(g <= -BEHIND for g in gaps)
        declined = (peak - now) >= DECLINE
        reason = "; ".join(r for r, ok in [(f"{BEHIND:.2f}+ below the estate on the last {len(last)} clear dates", behind),
                                           (f"down {peak - now:.2f} from its season peak", declined)] if ok)
        rows.append({"field_id": int(fid), "area_ha": area.get(fid, np.nan),
                     "check": "falling behind" if behind or declined else "",
                     "reason": reason, "ndvi_now": round(float(now), 2),
                     "estate_median_now": round(float(med.get(now_date, np.nan)), 2) if now_date in med.index else np.nan,
                     "gap_now": round(float(gaps[-1]), 2) if gaps else np.nan, "season_peak": round(float(peak), 2),
                     "decline_from_peak": round(float(peak - now), 2),
                     "ndvi_now_date": now_date.strftime("%Y-%m-%d") if now_date is not None else None})
    # Slow regrowth after a cut, compared with fields cut in the same month
    cut = tracker[tracker.status.str.startswith("Cut")].copy()
    cut["month"] = pd.to_datetime(cut.cut_to).dt.to_period("M")
    peers = cut.groupby("month").ndvi_now.median()
    for r in cut.itertuples():
        if r.weeks_since_cut >= REGROW_WEEKS and r.ndvi_now < REGROW_NDVI and peers[r.month] >= GREEN_NDVI:
            rows.append({"field_id": int(r.field_id), "area_ha": r.area_ha, "check": "slow regrowth",
                         "reason": f"cut {r.cut_from} to {r.cut_to}, {int(r.weeks_since_cut)} weeks ago, still at NDVI "
                                   f"{r.ndvi_now:.2f}; fields cut the same month are at {peers[r.month]:.2f}",
                         "ndvi_now": r.ndvi_now, "estate_median_now": round(float(peers[r.month]), 2),
                         "gap_now": round(float(r.ndvi_now - peers[r.month]), 2), "season_peak": r.ndvi_before,
                         "decline_from_peak": np.nan, "ndvi_now_date": r.ndvi_now_date})
    out = pd.DataFrame(rows)
    return out.assign(o=out.check.eq("")).sort_values(["o", "gap_now"]).drop(columns="o")


def main(today=None):
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    hv, nd, area = load()
    tr = harvest(hv, nd, area, today)
    he = health(nd, tr, area)
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    tr.to_csv(OUT_HARVEST, index=False)
    he.to_csv(OUT_HEALTH, index=False)
    print("harvest:", tr.status.value_counts().to_dict(), "| sources:", tr.cut_source.value_counts().to_dict())
    print("crop health:", {k: list(he.field_id[he.check == k]) for k in ("falling behind", "slow regrowth")})
    return tr, he


if __name__ == "__main__":
    main()
