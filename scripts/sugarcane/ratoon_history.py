"""Ageing ratoons: fields whose cane comes back weaker after each cut, from Sentinel-2 since 2019.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/ratoon_history.py            # fetch the 2019 to June 2026 history once, then analyse
    python scripts/sugarcane/ratoon_history.py --refetch  # fetch the history again

Sugarcane is cut and left to regrow from the stubble (a ratoon) for several years before it is
replanted. Each ratoon tends to be a little thinner than the one before, as stools die and gaps open,
until the field is worth replanting. From space that shows as a lower greenness peak in each cycle.

Method
  1. Field greenness (median NDVI of the field shrunk by 20 m) for every Sentinel-2 photo since
     January 2019, from s2_field_ndvi.fetch, kept in data/processed/s2_field_ndvi_history.csv and joined
     to the current season's data/processed/s2_field_ndvi.csv. Only photos where at least 90% of the
     field is clear count, and a running median of three photos removes single bad values.
  2. Cuts: the smoothed greenness falls below CUT_NDVI after having been at least GREEN_NDVI. Each
     stretch between two cuts is one crop cycle.
  3. Per cycle: the peak (90th percentile of the clear photos), the weeks from the cut until the
     canopy closes again (smoothed NDVI >= CLOSED_NDVI), and whether the ground stayed bare for more
     than REPLANT_DAYS after the cut, which means the field was replanted or left fallow and the
     ratoon count starts again.
  4. Weather changes the whole estate from year to year, so each peak is compared with the median
     peak of all fields in the same calendar year ("peak vs estate").
  5. A field is flagged "ageing ratoon" when its last MIN_CYCLES or more complete cycles since its
     last replanting show the peak-vs-estate falling by at least SLOPE per cycle, and the latest one
     is at least BELOW under the estate. A field that is weakening but not yet below the estate is
     listed as "watch".
Photos are missing in the long rains (March to May), so a short cut can be missed and two cycles
merged. The ratoon count is an estimate, and a flag says "worth a look before the replanting plan",
not "replant now".

Output (data/processed/dashboard/):
  mahonda_ratoon_cycles.csv  field_id, cycle, cut_date, peak_date, peak_ndvi, peak_vs_estate,
                             weeks_to_close, replanted (bare > REPLANT_DAYS after this cut), complete
  mahonda_ratoon_trend.csv   field_id, area_ha, cycles_seen, since_replant (complete cycles since the
                             last replanting seen, the plant crop included; since 2019 if none was seen), last_replant, peak_first, peak_last, slope_per_cycle,
                             weeks_to_close_first, weeks_to_close_last, check ("ageing ratoon", "watch"
                             or ""), reason
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, NDVI_CSV, PROCESSED, S2_START

HISTORY_CSV = PROCESSED / "s2_field_ndvi_history.csv"
HISTORY_START = "2019-01-01"
MIN_CLEAR = 0.9
GREEN_NDVI = 0.5
CUT_NDVI = 0.35
CLOSED_NDVI = 0.6
REPLANT_DAYS = 150     # bare (smoothed NDVI < GREEN_NDVI) this long after a cut: replanted or fallow
MIN_PHOTOS = 5         # clear photos needed in a cycle to trust its peak
MIN_CYCLE_DAYS = 240   # a cycle shorter than this is not a full crop (or a cut was misread)
MIN_CYCLES = 3
SLOPE = -0.03          # peak-vs-estate change per cycle that counts as weakening
BELOW = -0.04          # latest peak at least this far under the estate's for a flag
OUT_CYCLES = DASHBOARD_DIR / "mahonda_ratoon_cycles.csv"
OUT_TREND = DASHBOARD_DIR / "mahonda_ratoon_trend.csv"


def history(refetch=False):
    """Clear per-field NDVI photos from 2019 to today (history file + current season)."""
    if refetch or not HISTORY_CSV.exists():
        import s2_field_ndvi

        print(f"fetching the Sentinel-2 field history {HISTORY_START} to {S2_START} (once)", flush=True)
        h = s2_field_ndvi.fetch(HISTORY_START, S2_START)
        h.sort_values(["date", "field_id"]).to_csv(HISTORY_CSV, index=False)
    h = pd.read_csv(HISTORY_CSV)
    now = pd.read_csv(NDVI_CSV) if NDVI_CSV.exists() else h.iloc[:0]
    t = pd.concat([h[h.date < S2_START], now[now.date >= S2_START]], ignore_index=True)
    t["date"] = pd.to_datetime(t.date)
    t = t[(t.valid_frac >= MIN_CLEAR) & t.ndvi.notna()]
    # two photos on one day (overlapping tiles): keep one value
    return t.groupby(["field_id", "date"], as_index=False).ndvi.median().sort_values(["field_id", "date"])


def cycles_of(s):
    """Crop cycles of one field. s: NDVI series indexed by date (clear photos only)."""
    sm = s.rolling(3, center=True, min_periods=2).median()
    v, t = sm.values, sm.index
    cuts, green_since_cut = [], False
    for i in range(len(v)):
        if v[i] >= GREEN_NDVI:
            green_since_cut = True
        elif v[i] < CUT_NDVI and green_since_cut:
            cuts.append(i)
            green_since_cut = False
    rows = []
    for k, i in enumerate(cuts):
        end = t[cuts[k + 1]] if k + 1 < len(cuts) else None
        seg = s[(s.index >= t[i]) & ((s.index < end) if end is not None else True)]
        sseg = sm[(sm.index >= t[i]) & ((sm.index < end) if end is not None else True)]
        regreen = sseg[sseg >= GREEN_NDVI]
        closed = sseg[sseg >= CLOSED_NDVI]
        first_green = regreen.index[0] if len(regreen) else None
        replanted = (first_green - t[i]).days > REPLANT_DAYS if first_green is not None else \
            (((end or s.index[-1]) - t[i]).days > REPLANT_DAYS)
        length = ((end or s.index[-1]) - t[i]).days
        complete = end is not None and length >= MIN_CYCLE_DAYS and len(seg) >= MIN_PHOTOS
        peak_date = seg.idxmax() if len(seg) else None
        rows.append({"cycle": k + 1, "cut_date": t[i], "peak_date": peak_date,
                     "peak_ndvi": float(seg.quantile(0.9)) if len(seg) >= MIN_PHOTOS else np.nan,
                     "weeks_to_close": round((closed.index[0] - t[i]).days / 7) if len(closed) else np.nan,
                     "replanted": bool(replanted), "complete": bool(complete), "photos": len(seg)})
    return rows


def analyse(t, area):
    rows = []
    for fid, g in t.groupby("field_id"):
        for r in cycles_of(g.set_index("date").ndvi):
            rows.append(dict(field_id=int(fid), **r))
    cyc = pd.DataFrame(rows)
    if cyc.empty:
        return cyc, pd.DataFrame()
    ok = cyc.complete & cyc.peak_ndvi.notna()
    year = pd.to_datetime(cyc.peak_date).dt.year
    estate = cyc[ok].groupby(year[ok]).peak_ndvi.median()
    cyc["peak_vs_estate"] = cyc.peak_ndvi - year.map(estate)
    trend = []
    for fid, c in cyc.groupby("field_id"):
        c = c.sort_values("cut_date")
        reps = c[c.replanted]
        last_rep = reps.cut_date.max() if len(reps) else None
        since = c if last_rep is None else c[c.cut_date >= last_rep]  # the plant crop counts
        use = since[since.complete & since.peak_vs_estate.notna()].tail(5)   # the last five cycles
        row = {"field_id": int(fid), "area_ha": area.get(int(fid), np.nan), "cycles_seen": int(c.complete.sum()),
               "since_replant": len(use), "last_replant": last_rep.strftime("%Y-%m") if last_rep is not None else "",
               "peak_first": np.nan, "peak_last": np.nan, "slope_per_cycle": np.nan,
               "weeks_to_close_first": np.nan, "weeks_to_close_last": np.nan, "check": "", "reason": ""}
        if len(use) >= 2:
            x = np.arange(len(use))
            slope = float(np.polyfit(x, use.peak_vs_estate.values, 1)[0])
            row.update(peak_first=round(use.peak_ndvi.iloc[0], 2), peak_last=round(use.peak_ndvi.iloc[-1], 2),
                       slope_per_cycle=round(slope, 3),
                       weeks_to_close_first=use.weeks_to_close.iloc[0], weeks_to_close_last=use.weeks_to_close.iloc[-1])
            last_gap = float(use.peak_vs_estate.iloc[-1])
            if len(use) >= MIN_CYCLES and slope <= SLOPE:
                row["check"] = "ageing ratoon" if last_gap <= BELOW else "watch"
                yrs = ", ".join(f"{p:.2f}" for p in use.peak_ndvi)
                row["reason"] = (f"peak greenness in its last {len(use)} cycles: {yrs}; "
                                 f"{-slope:.2f} lower per cycle than the estate's trend, "
                                 f"now {last_gap:+.2f} vs the estate")
        trend.append(row)
    tr = pd.DataFrame(trend)
    o = tr.check.map({"ageing ratoon": 0, "watch": 1, "": 2})
    return cyc, tr.assign(o=o).sort_values(["o", "slope_per_cycle"]).drop(columns="o")


def main(refetch=False):
    t = history(refetch)
    with open(DASHBOARD_DIR / "mahonda_blocks_fields.geojson") as f:
        area = {ft["properties"]["block_id"]: ft["properties"]["area_ha"] for ft in json.load(f)["features"]}
    print(f"{len(t)} clear field photos, {t.date.min():%Y-%m-%d} to {t.date.max():%Y-%m-%d}, {t.field_id.nunique()} fields")
    cyc, tr = analyse(t, area)
    out = cyc.drop(columns="photos").copy()
    for c in ("cut_date", "peak_date"):
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    for c in ("peak_ndvi", "peak_vs_estate"):
        out[c] = out[c].round(2)
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CYCLES, index=False)
    tr.to_csv(OUT_TREND, index=False)
    print(f"{len(cyc)} cycles ({int(cyc.complete.sum())} complete), {int(cyc.replanted.sum())} replantings/fallows")
    print("ratoons:", {k: list(tr.field_id[tr.check == k]) for k in ("ageing ratoon", "watch")})
    return cyc, tr


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refetch", action="store_true", help="fetch the 2019 to June 2026 history again")
    a = ap.parse_args()
    main(a.refetch)
