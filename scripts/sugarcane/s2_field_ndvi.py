"""Sentinel-2 greenness (NDVI) per field from Google Earth Engine, added to what is already on disk.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/s2_field_ndvi.py --dry       # say what would be fetched; nothing is sent
    python scripts/sugarcane/s2_field_ndvi.py             # fetch new photos (and re-check the last 10 days)
    python scripts/sugarcane/s2_field_ndvi.py --start 2026-10-01 --end 2026-11-01   # (re)fetch a period
    python scripts/sugarcane/s2_field_ndvi.py --full      # fetch everything again from 2026-06-01

Output: data/processed/s2_field_ndvi.csv   columns: field_id, date, ndvi, valid_frac
Fields are shrunk by 20 m. Cloud, cloud shadow and cirrus are masked per pixel with the SCL band
(classes 3, 8, 9, 10). ndvi = median NDVI of the field's clear pixels; valid_frac = share of the
field's pixels that are clear. Rows for the fetched period replace any already on disk for it.
All the work for one month runs on Earth Engine and comes back in a single request.
"""
import argparse
from datetime import date, timedelta

import pandas as pd

from common import NDVI_CSV, S2_START, UTM_EPSG, load_fields

COLUMNS = ["field_id", "date", "ndvi", "valid_frac"]
RECHECK_DAYS = 10


def field_collection():
    import ee

    fields = load_fields(shrink=True).to_crs(4326)
    return ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"field_id": int(i)})
                                 for g, i in zip(fields.geometry, fields.field_id)])


def fetch(start, end, feats=None):
    """Per-field NDVI rows for every Sentinel-2 image in [start, end)."""
    import ee

    from config import GEE_PROJECT_ID
    ee.Initialize(project=GEE_PROJECT_ID)
    feats = feats or field_collection()
    reducer = ee.Reducer.median().combine(ee.Reducer.mean(), sharedInputs=False)

    def per_image(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi").updateMask(clear)
        day = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        stats = ndvi.addBands(clear.rename("clear")).reduceRegions(
            collection=feats, reducer=reducer, scale=10, crs=f"EPSG:{UTM_EPSG}")
        return stats.map(lambda f: f.set("date", day))

    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    edges = sorted({pd.Timestamp(start), *months[months > pd.Timestamp(start)], pd.Timestamp(end)})
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
               .filterBounds(feats.geometry().bounds()).filterDate(f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"))
        fc = col.map(per_image).flatten().map(lambda f: f.setGeometry(None))  # outlines are not needed back
        got = [f["properties"] for f in fc.getInfo()["features"]]
        # With sharedInputs=False the median runs on the first band (ndvi) and the mean on the second
        # (clear), and Earth Engine names them plain "median" and "mean".
        rows += [{"field_id": p["field_id"], "date": p["date"],
                  "ndvi": p.get("ndvi_median", p.get("median")),
                  "valid_frac": p.get("clear_mean", p.get("mean"))} for p in got]
        print(f"{a:%Y-%m-%d} -> {b:%Y-%m-%d}: {len({p['date'] for p in got})} images", flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def merge(old, new, start, end):
    """Replace old rows in [start, end) with the new ones."""
    keep = old[(old.date < f"{start}") | (old.date >= f"{end}")]
    out = pd.concat([keep, new], ignore_index=True).drop_duplicates()
    return out.sort_values(["date", "field_id"], kind="stable").reset_index(drop=True)


def main(start=None, end=None, full=False, dry=False):
    old = pd.read_csv(NDVI_CSV, dtype={"date": str}) if NDVI_CSV.exists() and not full else pd.DataFrame(columns=COLUMNS)
    if start is None:  # re-check the last few days too: Earth Engine sometimes adds an image late
        start = (pd.Timestamp(old.date.max()) - timedelta(days=RECHECK_DAYS)).strftime("%Y-%m-%d") if len(old) else S2_START
    end = end or (date.today() + timedelta(days=1)).isoformat()
    print(f"{len(old)} rows on disk" + (f" up to {old.date.max()}" if len(old) else "") + f" | fetching {start} to {end}")
    if dry or start >= end:
        print("nothing to fetch" if start >= end else "dry run: nothing sent to Earth Engine")
        return old
    new = fetch(start, end)
    out = merge(old, new, start, end)
    out.to_csv(NDVI_CSV, index=False)
    print(f"{len(new)} new rows | {len(out)} rows in total, {out.date.nunique()} photo dates up to {out.date.max()}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", help="first date to fetch (default: 10 days before the last date on disk)")
    ap.add_argument("--end", help="day after the last date to fetch (default: tomorrow)")
    ap.add_argument("--full", action="store_true", help=f"fetch everything again from {S2_START}")
    ap.add_argument("--dry", action="store_true", help="say what would be fetched; send nothing")
    a = ap.parse_args()
    main(a.start, a.end, a.full, a.dry)
