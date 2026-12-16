"""Gaps in the cane: bare patches inside fields that should have closed over, from Sentinel-2.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/regrowth_gaps.py

After a cut (or planting) the cane closes its canopy within two to three months. Where stools have
died (old ratoons, grazing, waterlogged or dry spots, poor planting) the ground stays bare and the
gap shows up as a patch of low greenness inside an otherwise green field. Sentinel-2 pixels are
10 m, so only gaps of about 20 x 20 m or more can be seen; missing stools along a row cannot.

Method
  1. Sentinel-2 L2A photos of the last WINDOW_DAYS up to the latest photo; clouds and their shadows
     masked with Cloud Score+ (cs_cdf >= CLEAR_SCORE) and the SCL band. Per pixel, the median NDVI
     of its clear photos (pixels with fewer than MIN_OBS clear photos are left out).
  2. Fields shrunk by 20 m (edges are field_edges.py's job). Fields cut fewer than MIN_WEEKS weeks
     before the window started are skipped: they are expected to be bare.
  3. A gap pixel is below GAP_NDVI and at least GAP_DROP below the field's own median. Gap pixels
     are grouped (8-connected); groups smaller than MIN_PIXELS are dropped.
  4. A field is flagged "gappy" when gaps cover at least SHARE of it and at least MIN_HA. A whole
     field that is still bare is "slow regrowth" in harvest_and_health.py, not a gap.
  5. Radar cross-check: on the latest NISAR date (both passes), the HV backscatter of the field's gaps
     is compared with the rest of the field. Thin or missing cane returns less; RADAR_DB or more
     below means the radar agrees (build_alerts.py then rates the alert high).
Possible causes: dead stools in an old ratoon, grazing, a wet or dry spot, a track or a fire.
Scouts tell which.

Needs mahonda_harvest_tracker.csv from harvest_and_health.py.
Output (data/processed/dashboard/):
  mahonda_regrowth_gaps.csv      field_id, area_ha, status, weeks_since_cut, field_ndvi, gap_ha,
                                 gap_share, gaps (number of patches), check ("gappy" or ""), reason,
                                 lat, lon (biggest gap), radar_gap_db (gaps minus rest of field,
                                 latest radar date), window (first and last photo date)
  mahonda_regrowth_gaps.geojson  one polygon per gap patch in the flagged fields
"""
import json

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, NDVI_CSV, UTM_EPSG, load_fields, nisar_files

WINDOW_DAYS = 40
CLEAR_SCORE = 0.6
MIN_OBS = 2
MIN_WEEKS = 8
GAP_NDVI = 0.35
GAP_DROP = 0.2
MIN_PIXELS = 4        # 0.04 ha
SHARE = 0.08
MIN_HA = 0.25
PX = 10
RADAR_DB = 2.0        # the gap's radar HV at least this far below the rest of the field: radar agrees
OUT_CSV = DASHBOARD_DIR / "mahonda_regrowth_gaps.csv"
OUT_GEOJSON = DASHBOARD_DIR / "mahonda_regrowth_gaps.geojson"


def grid(fields):
    """10 m grid in UTM 37S covering the fields: (x0, y1, width, height)."""
    x0, y0, x1, y1 = fields.total_bounds
    x0, y0 = np.floor(x0 / PX) * PX - PX, np.floor(y0 / PX) * PX - PX
    x1, y1 = np.ceil(x1 / PX) * PX + PX, np.ceil(y1 / PX) * PX + PX
    return x0, y1, int((x1 - x0) / PX), int((y1 - y0) / PX)


def composite(end, fields):
    """Median NDVI of clear photos in (end - WINDOW_DAYS, end], and the clear-photo count, as arrays."""
    import ee

    from common import ee_init
    ee_init()
    x0, y1, w, h = grid(fields)
    start = (pd.Timestamp(end) - pd.Timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%d")
    stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    region = ee.Geometry.Rectangle([x0, y1 - h * PX, x0 + w * PX, y1], f"EPSG:{UTM_EPSG}", False)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, stop)
          .linkCollection(cs, ["cs_cdf"]))

    def prep(img):
        scl = img.select("SCL")
        clear = (img.select("cs_cdf").gte(CLEAR_SCORE).And(scl.neq(3)).And(scl.neq(8))
                 .And(scl.neq(9)).And(scl.neq(10)))
        return img.normalizedDifference(["B8", "B4"]).rename("ndvi").updateMask(clear)

    nd = s2.map(prep)
    dates = s2.aggregate_array("system:time_start").getInfo()
    img = nd.median().unmask(-9).rename("ndvi").addBands(nd.count().unmask(0).rename("n").toFloat())
    arr = ee.data.computePixels({
        "expression": img, "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": w, "height": h},
                 "affineTransform": {"scaleX": PX, "shearX": 0, "translateX": x0,
                                     "shearY": 0, "scaleY": -PX, "translateY": y1},
                 "crsCode": f"EPSG:{UTM_EPSG}"}})
    days = sorted(pd.to_datetime(dates, unit="ms").strftime("%Y-%m-%d"))
    return arr["ndvi"].astype(float), arr["n"].astype(int), (x0, y1), days


def analyse(ndvi, n, origin, fields, tracker, window_start):
    import geopandas as gpd
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy import ndimage
    from shapely.geometry import shape

    tf = from_origin(origin[0], origin[1], PX, PX)
    ids = features.rasterize(((g, int(i)) for g, i in zip(fields.geometry, fields.field_id)),
                             out_shape=ndvi.shape, transform=tf, fill=0, dtype="int32")
    ok = n >= MIN_OBS
    tr = tracker.set_index("field_id")
    rows, polys = [], []
    for fid in sorted(fields.field_id):
        r = tr.loc[fid] if fid in tr.index else None
        status = r.status if r is not None else "Standing"
        cut_to = pd.to_datetime(r.cut_to) if r is not None and pd.notna(r.cut_to) else None
        weeks = (window_start - cut_to).days / 7 if cut_to is not None else np.nan
        inside = ids == fid
        good = inside & ok
        row = {"field_id": int(fid), "area_ha": r.area_ha if r is not None else np.nan, "status": status,
               "weeks_since_cut": int(weeks) if np.isfinite(weeks) else pd.NA, "field_ndvi": np.nan,
               "gap_ha": np.nan, "gap_share": np.nan, "gaps": 0, "check": "", "reason": "", "lat": np.nan,
               "lon": np.nan}
        if cut_to is not None and weeks < MIN_WEEKS:
            row["reason"] = "cut too recently to judge"
            rows.append(row)
            continue
        if status == "Cut (bare)":
            row["reason"] = "the whole field is still bare (see slow regrowth)"
            rows.append(row)
            continue
        if good.sum() < 0.6 * inside.sum() or inside.sum() == 0:
            row["reason"] = "too few clear photos"
            rows.append(row)
            continue
        med = float(np.median(ndvi[good]))
        gap = good & (ndvi < GAP_NDVI) & (ndvi < med - GAP_DROP)
        lab, k = ndimage.label(gap, structure=np.ones((3, 3)))
        sizes = ndimage.sum(gap, lab, range(1, k + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= MIN_PIXELS]
        gap = np.isin(lab, keep)
        gap_ha = gap.sum() * PX * PX / 1e4
        share = gap.sum() / good.sum()
        row.update(field_ndvi=round(med, 2), gap_ha=round(gap_ha, 2), gap_share=round(share, 3), gaps=len(keep))
        if share >= SHARE and gap_ha >= MIN_HA:
            row["check"] = "gappy"
            since = f"cut {row['weeks_since_cut']} weeks earlier" if cut_to is not None else "standing cane"
            row["reason"] = (f"{gap_ha:.1f} ha ({share:.0%}) of the field is bare in {len(keep)} patch(es) "
                             f"while the rest is green (NDVI {med:.2f}); {since}")
            big = max(keep, key=lambda i: sizes[i - 1])
            for geom, v in features.shapes(np.where(gap, lab, 0).astype("int32"), mask=gap, transform=tf):
                polys.append({"field_id": int(fid), "area_ha": round(sizes[int(v) - 1] * PX * PX / 1e4, 2),
                              "biggest": int(v) == big, "geometry": shape(geom)})
        rows.append(row)
    out = pd.DataFrame(rows)
    g = gpd.GeoDataFrame(polys, geometry="geometry", crs=UTM_EPSG) if polys else \
        gpd.GeoDataFrame(columns=["field_id", "area_ha", "biggest", "geometry"], geometry="geometry", crs=UTM_EPSG)
    if len(g):
        g = g.dissolve(by=["field_id", "area_ha", "biggest"], as_index=False)
        c = g[g.biggest].set_index("field_id").geometry.centroid.to_crs(4326)
        out.loc[out.field_id.isin(c.index), "lon"] = out.field_id.map(c.x).round(6)
        out.loc[out.field_id.isin(c.index), "lat"] = out.field_id.map(c.y).round(6)
    o = out.check.eq("gappy").map({True: 0, False: 1})
    return out.assign(o=o).sort_values(["o", "gap_share"], ascending=[True, False]).drop(columns="o"), g.to_crs(4326)


def radar_check(out, g, fields):
    """Latest radar date (both passes averaged): HV of each flagged field's gaps vs the rest of it."""
    import rasterio
    from rasterio.mask import mask

    files = nisar_files()
    out["radar_gap_db"] = np.nan
    if not files or g.empty:
        return out
    last = max(f.name[:8] for f in files)
    latest = [f for f in files if f.name.startswith(last)]
    gu = g.to_crs(UTM_EPSG)
    for fid, gaps in gu.groupby("field_id"):
        whole = fields[fields.field_id == fid].geometry.iloc[0]
        rest = whole.difference(gaps.union_all().buffer(PX))
        diffs = []
        for path in latest:
            with rasterio.open(path) as src:
                v = []
                for geom in (gaps.union_all(), rest):
                    a, _ = mask(src, [geom.__geo_interface__], crop=True, indexes=2, nodata=np.nan, filled=True)
                    v.append(np.nanmedian(a))
            diffs.append(v[0] - v[1])
        d = float(np.nanmean(diffs))
        i = out.index[out.field_id == fid]
        out.loc[i, "radar_gap_db"] = round(d, 1)
        if d <= -RADAR_DB:
            out.loc[i, "reason"] = out.loc[i, "reason"] + f"; radar agrees (gaps {-d:.1f} dB below the rest on {pd.Timestamp(last):%d %b %Y})"
    return out


def main(end=None):
    tracker = pd.read_csv(DASHBOARD_DIR / "mahonda_harvest_tracker.csv")
    if end is None:
        nd = pd.read_csv(NDVI_CSV)
        end = nd.date.max()
    fields = load_fields(shrink=True)
    ndvi, n, origin, days = composite(end, fields)
    print(f"{len(days)} photos {days[0] if days else '-'} to {days[-1] if days else '-'}; "
          f"{(n >= MIN_OBS).mean():.0%} of pixels have {MIN_OBS}+ clear photos", flush=True)
    window_start = pd.Timestamp(end) - pd.Timedelta(days=WINDOW_DAYS)
    out, g = analyse(ndvi, n, origin, fields, tracker, window_start)
    out = radar_check(out, g, fields)
    out["window"] = f"{days[0]} to {days[-1]}" if days else ""
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    OUT_GEOJSON.write_text(json.dumps(json.loads(g.to_json()), separators=(",", ":")))
    print(f"gappy fields: {list(out.field_id[out.check == 'gappy'])} | "
          f"judged {int(out.field_ndvi.notna().sum())} of {len(out)} fields")
    return out, g


if __name__ == "__main__":
    main()
