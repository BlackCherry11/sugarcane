"""Places that lost their vegetation and stayed bare: candidate sand pits, from Sentinel-2.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/bare_ground_patches.py              # 2019 to today, whole radar window
    python scripts/sugarcane/bare_ground_patches.py --start 2020-01-01 --min-quarters 4

Why this separates a sand pit from a harvest: cut cane (and ratoon regrowth) is green again within
a few months, so a harvested field is bare in at most one or two quarterly composites. A sand pit, a new
building or a cleared plot stays bare (or fills with water) quarter after quarter. Looking at the
whole radar window (not only the 79 fields) matters because pits are usually at the margins.

Method (all on Earth Engine)
  1. Sentinel-2 L2A, cloud/shadow/cirrus masked with SCL (3, 8, 9, 10), as in s2_field_ndvi.py.
  2. One median NDVI per calendar quarter, from --start to today. Quarters with no clear pixel
     are skipped for that pixel.
  3. Per pixel, walking back from the latest quarter: the run of bare quarters (NDVI < BARE) that
     reaches the present. Any clear quarter that is not bare ends the run.
  4. A pixel is flagged when the run covers at least --min-quarters clear quarters AND the pixel
     was vegetated (NDVI >= VEG) in at least two clear quarters before the run started, so roads,
     villages and rock that were always bare are left out.
  5. Flagged pixels are grouped into patches of at least MIN_PIXELS (connected 10 m pixels).

A flag means "lost its vegetation and has not come back". It can be a sand pit, a new building or
yard, a field left fallow, or a pond. Check each one on high-resolution imagery or on the ground.

Output (data/processed/dashboard/):
  mahonda_bare_patches.geojson  one polygon per patch
  mahonda_bare_patches.csv      the same without outlines, biggest first
Columns: patch_id, area_ha, bare_since (first quarter of the run, e.g. 2023Q2), quarters_bare,
ndvi_before, ndvi_now, water_now (share of the patch that is open water in the latest quarter),
in_field (field_id it overlaps most, 0 if none), dist_to_field_m, lon, lat.

bare_ground_patches_gee.js is the same method for the Earth Engine Code Editor (paste and Run).
"""
import argparse
import json
from datetime import date

import pandas as pd

from common import DASHBOARD_DIR, MAHONDA_AOI_BOUNDS, UTM_EPSG, load_fields

BARE = 0.25          # NDVI below this: bare soil, sand or water
VEG = 0.45           # NDVI at or above this: vegetated (cane, grass, bush)
MIN_PIXELS = 5       # smallest patch: 5 connected 10 m pixels = 0.05 ha
START = "2019-01-01"  # Sentinel-2 L2A (surface reflectance) over Zanzibar starts around December 2018
OUT_GEOJSON = DASHBOARD_DIR / "mahonda_bare_patches.geojson"
OUT_CSV = DASHBOARD_DIR / "mahonda_bare_patches.csv"


def quarters(start, end):
    """[(label, first day, day after last day)] for every calendar quarter touching [start, end)."""
    q = pd.period_range(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1), freq="Q")
    return [(f"{p.year}Q{p.quarter}", p.start_time.strftime("%Y-%m-%d"),
             (p.end_time + pd.Timedelta(days=1)).strftime("%Y-%m-%d")) for p in q]


def quarterly_composites(region, qs):
    """One image per quarter with bands ndvi and mndwi (medians of clear pixels)."""
    import ee

    def prep(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
        mndwi = img.normalizedDifference(["B3", "B11"]).rename("mndwi")  # > 0: open water
        return ndvi.addBands(mndwi).updateMask(clear).copyProperties(img, ["system:time_start"])

    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).map(prep)
    empty = ee.Image.constant([0, 0]).rename(["ndvi", "mndwi"]).updateMask(0)  # a quarter with no photo
    out = []
    for _, a, b in qs:
        col = s2.filterDate(a, b)
        out.append(ee.Image(ee.Algorithms.If(col.size().gt(0), col.median(), empty)))
    return out


def flag_image(comps, min_quarters):
    """Bands: flag, onset (quarter index), n_bare, ndvi_before, ndvi_now, water_now."""
    import ee

    alive = ee.Image(1)       # the bare run still reaches the present
    onset = ee.Image(-1)      # index of the earliest quarter in the run
    n_bare = ee.Image(0)
    for i in reversed(range(len(comps))):
        nd = comps[i].select("ndvi")
        valid = nd.mask().reduce(ee.Reducer.min()).unmask(0)
        nd = nd.unmask(1)
        is_bare = valid.And(nd.lt(BARE))
        breaks = valid.And(nd.gte(BARE))
        step = alive.And(is_bare)
        onset = onset.where(step, i)
        n_bare = n_bare.add(step)
        alive = alive.And(breaks.Not())

    veg_before = ee.Image(0)
    ndvi_sum = ee.Image(0)
    for i, c in enumerate(comps):
        nd = c.select("ndvi")
        valid = nd.mask().reduce(ee.Reducer.min()).unmask(0)
        before = valid.And(onset.gt(i))
        is_veg = before.And(nd.unmask(0).gte(VEG))
        veg_before = veg_before.add(is_veg)
        ndvi_sum = ndvi_sum.add(nd.unmask(0).multiply(is_veg))
    ndvi_before = ndvi_sum.divide(veg_before.max(1))

    latest = ee.ImageCollection(comps[::-1]).reduce(ee.Reducer.firstNonNull())  # most recent clear
    flag = onset.gte(0).And(n_bare.gte(min_quarters)).And(veg_before.gte(2))
    patch_ok = flag.selfMask().connectedPixelCount(100, True).gte(MIN_PIXELS).unmask(0)
    flag = flag.And(patch_ok)
    return (flag.rename("flag")
            .addBands([onset.rename("onset"), n_bare.rename("n_bare"), ndvi_before.rename("ndvi_before"),
                       latest.select(0).rename("ndvi_now"),
                       latest.select(1).gt(0).rename("water_now")]))


def patches(img, region):
    """Polygons of flagged pixels with per-patch statistics, as a GeoJSON dict (EPSG:4326)."""
    import ee

    stats = (img.select("flag").selfMask()
             .addBands(img.select(["onset", "n_bare", "ndvi_before", "ndvi_now", "water_now"])))
    reducer = (ee.Reducer.mode().forEach(["onset"])
               .combine(ee.Reducer.median().forEach(["n_bare", "ndvi_before", "ndvi_now"]), sharedInputs=False)
               .combine(ee.Reducer.mean().forEach(["water_now"]), sharedInputs=False))
    vec = stats.reduceToVectors(geometry=region, scale=10, crs=f"EPSG:{UTM_EPSG}", geometryType="polygon",
                                eightConnected=True, labelProperty="flag", reducer=reducer,
                                maxPixels=1e9, bestEffort=False)
    return vec.getInfo()


def to_table(gj, qs, fields):
    import geopandas as gpd

    if not gj["features"]:
        return gpd.GeoDataFrame(columns=["patch_id", "geometry"], geometry="geometry", crs=4326)
    g = gpd.GeoDataFrame.from_features(gj["features"], crs=4326)
    labels = [q for q, *_ in qs]
    g["bare_since"] = [labels[int(i)] for i in g["onset"]]
    g = g.to_crs(UTM_EPSG)
    g["area_ha"] = (g.area / 1e4).round(2)
    f = fields.to_crs(UTM_EPSG)
    in_field, dist = [], []
    for geom in g.geometry:
        overlap = f.intersection(geom).area
        in_field.append(int(f.field_id[overlap.idxmax()]) if overlap.max() > 0 else 0)
        dist.append(round(float(f.distance(geom).min())))
    g["in_field"], g["dist_to_field_m"] = in_field, dist
    c = g.geometry.centroid.to_crs(4326)
    g["lon"], g["lat"] = c.x.round(6), c.y.round(6)
    g = g.to_crs(4326).rename(columns={"n_bare": "quarters_bare"})
    for col in ("ndvi_before", "ndvi_now"):
        g[col] = g[col].astype(float).round(2)
    g["water_now"] = g["water_now"].astype(float).round(2)
    g = g.sort_values("area_ha", ascending=False).reset_index(drop=True)
    g.insert(0, "patch_id", g.index + 1)
    cols = ["patch_id", "area_ha", "bare_since", "quarters_bare", "ndvi_before", "ndvi_now", "water_now",
            "in_field", "dist_to_field_m", "lon", "lat", "geometry"]
    return g[cols]


def main(start=START, end=None, min_quarters=3):
    import ee

    from config import GEE_PROJECT_ID
    ee.Initialize(project=GEE_PROJECT_ID)
    end = end or date.today().isoformat()
    w, s, e, n = MAHONDA_AOI_BOUNDS
    region = ee.Geometry.Rectangle([w, s, e, n], "EPSG:4326", False)
    qs = quarters(start, end)
    print(f"{len(qs)} quarters, {qs[0][0]} to {qs[-1][0]} | bare < {BARE}, vegetated >= {VEG} | "
          f"run of at least {min_quarters} clear quarters | patches of {MIN_PIXELS}+ pixels", flush=True)
    img = flag_image(quarterly_composites(region, qs), min_quarters)
    t = to_table(patches(img, region), qs, load_fields(shrink=False))
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GEOJSON.write_text(json.dumps(json.loads(t.to_json()), separators=(",", ":")))
    t.drop(columns="geometry").to_csv(OUT_CSV, index=False)
    print(f"{len(t)} patches, {t.area_ha.sum():.1f} ha in all" if len(t) else "no patches")
    if len(t):
        print(t.drop(columns="geometry").head(25).to_string(index=False))
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default=START, help=f"first day of the history (default {START})")
    ap.add_argument("--end", help="day after the last day (default: today)")
    ap.add_argument("--min-quarters", type=int, default=3,
                    help="clear bare quarters in a row, up to now, needed for a flag (default 3: a harvest can stay bare for two quarters)")
    a = ap.parse_args()
    main(a.start, a.end, a.min_quarters)
