"""Sentinel-2 NDVI per NISAR block (Google Earth Engine), for cross-checking the HV drops.

Crop type in this AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:
    python scripts/s2_block_ndvi.py --dry    # builds the block polygons, prints a summary, touches nothing online
    python scripts/s2_block_ndvi.py          # pulls NDVI from GEE (about 5 small requests, one per month)

Inputs : data/processed/nisar_mahonda_blocks.tif and .csv  (from scripts/nisar_blocks.py)
Output : data/processed/s2_block_ndvi.csv   columns: block_id, date, ndvi, valid_frac
Only blocks with >= half their pixels inside the AOI polygon are used. Each block is shrunk by
20 m so edge pixels (roads, neighbouring fields) are not mixed in. Cloud/shadow/cirrus are masked
per pixel with the SCL band (classes 3, 8, 9, 10), so partly cloudy scenes still contribute.
valid_frac = share of the block's pixels with a clear NDVI value; filter on it (e.g. >= 0.5) later.
"""
import sys, os, csv, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import rasterio
from rasterio.features import shapes
from pyproj import Transformer
from shapely.geometry import shape, mapping
from shapely.ops import unary_union, transform as shp_transform

DRY = "--dry" in sys.argv
BLOCKS_TIF = "data/processed/nisar_mahonda_blocks.tif"
BLOCKS_CSV = "data/processed/nisar_mahonda_blocks.csv"
OUT = "data/processed/s2_block_ndvi.csv"
START, END = "2026-06-01", "2026-11-01"
EROSION_M = 20
MIN_AREA_M2 = 5000   # drop blocks smaller than 0.5 ha after shrinking

# ---- build block polygons -----------------------------------------------------------------
keep = set()
with open(BLOCKS_CSV) as f:
    for row in csv.DictReader(f):
        if float(row["frac_in_polygon"]) >= 0.5:
            keep.add(int(row["block_id"]))

with rasterio.open(BLOCKS_TIF) as src:
    lab = src.read(1)
    crs, tf = src.crs, src.transform
parts = {}
for geom, val in shapes(lab.astype("int32"), mask=np.isin(lab, list(keep)), transform=tf):
    parts.setdefault(int(val), []).append(shape(geom))

to_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
blocks = []   # (block_id, geojson in lon/lat, expected number of 10 m pixels)
dropped = 0
for bid, polys in sorted(parts.items()):
    g = unary_union(polys).buffer(-EROSION_M)
    if g.is_empty or g.area < MIN_AREA_M2:
        dropped += 1
        continue
    g = g.simplify(5)
    blocks.append((bid, mapping(shp_transform(to_ll, g)), g.area / 100.0))
print(f"{len(keep)} in-polygon blocks -> {len(blocks)} usable after {EROSION_M} m shrink "
      f"({dropped} dropped as too small)")
if DRY:
    print("dry run: nothing sent to Earth Engine")
    sys.exit(0)

# ---- Earth Engine -------------------------------------------------------------------------
import ee
from config import GEE_PROJECT_ID
ee.Initialize(project=GEE_PROJECT_ID)

fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g), {"block_id": b}) for b, g, _ in blocks])
expected = {b: n for b, _, n in blocks}
aoi = fc.geometry().bounds()
s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)


def prep(img):
    scl = img.select("SCL")
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
    nd = img.normalizedDifference(["B8", "B4"]).rename("ndvi").updateMask(bad.Not())
    return nd.set("date", img.date().format("YYYY-MM-dd"))


def per_image(img):
    r = img.reduceRegions(collection=fc,
                          reducer=ee.Reducer.median().combine(ee.Reducer.count(), sharedInputs=True),
                          scale=10)
    return r.map(lambda f: f.set("date", img.get("date")))


months = [("2026-06-01", "2026-07-01"), ("2026-07-01", "2026-08-01"), ("2026-08-01", "2026-09-01"),
          ("2026-09-01", "2026-10-01"), ("2026-10-01", "2026-11-01")]
best = {}   # (block, date) -> (count, ndvi); overlapping tiles on one day keep the clearer one
for a, b in months:
    col = s2.filterDate(a, b).map(prep)
    out = ee.FeatureCollection(col.map(per_image)).flatten()
    rows = out.select(["block_id", "date", "median", "count"], retainGeometry=False).getInfo()["features"]
    print(f"{a}: {col.size().getInfo()} images, {len(rows)} block-date rows")
    for r in rows:
        p = r["properties"]
        if p.get("median") is None or not p.get("count"):
            continue
        k = (int(p["block_id"]), p["date"])
        if k not in best or p["count"] > best[k][0]:
            best[k] = (p["count"], p["median"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["block_id", "date", "ndvi", "valid_frac"])
    for (bid, d), (cnt, nd) in sorted(best.items(), key=lambda x: (x[0][0], x[0][1])):
        w.writerow([bid, d, round(nd, 4), round(min(1.0, cnt / expected[bid]), 3)])
print(f"wrote {OUT}: {len(best)} clear block-date observations, {len({k[1] for k in best})} dates")