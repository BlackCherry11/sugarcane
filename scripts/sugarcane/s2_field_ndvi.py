import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import ee, pandas as pd, geopandas as gpd
from config import GEE_PROJECT_ID

ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()

START, END = "2026-06-01", "2026-11-01"
fields = gpd.read_file("data/aoi/mahonda_fields_manual.gpkg").to_crs(32737)
fields["field_id"] = fields.field_id.astype(int)
fields["geometry"] = fields.geometry.buffer(-20)
fields = fields.to_crs(4326)

months = pd.date_range(START, END, freq="MS").strftime("%Y-%m-%d").tolist()
print(f"{len(fields)} fields | {START} to {END} | {len(months) - 1} monthly requests")
if args.dry:
    print("dry run: nothing sent to GEE")
    sys.exit()

ee.Initialize(project=GEE_PROJECT_ID)
feats = ee.FeatureCollection([
    ee.Feature(ee.Geometry(g.__geo_interface__), {"field_id": int(i)})
    for g, i in zip(fields.geometry, fields.field_id)
])

def prep(img):
    scl = img.select("SCL")
    clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi").updateMask(clear)
    return ndvi.addBands(clear.rename("clear")).copyProperties(img, ["system:time_start"])

rows = []
for a, b in zip(months[:-1], months[1:]):
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterBounds(feats.geometry().bounds()).filterDate(a, b).map(prep))
    imgs = col.toList(col.size())
    n = col.size().getInfo()
    for k in range(n):
        img = ee.Image(imgs.get(k))
        date = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd").getInfo()
        red = img.select(["ndvi", "clear"]).reduceRegions(
            collection=feats, reducer=ee.Reducer.median().combine(ee.Reducer.mean(), sharedInputs=False),
            scale=10, crs="EPSG:32737")
        for f in red.getInfo()["features"]:
            p = f["properties"]
            rows.append({"field_id": p["field_id"], "date": date,
                         "ndvi": p.get("ndvi_median") if "ndvi_median" in p else p.get("median"),
                         "valid_frac": p.get("clear_mean") if "clear_mean" in p else p.get("mean")})
    print(a, "->", b, ":", n, "images")

out = pd.DataFrame(rows)
out.to_csv("data/processed/s2_field_ndvi.csv", index=False)
print(len(out), "rows |", out.field_id.nunique(), "fields")