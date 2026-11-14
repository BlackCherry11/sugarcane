import re, glob, os, json
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import mapping
from shapely.ops import transform as shp_transform
from pyproj import Transformer

FIELDS = "data/aoi/mahonda_fields_manual.gpkg"
SCENES = sorted(glob.glob("data/processed/nisar_mahonda/*.tif"))
NDVI = "data/processed/s2_field_ndvi.csv"
OUT = "data/processed/dashboard"
FIELDS_TIF = "data/processed/nisar_mahonda_fields.tif"
MIN_VALID = 0.8
os.makedirs(OUT, exist_ok=True)

fields = gpd.read_file(FIELDS).to_crs(32737)
fields["field_id"] = fields.field_id.astype(int)
full = fields.copy()
fields["geometry"] = fields.geometry.buffer(-20)  # same shrink as the analysis

with rasterio.open(SCENES[0]) as src:
    shape_, tf, crs = (src.height, src.width), src.transform, src.crs
    in_poly = src.read(4).astype("float64")

ids = rasterize([(g, int(i)) for g, i in zip(fields.geometry, fields.field_id)],
                out_shape=shape_, transform=tf, fill=0, dtype="int32")
with rasterio.open(FIELDS_TIF, "w", driver="GTiff", height=shape_[0], width=shape_[1],
                   count=1, dtype="int32", crs=crs, transform=tf, nodata=0) as dst:
    dst.write(ids, 1)
print("fields raster:", ids.shape, "| fields with pixels:", len(np.unique(ids)) - 1)

# GeoJSON: full (unshrunk) outlines for display, shrunk pixel counts for the stats
to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
counts = pd.Series(ids.ravel()).value_counts()
feats = []
for _, r in full.sort_values("field_id").iterrows():
    b = int(r.field_id)
    m = ids == b
    share = float(in_poly[m].mean()) if m.any() else 0.0
    feats.append({"type": "Feature", "geometry": mapping(shp_transform(to_wgs, r.geometry)),
                  "properties": {"block_id": b,
                                 "area_ha": round(r.geometry.area / 1e4, 1),
                                 "share_in_polygon": round(share, 2)}})
with open(f"{OUT}/mahonda_blocks_fields.geojson", "w") as f:
    json.dump({"type": "FeatureCollection", "features": feats}, f)

rows = []
for f in SCENES:
    base = os.path.basename(f)
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", base)
    date = pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    p = base.replace(".tif", "").split("_")[2]
    with rasterio.open(f) as src:
        hv = src.read(2).astype("float64")
    d = pd.DataFrame({"b": ids.ravel(), "v": hv.ravel()}).dropna()
    d = d[d.b > 0]
    for b, v in d.groupby("b")["v"].median().items():
        rows.append((int(b), date, p, v))
hv_df = pd.DataFrame(rows, columns=["block_id", "date", "pass", "hv_db"])
hv_df.to_csv(f"{OUT}/mahonda_hv_fields.csv", index=False)

nd = pd.read_csv(NDVI, parse_dates=["date"]).rename(columns={"field_id": "block_id"})
nd = nd[(nd.valid_frac >= MIN_VALID) & nd.ndvi.notna()]
nd.to_csv(f"{OUT}/mahonda_ndvi_fields.csv", index=False)

print(f"wrote {len(feats)} polygons, {len(hv_df)} HV rows, {len(nd)} NDVI rows to {OUT}/")