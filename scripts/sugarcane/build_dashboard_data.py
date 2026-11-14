import re, glob, os, json
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from shapely.geometry import shape, mapping
from shapely.ops import unary_union, transform as shp_transform
from pyproj import Transformer

BLOCKS = "data/processed/nisar_mahonda_blocks.tif"
SCENES = sorted(glob.glob("data/processed/nisar_mahonda/*.tif"))
NDVI = "data/processed/s2_block_ndvi.csv"
OUT = "data/processed/dashboard"
MIN_SHARE = 0.5
MIN_VALID = 0.8
os.makedirs(OUT, exist_ok=True)

with rasterio.open(BLOCKS) as src:
    blocks = src.read(1).astype("int32")
    transform, crs, nodata = src.transform, src.crs, src.nodata
print("blocks raster:", blocks.shape, crs, "nodata:", nodata)

with rasterio.open(SCENES[0]) as src:
    in_poly = src.read(4).astype("float64")
df = pd.DataFrame({"b": blocks.ravel(), "p": in_poly.ravel()})
share = df.groupby("b")["p"].mean()
keep = set(share[share >= MIN_SHARE].index)
print("blocks kept:", len(keep))

valid = np.isin(blocks, list(keep))
if nodata is not None:
    valid &= blocks != int(nodata)
geoms = {}
for geom, val in features.shapes(blocks, mask=valid, transform=transform):
    geoms.setdefault(int(val), []).append(shape(geom))
to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
counts = df.groupby("b").size()
feats = []
for b, parts in sorted(geoms.items()):
    g = unary_union(parts).simplify(5)
    g = shp_transform(to_wgs, g)
    feats.append({"type": "Feature", "geometry": mapping(g),
                  "properties": {"block_id": b,
                                 "area_ha": round(counts[b] * 0.01, 1),
                                 "share_in_polygon": round(float(share[b]), 2)}})
with open(f"{OUT}/mahonda_blocks.geojson", "w") as f:
    json.dump({"type": "FeatureCollection", "features": feats}, f)

rows = []
for f in SCENES:
    base = os.path.basename(f)
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", base)
    date = pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    parts = base.replace(".tif", "").split("_")
    with rasterio.open(f) as src:
        hv = src.read(2).astype("float64")
    d = pd.DataFrame({"b": blocks.ravel(), "v": hv.ravel()}).dropna()
    d = d[d["b"].isin(keep)]
    for b, v in d.groupby("b")["v"].median().items():
        rows.append((int(b), date, parts[2] if len(parts) > 2 else "?", v))
hv_df = pd.DataFrame(rows, columns=["block_id", "date", "pass", "hv_db"])
hv_df.to_csv(f"{OUT}/mahonda_hv.csv", index=False)
print("pass labels found:", sorted(hv_df["pass"].unique()))

nd = pd.read_csv(NDVI, parse_dates=["date"])
nd = nd[(nd["valid_frac"] >= MIN_VALID) & nd["block_id"].isin(keep)]
nd.to_csv(f"{OUT}/mahonda_ndvi.csv", index=False)

print(f"wrote {len(feats)} polygons, {len(hv_df)} HV rows, {len(nd)} NDVI rows to {OUT}/")