import glob, os
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import rasterize

files = sorted(glob.glob("data/processed/nisar_mahonda/*.tif"))
fields = gpd.read_file("data/aoi/mahonda_fields_manual.gpkg").to_crs(32737)
fields["field_id"] = fields.field_id.astype(int)
fields["geometry"] = fields.geometry.buffer(-20)

with rasterio.open(files[0]) as ds:
    shape, tf = (ds.height, ds.width), ds.transform

ids = rasterize([(g, i) for g, i in zip(fields.geometry, fields.field_id)],
                out_shape=shape, transform=tf, fill=0, dtype="int32")

rows = []
for f in files:
    d, _, p = os.path.basename(f).split("_")[:3]
    with rasterio.open(f) as ds:
        hh, hv = ds.read(1).astype("float64"), ds.read(2).astype("float64")
    for i in fields.field_id:
        m = (ids == i) & np.isfinite(hv)
        rows.append({"field_id": i, "date": pd.to_datetime(d), "pass": p,
                     "n_px": int(m.sum()),
                     "hv_db": np.median(hv[m]) if m.any() else np.nan,
                     "hh_db": np.median(hh[m]) if m.any() else np.nan})

out = pd.DataFrame(rows)
out.to_csv("data/processed/fields_nisar_series.csv", index=False)
print(len(out), "rows |", out.field_id.nunique(), "fields |", out.groupby("pass").date.nunique().to_dict())
print("fields with n_px < 100:", sorted(out[out.n_px < 100].field_id.unique()))