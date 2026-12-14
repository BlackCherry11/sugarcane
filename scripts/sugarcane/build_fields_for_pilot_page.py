"""Build the dashboard's data files from the pipeline outputs.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/build_fields_for_pilot_page.py

Inputs : data/aoi/mahonda_fields_manual.gpkg, data/processed/fields_nisar_series.csv,
         data/processed/s2_field_ndvi.csv, data/processed/nisar_mahonda_fields.tif (from fields_nisar_series.py)
Outputs in data/processed/dashboard/, read by app.py:
    mahonda_blocks_fields.geojson  full field outlines with area_ha and share_in_polygon
    mahonda_hv_fields.csv          block_id, date, pass, hv_db, release
    mahonda_ndvi_fields.csv        block_id, date, ndvi, valid_frac (photos with >= 80% of the field clear)
"""
import json

import pandas as pd
import rasterio
from pyproj import Transformer
from shapely.geometry import mapping

from common import DASHBOARD_DIR, FIELDS_TIF, HV_SERIES, NDVI_CSV, load_fields, nisar_files, reproject

MIN_VALID = 0.8


def main(series_path=HV_SERIES, ndvi_path=NDVI_CSV, out_dir=DASHBOARD_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    full = load_fields(shrink=False)
    with rasterio.open(FIELDS_TIF) as src:
        ids, crs = src.read(1), src.crs
    with rasterio.open(nisar_files()[0]) as src:  # same grid as FIELDS_TIF
        in_poly = src.read(4).astype("float64")

    # GeoJSON: full (unshrunk) outlines for display; share_in_polygon from the shrunk field pixels
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    feats = []
    for _, r in full.sort_values("field_id").iterrows():
        m = ids == int(r.field_id)
        feats.append({"type": "Feature", "geometry": mapping(reproject(r.geometry, to_wgs)),
                      "properties": {"block_id": int(r.field_id),
                                     "area_ha": round(r.geometry.area / 1e4, 1),
                                     "share_in_polygon": round(float(in_poly[m].mean()) if m.any() else 0.0, 2)}})
    with open(out_dir / "mahonda_blocks_fields.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)

    hv = pd.read_csv(series_path, parse_dates=["date"])
    hv = (hv[hv.n_px > 0].rename(columns={"field_id": "block_id"})
          .sort_values(["date", "pass", "block_id"])[["block_id", "date", "pass", "hv_db", "release"]])
    hv.to_csv(out_dir / "mahonda_hv_fields.csv", index=False)

    nd = pd.read_csv(ndvi_path, parse_dates=["date"]).rename(columns={"field_id": "block_id"})
    nd = nd[(nd.valid_frac >= MIN_VALID) & nd.ndvi.notna()]
    nd.to_csv(out_dir / "mahonda_ndvi_fields.csv", index=False)

    print(f"wrote {len(feats)} fields, {len(hv)} radar rows ({hv.date.min():%d %b}–{hv.date.max():%d %b %Y}), "
          f"{len(nd)} photo rows ({nd.date.min():%d %b}–{nd.date.max():%d %b %Y}) to {out_dir}")


if __name__ == "__main__":
    main()
