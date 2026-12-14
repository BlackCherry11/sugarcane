"""Per-field radar series: median HV and HH inside each field, for every radar scene on disk.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/fields_nisar_series.py

Fields are shrunk by 20 m first so edge pixels (roads, neighbouring fields) are left out.
Output: data/processed/fields_nisar_series.csv
            columns: field_id, date, pass, n_px, hv_db, hh_db, release
        data/processed/nisar_mahonda_fields.tif
            field id per radar pixel (0 = outside), also used by false_alarm_test.py and scan_field_spots.py
"""
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from common import (FIELDS_TIF, HV_SERIES, NISAR_MANIFEST, load_fields, nisar_files, parse_scene_name,
                    short_release)


def field_id_raster(fields, shape, transform):
    return rasterize([(g, int(i)) for g, i in zip(fields.geometry, fields.field_id)],
                     out_shape=shape, transform=transform, fill=0, dtype="int32")


def main(out_path=HV_SERIES):
    files = nisar_files()
    if not files:
        raise SystemExit("No radar scenes on disk. Run batch_read_nisar.py --run first.")
    fields = load_fields(shrink=True)
    all_ids = pd.Index(sorted(fields.field_id), name="field_id")
    releases = (pd.read_csv(NISAR_MANIFEST, index_col="file")["release"]
                if NISAR_MANIFEST.exists() else pd.Series(dtype=str))

    grids, parts = {}, []
    for f in files:
        info = parse_scene_name(f)
        with rasterio.open(f) as ds:
            grid = (ds.crs.to_string(), tuple(ds.transform), ds.height, ds.width)
            if grid not in grids:  # rasterize the fields once per pixel grid, not once per scene
                grids[grid] = field_id_raster(fields, (ds.height, ds.width), ds.transform)
                if len(grids) == 1:
                    with rasterio.open(FIELDS_TIF, "w", driver="GTiff", height=ds.height, width=ds.width,
                                       count=1, dtype="int32", crs=ds.crs, transform=ds.transform,
                                       nodata=0) as dst:
                        dst.write(grids[grid], 1)
            hh, hv = ds.read(1).astype("float64").ravel(), ds.read(2).astype("float64").ravel()
        ids = grids[grid].ravel()
        ok = (ids > 0) & np.isfinite(hv)
        g = pd.DataFrame({"field_id": ids[ok], "hv_db": hv[ok], "hh_db": hh[ok]}).groupby("field_id")
        s = pd.DataFrame({"n_px": g.size(), "hv_db": g.hv_db.median(), "hh_db": g.hh_db.median()}).reindex(all_ids)
        s["n_px"] = s.n_px.fillna(0).astype(int)
        s.insert(0, "date", pd.Timestamp(info["date"]))
        s.insert(1, "pass", info["direction"])
        s["release"] = short_release(releases.get(f.name, "unknown"))
        parts.append(s.reset_index())

    out = pd.concat(parts, ignore_index=True)
    out.to_csv(out_path, index=False)
    print(len(out), "rows |", out.field_id.nunique(), "fields |",
          "dates per pass:", out.groupby("pass").date.nunique().to_dict())
    if len(grids) > 1:
        print(f"note: scenes come on {len(grids)} different pixel grids; each was handled separately")
    small = sorted(out[out.n_px < 100].field_id.unique())
    if small:
        print("fields with fewer than 100 radar pixels on some date:", small)
    return out


if __name__ == "__main__":
    main()
