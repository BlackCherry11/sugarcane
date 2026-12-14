import glob, os
import numpy as np, geopandas as gpd, rasterio
from rasterio.features import rasterize

files = sorted(glob.glob("data/processed/nisar_mahonda/*.tif"))
fields = gpd.read_file("data/aoi/mahonda_fields_manual.gpkg").to_crs(32737)
fields["geometry"] = fields.geometry.buffer(-20)  # shrink 20 m, drops track/edge pixels

with rasterio.open(files[0]) as ds:
    shape, tf = (ds.height, ds.width), ds.transform

ids = rasterize(
    [(g, int(i)) for g, i in zip(fields.geometry, fields.field_id)],
    out_shape=shape, transform=tf, fill=0, dtype="int32",
)

rows = {int(i): {"A": [], "D": []} for i in fields.field_id}
dates = {"A": [], "D": []}
for f in files:
    d, _, p = os.path.basename(f).split("_")[:3]
    with rasterio.open(f) as ds:
        hv = ds.read(2).astype("float64")
    dates[p].append(d)
    for i in rows:
        px = hv[(ids == i) & np.isfinite(hv)]
        rows[i][p].append(px)

print("scenes: A", len(dates["A"]), "D", len(dates["D"]))
print("field  n_px   ha   mean_HV  within_sd  late_vs_early_sd")
for i in sorted(rows):
    n = int((ids == i).sum())
    stack = np.array([np.nanmedian(x) for x in rows[i]["A"] + rows[i]["D"]])
    # within-field spread: pixel std on each date, averaged over dates
    within = np.mean([np.std(x) for x in rows[i]["A"] + rows[i]["D"] if len(x) > 1])
    # does the field split into two populations over time? per-pixel change, first vs last 3 dates
    A = rows[i]["A"]
    early = np.mean(A[:3], axis=0) if len(A) >= 6 else np.array([0.0])
    late = np.mean(A[-3:], axis=0) if len(A) >= 6 else np.array([0.0])
    change_sd = np.std(late - early)
    ha = n * 100 / 1e4
    print(f"{i:>5} {n:>6} {ha:>5.1f} {np.mean(stack):>8.1f} {within:>10.2f} {change_sd:>16.2f}")