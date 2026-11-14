import rasterio
import numpy as np
import csv

csv_path = "data/candidate_scenes.csv"
raw_dir = "data/raw"

with open(csv_path, newline='') as f:
    rows = list(csv.DictReader(f))

print(f"{'scene_name':<14} {'masked%':>8} {'ndvi':>8} {'ndwi':>8} {'ndre':>8} {'evi':>8}")

for r in rows:
    scene_name = r['scene_name']
    raw_path = f"{raw_dir}/{scene_name}.tif"
    if r['decision'] != 'keep':
        continue

    with rasterio.open(raw_path) as src:
        data = src.read()
    scl = data[-1]
    bad_classes = [3, 8, 9, 10]
    cloud_mask = np.isin(scl, bad_classes)
    percent_masked = round(100 * cloud_mask.sum() / scl.size, 2)

    ndvi_path = f"data/processed/ndvi/{scene_name}.tif"
    ndwi_path = f"data/processed/ndwi/{scene_name}.tif"
    ndre_path = f"data/processed/ndre/{scene_name}.tif"
    evi_path = f"data/processed/evi/{scene_name}.tif"

    with rasterio.open(ndvi_path) as src:
        ndvi_mean = np.nanmean(src.read(1))
    with rasterio.open(ndwi_path) as src:
        ndwi_mean = np.nanmean(src.read(1))
    with rasterio.open(ndre_path) as src:
        ndre_mean = np.nanmean(src.read(1))
    with rasterio.open(evi_path) as src:
        evi_mean = np.nanmean(src.read(1))

    print(f"{scene_name:<14} {percent_masked:>8} {ndvi_mean:>8.4f} {ndwi_mean:>8.4f} {ndre_mean:>8.4f} {evi_mean:>8.4f}")