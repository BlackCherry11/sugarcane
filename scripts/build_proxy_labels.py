import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rasterio
import pandas as pd

KEEPER_SCENES = [
    "S2_20250109", "S2_20251212", "S2_20250524",
    "S2_20250315", "S2_20251205", "S2_20260404", "S2_20251120",
]

POINTS_PER_CLASS_PER_SCENE = 300
MIN_PIXEL_SPACING = 3  # pixels; avoids picking near-duplicate neighbours
RNG_SEED = 42

def load_index(scene_name, index_name):
    path = f"data/processed/{index_name}/{scene_name}.tif"
    with rasterio.open(path) as src:
        arr = src.read(1)
        transform = src.transform
        nodata = src.nodata
    return arr, transform, nodata

def classify_pixels(ndvi, ndre, ndwi, valid_mask):
    proxy = np.full(ndvi.shape, "", dtype=object)
    water = (ndwi > 0.3) & valid_mask
    bare = (ndvi < 0.2) & valid_mask & ~water
    healthy = (ndvi > 0.6) & (ndre > 0.3) & valid_mask & ~water & ~bare
    stressed_mid = (ndvi >= 0.3) & (ndvi <= 0.6) & valid_mask & ~water & ~bare
    stressed_edge = (ndvi > 0.6) & (ndre < 0.3) & valid_mask & ~water & ~bare
    stressed = stressed_mid | stressed_edge

    proxy[water] = "water"
    proxy[bare] = "bare_soil"
    proxy[healthy] = "healthy"
    proxy[stressed] = "stressed"
    return proxy

def spaced_sample(candidate_rows, candidate_cols, n, spacing, rng):
    chosen_r, chosen_c = [], []
    order = rng.permutation(len(candidate_rows))
    for idx in order:
        r, c = candidate_rows[idx], candidate_cols[idx]
        if all(abs(r - cr) >= spacing or abs(c - cc) >= spacing
               for cr, cc in zip(chosen_r, chosen_c)):
            chosen_r.append(r)
            chosen_c.append(c)
        if len(chosen_r) >= n:
            break
    return chosen_r, chosen_c

def process_scene(scene_name, rng):
    ndvi, transform, nodata = load_index(scene_name, "ndvi")
    ndre, _, _ = load_index(scene_name, "ndre")
    ndwi, _, _ = load_index(scene_name, "ndwi")

    valid_mask = ~np.isnan(ndvi) & ~np.isnan(ndre) & ~np.isnan(ndwi)
    if nodata is not None:
        valid_mask &= (ndvi != nodata)

    proxy = classify_pixels(ndvi, ndre, ndwi, valid_mask)

    rows = []
    for cls in ["healthy", "stressed", "bare_soil", "water"]:
        cand_r, cand_c = np.where(proxy == cls)
        if len(cand_r) == 0:
            print(f"  {scene_name}: no pixels found for class '{cls}' — skipping")
            continue
        sel_r, sel_c = spaced_sample(cand_r, cand_c, POINTS_PER_CLASS_PER_SCENE,
                                       MIN_PIXEL_SPACING, rng)
        for r, c in zip(sel_r, sel_c):
            lon, lat = rasterio.transform.xy(transform, r, c)
            rows.append({
                "scene_name": scene_name, "row": r, "col": c,
                "lat": lat, "lon": lon,
                "ndvi": ndvi[r, c], "ndre": ndre[r, c], "ndwi": ndwi[r, c],
                "proxy_class": cls,
            })
        print(f"  {scene_name}: {cls} -> {len(sel_r)} points sampled ({len(cand_r)} candidates)")
    return rows

def main():
    rng = np.random.default_rng(RNG_SEED)
    all_rows = []
    for scene_name in KEEPER_SCENES:
        print(f"Processing {scene_name}...")
        all_rows.extend(process_scene(scene_name, rng))

    df = pd.DataFrame(all_rows)
    out_dir = "data/processed/proxy_labels"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "proxy_labels_all_scenes.csv")
    df.to_csv(out_path, index=False)

    print(f"\nSaved {len(df)} total points to {out_path}")
    print(df["proxy_class"].value_counts())

if __name__ == "__main__":
    main()