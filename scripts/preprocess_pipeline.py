import rasterio
import numpy as np
import os


def preprocess_scene(scene_path, output_dir, scene_name):
    """
    Full preprocessing pipeline: cloud mask, normalize, compute indices.
    
    Args:
        scene_path: path to raw .tif (11 bands: B2-B12 + SCL)
        output_dir: directory to save outputs (e.g. 'data/processed')
        scene_name: identifier used in output filenames (e.g. 'scene_20250109')
    
    Returns:
        dict with paths to all saved outputs
    """
    os.makedirs(output_dir, exist_ok=True)

    with rasterio.open(scene_path) as src:
        data = src.read()
        profile = src.profile

    scl = data[-1]
    reflectance = data[:-1]

    # Cloud mask
    bad_classes = [3, 8, 9, 10]
    cloud_mask = np.isin(scl, bad_classes)

    reflectance_masked = reflectance.astype(np.float32)
    for band_idx in range(reflectance_masked.shape[0]):
        reflectance_masked[band_idx][cloud_mask] = np.nan

    # Normalize
    reflectance_normalized = reflectance_masked / 10000.0

    # Save preprocessed base
    out_profile = profile.copy()
    out_profile.update({'count': 10, 'dtype': 'float32', 'nodata': np.nan})
    base_path = f"{output_dir}/{scene_name}_preprocessed.tif"
    with rasterio.open(base_path, 'w', **out_profile) as dst:
        dst.write(reflectance_normalized)
        dst.descriptions = ('B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12')

    # Band references
    blue = reflectance_normalized[0]
    green = reflectance_normalized[1]
    red = reflectance_normalized[2]
    red_edge = reflectance_normalized[3]
    nir = reflectance_normalized[6]
    nir_narrow = reflectance_normalized[7]

    idx_profile = profile.copy()
    idx_profile.update({'count': 1, 'dtype': 'float32', 'nodata': np.nan})

    # NDVI
    ndvi = (nir - red) / (nir + red)
    ndvi_path = f"{output_dir}/{scene_name}_ndvi.tif"
    with rasterio.open(ndvi_path, 'w', **idx_profile) as dst:
        dst.write(ndvi.astype(np.float32), 1)

    # NDWI
    ndwi = (green - nir) / (green + nir)
    ndwi_path = f"{output_dir}/{scene_name}_ndwi.tif"
    with rasterio.open(ndwi_path, 'w', **idx_profile) as dst:
        dst.write(ndwi.astype(np.float32), 1)

    # NDRE
    ndre = (nir_narrow - red_edge) / (nir_narrow + red_edge)
    ndre_path = f"{output_dir}/{scene_name}_ndre.tif"
    with rasterio.open(ndre_path, 'w', **idx_profile) as dst:
        dst.write(ndre.astype(np.float32), 1)

    # EVI (clipped to avoid unstable denominator artifacts)
    evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)
    evi_clipped = np.clip(evi, -1, 2.5)
    evi_path = f"{output_dir}/{scene_name}_evi.tif"
    with rasterio.open(evi_path, 'w', **idx_profile) as dst:
        dst.write(evi_clipped.astype(np.float32), 1)

    # Summary stats
    percent_masked = round(100 * cloud_mask.sum() / scl.size, 2)

    print(f"Processed {scene_name}: {percent_masked}% masked")
    print(f"  NDVI mean: {np.nanmean(ndvi):.4f}")
    print(f"  NDWI mean: {np.nanmean(ndwi):.4f}")
    print(f"  NDRE mean: {np.nanmean(ndre):.4f}")
    print(f"  EVI mean:  {np.nanmean(evi_clipped):.4f}")

    return {
        'base': base_path,
        'ndvi': ndvi_path,
        'ndwi': ndwi_path,
        'ndre': ndre_path,
        'evi': evi_path,
        'percent_masked': percent_masked
    }


if __name__ == "__main__":
    result = preprocess_scene(
        scene_path="data/raw/lumora_first_scene_v2.tif",
        output_dir="data/processed",
        scene_name="lumora_first_scene_v2test"
    )
    print(result)