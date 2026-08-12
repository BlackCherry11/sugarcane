import rasterio
import numpy as np

scene_path = "data/raw/lumora_first_scene_v2.tif"

with rasterio.open(scene_path) as src:
    print("Number of bands:", src.count)
    print("CRS:", src.crs)
    print("Shape:", src.shape)
    print("Band descriptions:", src.descriptions)

with rasterio.open(scene_path) as src:
    data = src.read()  # shape: (11, height, width) — all bands including SCL
    profile = src.profile

scl = data[-1]  # last band is SCL
reflectance = data[:-1]  # first 10 bands are reflectance

# Build cloud mask: True = bad pixel (cloud shadow, cloud, cirrus)
bad_classes = [3, 8, 9, 10]
cloud_mask = np.isin(scl, bad_classes)

print("Total pixels:", scl.size)
print("Masked (bad) pixels:", cloud_mask.sum())
print("Percent masked:", round(100 * cloud_mask.sum() / scl.size, 2), "%")

for cls, name in [(3, 'Cloud shadow'), (8, 'Cloud medium prob'), (9, 'Cloud high prob'), (10, 'Thin cirrus')]:
    count = (scl == cls).sum()
    print(f"{name} (class {cls}):", count, "pixels —", round(100*count/scl.size, 2), "%")

# Apply mask: set bad pixels to NaN across all reflectance bands
reflectance_masked = reflectance.astype(np.float32)  # convert to float so NaN works
for band_idx in range(reflectance_masked.shape[0]):
    reflectance_masked[band_idx][cloud_mask] = np.nan

print("Shape after masking:", reflectance_masked.shape)
print("NaN count in band 0 (B2):", np.isnan(reflectance_masked[0]).sum())

# Normalize: divide by 10,000 to get true reflectance (0-1 range)
reflectance_normalized = reflectance_masked / 10000.0

print("Min value (excluding NaN):", np.nanmin(reflectance_normalized))
print("Max value (excluding NaN):", np.nanmax(reflectance_normalized))
print("Mean value (excluding NaN):", np.nanmean(reflectance_normalized))

import os

os.makedirs("data/processed", exist_ok=True)

# Update profile for the new file: 10 bands (no SCL), float32, with NaN as nodata
out_profile = profile.copy()
out_profile.update({
    'count': 10,
    'dtype': 'float32',
    'nodata': np.nan
})

out_path = "data/processed/lumora_first_scene_preprocessed.tif"
with rasterio.open(out_path, 'w', **out_profile) as dst:
    dst.write(reflectance_normalized)
    dst.descriptions = ('B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12')

print("Saved to:", out_path)

with rasterio.open("data/processed/lumora_first_scene_preprocessed.tif") as src:
    print("Bands:", src.count)
    print("Dtype:", src.dtypes[0])
    print("CRS:", src.crs)
    print("Nodata:", src.nodata)

# NDVI = (NIR - Red) / (NIR + Red)
# Band order: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
red = reflectance_normalized[2]   # B4
nir = reflectance_normalized[6]   # B8

ndvi = (nir - red) / (nir + red)

print("NDVI min:", np.nanmin(ndvi))
print("NDVI max:", np.nanmax(ndvi))
print("NDVI mean:", np.nanmean(ndvi))

extreme_ndvi = (ndvi > 0.98).sum()
print("Pixels with NDVI > 0.98:", extreme_ndvi)
print("Percent of total:", round(100 * extreme_ndvi / ndvi.size, 4), "%")

ndvi_profile = profile.copy()
ndvi_profile.update({
    'count': 1,
    'dtype': 'float32',
    'nodata': np.nan
})

ndvi_out_path = "data/processed/lumora_first_scene_ndvi.tif"
with rasterio.open(ndvi_out_path, 'w', **ndvi_profile) as dst:
    dst.write(ndvi.astype(np.float32), 1)

print("Saved NDVI to:", ndvi_out_path)

# NDWI = (Green - NIR) / (Green + NIR)
green = reflectance_normalized[1]   # B3

ndwi = (green - nir) / (green + nir)

print("NDWI min:", np.nanmin(ndwi))
print("NDWI max:", np.nanmax(ndwi))
print("NDWI mean:", np.nanmean(ndwi))

ndwi_profile = profile.copy()
ndwi_profile.update({
    'count': 1,
    'dtype': 'float32',
    'nodata': np.nan
})

ndwi_out_path = "data/processed/lumora_first_scene_ndwi.tif"
with rasterio.open(ndwi_out_path, 'w', **ndwi_profile) as dst:
    dst.write(ndwi.astype(np.float32), 1)

print("Saved NDWI to:", ndwi_out_path)

# NDRE = (NIR_narrow - RedEdge) / (NIR_narrow + RedEdge)
red_edge = reflectance_normalized[3]   # B5
nir_narrow = reflectance_normalized[7] # B8A

ndre = (nir_narrow - red_edge) / (nir_narrow + red_edge)

print("NDRE min:", np.nanmin(ndre))
print("NDRE max:", np.nanmax(ndre))
print("NDRE mean:", np.nanmean(ndre))

ndre_profile = profile.copy()
ndre_profile.update({
    'count': 1,
    'dtype': 'float32',
    'nodata': np.nan
})

ndre_out_path = "data/processed/lumora_first_scene_ndre.tif"
with rasterio.open(ndre_out_path, 'w', **ndre_profile) as dst:
    dst.write(ndre.astype(np.float32), 1)

print("Saved NDRE to:", ndre_out_path)

# EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
blue = reflectance_normalized[0]   # B2

evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)

print("EVI min:", np.nanmin(evi))
print("EVI max:", np.nanmax(evi))
print("EVI mean:", np.nanmean(evi))

extreme_evi = ((evi > 1.5) | (evi < -1.5)).sum()
print("Pixels with |EVI| > 1.5:", extreme_evi)
print("Percent of total:", round(100 * extreme_evi / evi.size, 4), "%")

# Clip EVI to standard range (-1 to 2.5) to remove unstable denominator artifacts
evi_clipped = np.clip(evi, -1, 2.5)

print("EVI min (clipped):", np.nanmin(evi_clipped))
print("EVI max (clipped):", np.nanmax(evi_clipped))
print("EVI mean (clipped):", np.nanmean(evi_clipped))

evi_profile = profile.copy()
evi_profile.update({
    'count': 1,
    'dtype': 'float32',
    'nodata': np.nan
})

evi_out_path = "data/processed/lumora_first_scene_evi.tif"
with rasterio.open(evi_out_path, 'w', **evi_profile) as dst:
    dst.write(evi_clipped.astype(np.float32), 1)

print("Saved EVI to:", evi_out_path)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 8))
im = ax.imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
ax.set_title('NDVI - Lumora Study Area')
plt.colorbar(im, ax=ax, label='NDVI')
plt.savefig('data/processed/ndvi_preview.png', dpi=150, bbox_inches='tight')
print("Saved preview to data/processed/ndvi_preview.png")

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

im1 = axes[0].imshow(ndwi, cmap='RdYlBu', vmin=-1, vmax=1)
axes[0].set_title('NDWI - Lumora Study Area')
plt.colorbar(im1, ax=axes[0], label='NDWI', fraction=0.046)

im2 = axes[1].imshow(ndre, cmap='RdYlGn', vmin=-1, vmax=1)
axes[1].set_title('NDRE - Lumora Study Area')
plt.colorbar(im2, ax=axes[1], label='NDRE', fraction=0.046)

im3 = axes[2].imshow(evi_clipped, cmap='RdYlGn', vmin=-0.2, vmax=1)
axes[2].set_title('EVI - Lumora Study Area')
plt.colorbar(im3, ax=axes[2], label='EVI', fraction=0.046)

plt.tight_layout()
plt.savefig('data/processed/indices_preview.png', dpi=150, bbox_inches='tight')
print("Saved preview to data/processed/indices_preview.png")