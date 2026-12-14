"""Quick-look preview of a windowed NISAR GeoTIFF (no QGIS needed).

Crop type in the Mahonda AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:
    python scripts/preview_nisar.py [path/to/window.tif]

Writes a PNG to data/processed/previews/ showing HH and HV (dB), the hand-drawn AOI
polygon (red outline) and the factory location (yellow star).
"""
import sys, os

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer

path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/nisar/20261021_136_D_092.tif"
FACTORY_LON, FACTORY_LAT = 39.251233, -5.987273  # Mahonda factory (from Google Maps)

with rasterio.open(path) as src:
    hh, hv, _mask, inside = (src.read(i) for i in range(1, 5))
    b = src.bounds
    epsg = src.crs.to_epsg()
extent = (b.left, b.right, b.bottom, b.top)
fx, fy = Transformer.from_crs(4326, epsg, always_xy=True).transform(FACTORY_LON, FACTORY_LAT)

fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
for ax, arr, title in [(axes[0], hh, "HH (dB)"), (axes[1], hv, "HV (dB)")]:
    lo, hi = np.nanpercentile(arr, [2, 98])
    im = ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi, extent=extent, origin="upper")
    ax.contour(inside, levels=[0.5], colors="red", linewidths=1.2, origin="upper", extent=extent)
    ax.plot(fx, fy, marker="*", color="yellow", markeredgecolor="k", markersize=14, linestyle="")
    ax.set_title(f"{title}  |  2-98% stretch")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    plt.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle(os.path.basename(path) + "   (red = AOI polygon, star = factory)")
fig.tight_layout()

out_dir = "data/processed/previews"
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_preview.png")
fig.savefig(out, dpi=150)
print("wrote", out)