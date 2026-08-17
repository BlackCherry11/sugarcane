"""
Lumora - NDVI time-series animation across all 7 keeper scenes.
Renders each scene's NDVI with a consistent colorbar and date label,
stitches into a looping GIF. Scenes are NOT evenly spaced in time --
gaps reflect the ~87.5% discard rate documented in Week 5 findings.
Run with: python scripts/make_ndvi_animation.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import imageio.v2 as imageio
from datetime import datetime
import glob

NDVI_DIR = "data/processed/ndvi/"
OUTPUT_GIF = "docs/ndvi_timeseries.gif"
FRAME_DURATION = 2  # seconds per frame

# Fixed color scale across all frames so color = same NDVI value everywhere
VMIN, VMAX = -0.2, 1.0


def parse_date_from_filename(path):
    # Expects S2_YYYYMMDD.tif naming convention
    name = os.path.basename(path).replace(".tif", "")
    date_str = name.split("_")[1]
    return datetime.strptime(date_str, "%Y%m%d")


def render_frame(ndvi_path, date_obj):
    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1)
        nodata = src.nodata if src.nodata is not None else 0

    masked = np.ma.masked_where(ndvi == nodata, ndvi)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    cmap = plt.colormaps["RdYlGn"].copy()
    cmap.set_bad(color="white")  # nodata/cloud-masked -> white, not misleading color

    im = ax.imshow(masked, cmap=cmap, vmin=VMIN, vmax=VMAX)
    ax.set_title(date_obj.strftime("%B %d, %Y"), fontsize=16, fontweight="bold")
    ax.axis("off")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("NDVI", fontsize=10)

    fig.tight_layout()
    fig.canvas.draw()
    frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    width, height = fig.canvas.get_width_height(physical=True)
    frame = frame.reshape((height, width, 4))[:, :, :3]
    plt.close(fig)
    return frame


def main():
    ndvi_files = sorted(glob.glob(os.path.join(NDVI_DIR, "S2_*.tif")))
    if not ndvi_files:
        print(f"No NDVI files found in {NDVI_DIR}")
        return

    # Sort chronologically by parsed date, not filename string order
    dated_files = [(parse_date_from_filename(f), f) for f in ndvi_files]
    dated_files.sort(key=lambda x: x[0])

    print(f"Found {len(dated_files)} NDVI scenes:")
    for date_obj, f in dated_files:
        print(f"  {date_obj.strftime('%Y-%m-%d')} - {os.path.basename(f)}")

    frames = []
    for date_obj, f in dated_files:
        print(f"Rendering frame: {date_obj.strftime('%Y-%m-%d')}")
        frames.append(render_frame(f, date_obj))

    os.makedirs(os.path.dirname(OUTPUT_GIF), exist_ok=True)
    pil_frames = [Image.fromarray(f) for f in frames]
    duration_ms = int(FRAME_DURATION * 1000)
    pil_frames[0].save(
        OUTPUT_GIF,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"\nSaved animation: {OUTPUT_GIF}")


if __name__ == "__main__":
    main()