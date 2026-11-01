"""Read only the Mahonda pilot AOI from one NISAR GCOV scene (no full download).

Crop type in this AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:
    python scripts/read_nisar_window.py              # newest track-136 scene used so far
    python scripts/read_nisar_window.py <scene .h5 URL>

Output: data/processed/nisar/<date>_<track>_<dir>_<frame>.tif with 4 bands:
    1 HH_dB, 2 HV_dB, 3 mask (raw NISAR validity mask), 4 in_polygon (1 = inside the hand-drawn AOI)
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import earthaccess, h5py, rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from pyproj import Transformer
from shapely.geometry import Polygon
from shapely.ops import transform as shp_transform

from config import MAHONDA_AOI_BOUNDS, MAHONDA_AOI_POLYGON

DEFAULT_URL = (
    "https://nisar.asf.earthdatacloud.nasa.gov/NISAR/NISAR_L2_GCOV_PROVISIONAL_V1/"
    "NISAR_L2_PR_GCOV_033_136_D_092_4005_DHDH_A_20261021T153804_20261021T153839_P05023_N_F_J_001/"
    "NISAR_L2_PR_GCOV_033_136_D_092_4005_DHDH_A_20261021T153804_20261021T153839_P05023_N_F_J_001.h5"
)
URL = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
MAX_PIXELS = 20_000_000  # safety guard

W, S, E, N = MAHONDA_AOI_BOUNDS

name = os.path.basename(URL)
date = re.search(r"_(\d{8})T\d{6}_", name).group(1)
parts = name.split("_")
track, direction, frame = parts[5], parts[6], parts[7]
OUT = f"data/processed/nisar/{date}_{track}_{direction}_{frame}.tif"

earthaccess.login(persist=True)  # asks once, then saves to ~/.netrc
f = earthaccess.open([URL])[0]


def txt(h, p):
    v = h[p][()]
    return v.decode() if isinstance(v, bytes) else v


with h5py.File(f, "r") as h:
    base = "science/LSAR/GCOV/"
    g = h[base + "grids/frequencyA"]
    epsg = int(g["projection"][()])
    x, y = g["xCoordinates"][:], g["yCoordinates"][:]
    dx, dy = float(g["xCoordinateSpacing"][()]), float(g["yCoordinateSpacing"][()])
    print("EPSG:", epsg, "| spacing:", dx, dy)
    assert dx > 0 and dy < 0, "unexpected axis directions; stop and send me this output"

    tf = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = zip(*[tf.transform(lon, lat) for lon, lat in [(W, S), (W, N), (E, S), (E, N)]])

    # The scene must cover the whole AOI square, not just clip a corner of it.
    covered = (x.min() <= min(xs) and x.max() >= max(xs)
               and y.min() <= min(ys) and y.max() >= max(ys))
    if not covered:
        sys.exit("This scene only partly covers the AOI square (frame edge). Skipping: " + name)

    ix = np.where((x >= min(xs)) & (x <= max(xs)))[0]
    iy = np.where((y >= min(ys)) & (y <= max(ys)))[0]
    i0, i1, j0, j1 = ix[0], ix[-1] + 1, iy[0], iy[-1] + 1
    npx = (i1 - i0) * (j1 - j0)
    print(f"window: {j1 - j0} rows x {i1 - i0} cols = {npx / 1e6:.2f} M pixels")
    assert npx < MAX_PIXELS, "window larger than expected; stop and send me this output"

    hh = g["HHHH"][j0:j1, i0:i1]
    hv = g["HVHV"][j0:j1, i0:i1]
    mask = g["mask"][j0:j1, i0:i1]

    for label, p in [
        ("dB formula", base + "metadata/ceosAnalysisReadyData/outputBackscatterDecibelConversionFormula"),
        ("normalization", base + "metadata/processingInformation/parameters/rtc/outputBackscatterNormalizationConvention"),
        ("expression", base + "metadata/processingInformation/parameters/rtc/outputBackscatterExpressionConvention"),
        ("pass direction", "science/LSAR/identification/orbitPassDirection"),
        ("look direction", "science/LSAR/identification/lookDirection"),
        ("freqA center (Hz)", base + "metadata/sourceData/swaths/frequencyA/centerFrequency"),
        ("freqB center (Hz)", base + "metadata/sourceData/swaths/frequencyB/centerFrequency"),
    ]:
        print(f"{label}: {txt(h, p)}")


def to_db(a):
    return 10 * np.log10(np.where(np.isfinite(a) & (a > 0), a, np.nan))


hh_db, hv_db = to_db(hh), to_db(hv)

# Assumes x/y are pixel centres (a half-pixel shift is negligible at this scale).
west, top = x[i0] - dx / 2, y[j0] - dy / 2
transform = from_origin(west, top, dx, -dy)

# Rasterize the hand-drawn polygon onto the same grid (1 = inside).
poly_proj = shp_transform(tf.transform, Polygon(MAHONDA_AOI_POLYGON))
inside = rasterize([(poly_proj, 1)], out_shape=hh.shape, transform=transform,
                   fill=0, dtype="uint8")
print("fraction of window inside polygon:", round(float(inside.mean()), 3))

for label, a in [("HH", hh_db), ("HV", hv_db)]:
    print(label, "dB valid:", round(float(np.isfinite(a).mean()), 3),
          "| p5/p50/p95:", np.round(np.nanpercentile(a, [5, 50, 95]), 1))
vals, counts = np.unique(mask, return_counts=True)
print("mask values:", dict(zip(vals.tolist(), counts.tolist())))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with rasterio.open(OUT, "w", driver="GTiff", height=j1 - j0, width=i1 - i0, count=4,
                   dtype="float32", crs=f"EPSG:{epsg}", transform=transform,
                   nodata=np.nan) as dst:
    for i, (arr, desc) in enumerate(
        [(hh_db, "HH_dB"), (hv_db, "HV_dB"), (mask, "mask"), (inside, "in_polygon")], start=1
    ):
        dst.write(arr.astype("float32"), i)
        dst.set_band_description(i, desc)
print("wrote", OUT)