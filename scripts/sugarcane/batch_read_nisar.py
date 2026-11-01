"""Batch-read the Mahonda AOI window from every full-coverage NISAR GCOV scene.

Crop type in this AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:
    python scripts/batch_read_nisar.py          # dry run: lists what would be read, reads nothing
    python scripts/batch_read_nisar.py --run    # reads the windows and writes one GeoTIFF per scene

Output: data/processed/nisar_mahonda/<date>_<track>_<dir>_<frame>_<mode>.tif
    bands: 1 HH_dB, 2 HV_dB, 3 mask (raw NISAR validity mask), 4 in_polygon (1 = inside the hand-drawn AOI)
Resumable: scenes whose output file already exists are skipped.
Only dual-pol (DHDH) scenes are read, because HV is the key vegetation channel.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from collections import defaultdict

import numpy as np
import asf_search as asf
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform as shp_transform

from config import MAHONDA_AOI_BOUNDS, MAHONDA_AOI_POLYGON

OUT_DIR = "data/processed/nisar_mahonda"
MAX_PIXELS = 20_000_000   # safety guard per scene
MIN_COVER = 0.999         # scene footprint must cover the whole AOI square
RUN = "--run" in sys.argv

W, S, E, N = MAHONDA_AOI_BOUNDS
aoi = box(W, S, E, N)
print(f"AOI bounds (W,S,E,N): {MAHONDA_AOI_BOUNDS}  ~{(E - W) * 110.7:.1f} km wide x {(N - S) * 110.6:.1f} km tall")

# ---- find scenes that fully cover the AOI -------------------------------------------------
results = asf.geo_search(
    intersectsWith=aoi.wkt,
    dataset=asf.DATASET.NISAR,
    processingLevel="GCOV",
    start="2026-06-17",  # calibrated L-band data starts here
    maxResults=1000,
)
print(len(results), "GCOV products intersect the AOI")

scenes, seen = [], set()
for r in results:
    p = r.properties
    parts = p["fileID"].split("_")
    cover = shape(r.geometry).intersection(aoi).area / aoi.area
    if cover < MIN_COVER or p["url"] in seen:
        continue
    seen.add(p["url"])
    scenes.append(dict(
        url=p["url"], date=p["startTime"][:10].replace("-", ""),
        track=parts[5], direction=parts[6], frame=parts[7], mode=parts[8], pol=parts[9],
    ))

readable = [s for s in scenes if s["pol"] == "DHDH" and s["mode"] == "4005"]  # 10 m products only
skipped_pol = [s for s in scenes if s["pol"] != "DHDH"]

groups = defaultdict(list)
for s in readable:
    groups[(s["track"], s["direction"], s["frame"], s["mode"])].append(s["date"])
print(f"\n{len(readable)} dual-pol scenes fully cover the AOI:")
for (track, direction, frame, mode), dates in sorted(groups.items()):
    print(f"  track {track} {direction} frame {frame} mode {mode}: {len(dates)} dates")
    print("     ", sorted(dates))
if skipped_pol:
    print(f"\nSkipping {len(skipped_pol)} scene(s) without HV (single-pol):")
    for s in skipped_pol:
        print(f"  {s['date']} track {s['track']} {s['direction']} frame {s['frame']} mode {s['mode']} ({s['pol']})")

if not RUN:
    print("\nDry run only. Re-run with --run to read these windows.")
    sys.exit(0)

# ---- read the windows ---------------------------------------------------------------------
import earthaccess, h5py, rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from pyproj import Transformer

earthaccess.login(persist=True)
os.makedirs(OUT_DIR, exist_ok=True)


def to_db(a):
    return 10 * np.log10(np.where(np.isfinite(a) & (a > 0), a, np.nan))


def read_scene(s):
    out = os.path.join(OUT_DIR, f"{s['date']}_{s['track']}_{s['direction']}_{s['frame']}_{s['mode']}.tif")
    if os.path.exists(out):
        return "exists"
    f = earthaccess.open([s["url"]])[0]
    with h5py.File(f, "r") as h:
        g = h["science/LSAR/GCOV/grids/frequencyA"]
        epsg = int(g["projection"][()])
        x, y = g["xCoordinates"][:], g["yCoordinates"][:]
        dx, dy = float(g["xCoordinateSpacing"][()]), float(g["yCoordinateSpacing"][()])
        if not (dx > 0 and dy < 0):
            raise RuntimeError(f"unexpected axis directions dx={dx} dy={dy}")
        tf = Transformer.from_crs(4326, epsg, always_xy=True)
        xs, ys = zip(*[tf.transform(lon, lat) for lon, lat in [(W, S), (W, N), (E, S), (E, N)]])
        if not (x.min() <= min(xs) and x.max() >= max(xs) and y.min() <= min(ys) and y.max() >= max(ys)):
            return "partial"
        ix = np.where((x >= min(xs)) & (x <= max(xs)))[0]
        iy = np.where((y >= min(ys)) & (y <= max(ys)))[0]
        i0, i1, j0, j1 = ix[0], ix[-1] + 1, iy[0], iy[-1] + 1
        if (i1 - i0) * (j1 - j0) > MAX_PIXELS:
            raise RuntimeError(f"window larger than expected: {j1 - j0} x {i1 - i0}")
        hh = g["HHHH"][j0:j1, i0:i1]
        hv = g["HVHV"][j0:j1, i0:i1]
        mask = g["mask"][j0:j1, i0:i1]

    hh_db, hv_db = to_db(hh), to_db(hv)
    # Assumes x/y are pixel centres (a half-pixel shift is negligible at this scale).
    transform = from_origin(x[i0] - dx / 2, y[j0] - dy / 2, dx, -dy)
    poly_proj = shp_transform(tf.transform, Polygon(MAHONDA_AOI_POLYGON))
    inside = rasterize([(poly_proj, 1)], out_shape=hh.shape, transform=transform,
                       fill=0, dtype="uint8")
    with rasterio.open(out, "w", driver="GTiff", height=j1 - j0, width=i1 - i0, count=4,
                       dtype="float32", crs=f"EPSG:{epsg}", transform=transform,
                       nodata=np.nan) as dst:
        for i, (arr, desc) in enumerate(
            [(hh_db, "HH_dB"), (hv_db, "HV_dB"), (mask, "mask"), (inside, "in_polygon")], start=1
        ):
            dst.write(arr.astype("float32"), i)
            dst.set_band_description(i, desc)
        dst.update_tags(date=s["date"], track=s["track"], direction=s["direction"],
                        frame=s["frame"], mode=s["mode"],
                        crop_assumption="sugarcane (unconfirmed)")
    return f"written {j1 - j0}x{i1 - i0}"


tally = defaultdict(int)
failures = []
for k, s in enumerate(sorted(readable, key=lambda d: (d["track"], d["direction"], d["frame"], d["date"])), 1):
    label = f"[{k}/{len(readable)}] {s['date']} track {s['track']} {s['direction']} frame {s['frame']}"
    t0 = time.time()
    try:
        status = read_scene(s)
    except Exception as e:  # keep going; report at the end
        status = "FAILED"
        failures.append((label, repr(e)))
    tally[status.split()[0]] += 1
    print(f"{label}: {status} ({time.time() - t0:.0f}s)")

print("\nSummary:", dict(tally))
for label, err in failures:
    print("FAILED:", label, err)