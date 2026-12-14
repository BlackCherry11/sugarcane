"""Read the Mahonda window from every NISAR GCOV radar scene that covers the whole area.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/batch_read_nisar.py                   # dry run: lists scenes, reads nothing
    python scripts/sugarcane/batch_read_nisar.py --run             # reads scenes that are not on disk yet
    python scripts/sugarcane/batch_read_nisar.py --run --upgrade   # also re-reads dates NASA has re-released

Output: data/processed/nisar_mahonda/<date>_<track>_<dir>_<frame>_<mode>.tif
    bands: 1 HH_dB, 2 HV_dB, 3 mask (raw NISAR validity mask), 4 in_polygon (1 = inside the hand-drawn AOI)
    manifest.csv in the same folder records the NASA release and product each file was read from.
Only dual-pol (DHDH) 10 m (mode 4005) scenes covering the whole AOI are used, because HV is the key
vegetation channel. Only the AOI window is read over the network, never the whole file. When a date
exists in more than one NASA release, the newest release is chosen. Files on disk are never replaced
unless --upgrade is given, so a routine run cannot silently change earlier dates.
Each file is written to a temporary name first, so an interrupted read never leaves a half-written scene.
"""
import argparse
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import (MAHONDA_AOI_BOUNDS, MAHONDA_AOI_POLYGON, NISAR_DIR, NISAR_MANIFEST, NISAR_START,
                    release_rank, reproject, scene_name, short_release)

MAX_PIXELS = 20_000_000   # safety guard per scene
MIN_COVER = 0.999         # scene footprint must cover the whole AOI rectangle
MAX_RESULTS = 5000
BLOCK = 8 * 2**20         # read the remote file in 8 MB blocks (far fewer requests than the default)


def find_scenes():
    """All usable scenes in NASA's catalogue: {file name: {release: scene}}."""
    import asf_search as asf
    from shapely.geometry import box, shape

    aoi = box(*MAHONDA_AOI_BOUNDS)
    results = asf.geo_search(intersectsWith=aoi.wkt, dataset=asf.DATASET.NISAR,
                             processingLevel="GCOV", start=NISAR_START, maxResults=MAX_RESULTS)
    if len(results) >= MAX_RESULTS:
        raise SystemExit("The catalogue search hit its cap, so the list is incomplete. Raise MAX_RESULTS.")
    found = defaultdict(dict)
    for r in results:
        p = r.properties
        track, direction, frame, mode, pol = p["fileID"].split("_")[5:10]
        if pol != "DHDH" or mode != "4005":
            continue
        if shape(r.geometry).intersection(aoi).area / aoi.area < MIN_COVER:
            continue
        m = re.search(r"/(NISAR_L2_[A-Z0-9_]+)/", p["url"])
        s = dict(date=p["startTime"][:10].replace("-", ""), track=track, direction=direction,
                 frame=frame, mode=mode, url=p["url"], product=p["fileID"],
                 release=m.group(1) if m else "unknown")
        found[scene_name(s)][s["release"]] = s
    return found


def load_manifest():
    if NISAR_MANIFEST.exists():
        return pd.read_csv(NISAR_MANIFEST, dtype=str).set_index("file")
    return pd.DataFrame(columns=["release", "product", "read_utc"]).rename_axis("file")


def to_db(a):
    return 10 * np.log10(np.where(np.isfinite(a) & (a > 0), a, np.nan))


_logged_in = False


def read_scene(s, out):
    """Read the AOI window of one scene into `out`. Runs in a worker process."""
    global _logged_in
    import earthaccess
    import h5py
    import rasterio
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import Polygon

    if not _logged_in:
        earthaccess.login(strategy="netrc")  # uses the saved NASA Earthdata login in ~/.netrc
        _logged_in = True
    t0 = time.time()
    W, S, E, N = MAHONDA_AOI_BOUNDS
    f = earthaccess.open([s["url"]], show_progress=False,
                         open_kwargs={"cache_type": "blockcache", "block_size": BLOCK})[0]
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
            return "partial", time.time() - t0
        ix = np.where((x >= min(xs)) & (x <= max(xs)))[0]
        iy = np.where((y >= min(ys)) & (y <= max(ys)))[0]
        i0, i1, j0, j1 = ix[0], ix[-1] + 1, iy[0], iy[-1] + 1
        if (i1 - i0) * (j1 - j0) > MAX_PIXELS:
            raise RuntimeError(f"window larger than expected: {j1 - j0} x {i1 - i0}")
        hh = g["HHHH"][j0:j1, i0:i1]
        hv = g["HVHV"][j0:j1, i0:i1]
        mask = g["mask"][j0:j1, i0:i1]

    # Assumes x/y are pixel centres (a half-pixel shift is negligible at this scale).
    transform = from_origin(x[i0] - dx / 2, y[j0] - dy / 2, dx, -dy)
    poly_proj = reproject(Polygon(MAHONDA_AOI_POLYGON), tf)
    inside = rasterize([(poly_proj, 1)], out_shape=hh.shape, transform=transform, fill=0, dtype="uint8")
    tmp = out.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", driver="GTiff", height=j1 - j0, width=i1 - i0, count=4,
                       dtype="float32", crs=f"EPSG:{epsg}", transform=transform, nodata=np.nan) as dst:
        bands = [(to_db(hh), "HH_dB"), (to_db(hv), "HV_dB"), (mask, "mask"), (inside, "in_polygon")]
        for i, (arr, desc) in enumerate(bands, start=1):
            dst.write(arr.astype("float32"), i)
            dst.set_band_description(i, desc)
        dst.update_tags(date=s["date"], track=s["track"], direction=s["direction"], frame=s["frame"],
                        mode=s["mode"], release=s["release"], product=s["product"],
                        crop_assumption="sugarcane (unconfirmed)")
    os.replace(tmp, out)
    return f"written {j1 - j0}x{i1 - i0}", time.time() - t0


def main(run=False, upgrade=False, workers=3):
    found = find_scenes()
    manifest = load_manifest()
    on_disk = {p.name for p in NISAR_DIR.glob("*.tif") if not p.name.endswith(".part.tif")}

    # Files read before the manifest existed: record their release when the catalogue leaves no doubt.
    for name in sorted(on_disk - set(manifest.index)):
        releases = found.get(name, {})
        if len(releases) == 1:
            s = next(iter(releases.values()))
            manifest.loc[name] = [s["release"], s["product"], ""]

    todo, newer = [], []
    for name, releases in sorted(found.items()):
        best = max(releases.values(), key=lambda s: release_rank(s["release"]))
        if name not in on_disk:
            todo.append(best)
        elif name not in manifest.index or release_rank(best["release"]) > release_rank(manifest.loc[name, "release"]):
            newer.append(best)
    if upgrade:
        todo += newer

    by_pass = defaultdict(list)
    for name, releases in found.items():
        best = max(releases.values(), key=lambda s: release_rank(s["release"]))
        by_pass[(best["track"], best["direction"], best["frame"])].append(f"{best['date']} {short_release(best['release'])}")
    print(f"{len(found)} usable scenes in the catalogue, {len(on_disk)} on disk")
    for (track, direction, frame), items in sorted(by_pass.items()):
        print(f"  track {track} {direction} frame {frame}: {len(items)} dates, {sorted(items)[0]} to {sorted(items)[-1]}")
    print(f"{len(todo)} to read:", ", ".join(f"{s['date']} {s['direction']} ({short_release(s['release'])})" for s in todo) or "none")
    if newer and not upgrade:
        print(f"{len(newer)} scene(s) on disk have a newer NASA release; re-run with --upgrade to re-read them:")
        for s in newer:
            print(f"  {scene_name(s)} -> {short_release(s['release'])}")

    if run and todo:
        NISAR_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(read_scene, s, NISAR_DIR / scene_name(s)): s for s in todo}
            for k, job in enumerate(as_completed(jobs), 1):
                s = jobs[job]
                label = f"[{k}/{len(todo)}] {s['date']} track {s['track']} {s['direction']}"
                try:
                    status, secs = job.result()
                except Exception as e:  # keep going; report at the end
                    failures.append((label, repr(e)))
                    print(f"{label}: FAILED {e!r}", flush=True)
                    continue
                if status.startswith("written"):
                    manifest.loc[scene_name(s)] = [s["release"], s["product"],
                                                   datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")]
                print(f"{label}: {status} ({secs:.0f}s)", flush=True)
        for label, err in failures:
            print("FAILED:", label, err)
    elif not run:
        print("Dry run only. Re-run with --run to read these windows.")

    if run and len(manifest):
        manifest.sort_index().to_csv(NISAR_MANIFEST)
    return todo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="store_true", help="read the windows (default: dry run)")
    ap.add_argument("--upgrade", action="store_true", help="also re-read dates that NASA has re-released")
    ap.add_argument("--workers", type=int, default=3, help="scenes read in parallel (default 3)")
    a = ap.parse_args()
    main(run=a.run, upgrade=a.upgrade, workers=a.workers)
