"""Radar check of bare-ground patches, and new bare ground since June from radar.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/radar_check_patches.py           # needs the NISAR tiles on disk
    python scripts/sugarcane/radar_check_patches.py --no-s2   # skip the Earth Engine cross-check

Part 1 adds radar to the Sentinel-2 patches from bare_ground_patches.py. It takes the median HV and HH
over the patch, averaged across both passes, for the first three and the last three radar dates. Then
it gives each patch a hint:
  building      HH >= BUILT_HH dB: walls and roofs bounce the signal straight back
  bare or pit   HV <= BARE_HV dB: little plant structure left (cane fields sit around -16 dB)
  vegetated?    otherwise: radar still sees plants; the photo flag may be wrong
Part 2 finds ground that radar says went bare after June. HV must fall by at least DROP_DB between
the first three and last three dates on BOTH passes, and the last three dates must be below BARE_HV.
The scan covers land outside the fields plus a 30 m margin, because a harvest makes the same drop
inside a field. With Earth Engine, each spot also gets its Sentinel-2 NDVI for the latest quarter.
A spot counts as "both agree" when that NDVI is below 0.3.

Output (data/processed/dashboard/):
  mahonda_bare_patches_radar.csv   Sentinel-2 patches with hv_first, hv_last, hh_last, radar_hint
  mahonda_radar_new_bare.csv       new bare spots since June: area_ha, drop_db, hv_last, hh_last,
                                   ndvi_last_quarter, both_agree, lat, lon
"""
import argparse
from datetime import date

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, UTM_EPSG, load_fields, nisar_files, parse_scene_name

BUILT_HH = -8.0    # HH at or above this: likely buildings
BARE_HV = -20.0    # HV at or below this: bare ground, pit or water
DROP_DB = 3.0      # HV fall needed on both passes for a new bare spot
MIN_PIXELS = 5     # smallest new spot: 5 connected 10 m pixels
MARGIN_M = 30      # land this close to a field is left out of part 2
PATCHES_GEOJSON = DASHBOARD_DIR / "mahonda_bare_patches.geojson"
OUT_PATCHES = DASHBOARD_DIR / "mahonda_bare_patches_radar.csv"
OUT_NEW = DASHBOARD_DIR / "mahonda_radar_new_bare.csv"


def load_radar():
    """HH and HV (dB) per pass as {'A'|'D': array[date, 2, row, col]}, the dates and the grid."""
    import rasterio

    by = {"A": {}, "D": {}}
    for f in nisar_files():
        s = parse_scene_name(f)
        with rasterio.open(f) as src:
            a = src.read([1, 2]).astype("float32")
            valid = src.read(3) > 0
            transform, shape = src.transform, src.shape
        a[:, ~valid] = np.nan
        by[s["direction"]][s["date"]] = a
    dates = sorted(set(by["A"]) & set(by["D"]))
    return {p: np.stack([by[p][d] for d in dates]) for p in "AD"}, dates, transform, shape


def smooth(a):
    """3 x 3 mean that ignores gaps, to calm radar speckle."""
    from scipy import ndimage

    ok = np.isfinite(a)
    num = ndimage.uniform_filter(np.where(ok, a, 0), 3)
    den = ndimage.uniform_filter(ok.astype("float32"), 3)
    return np.where(den > 0, num / np.maximum(den, 1e-6), np.nan)


def window_mean(x, sl):
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack([smooth(i) for i in x[sl]]), axis=0)


def check_patches(radar, transform, shape):
    import geopandas as gpd
    import rasterio.features as rf

    g = gpd.read_file(PATCHES_GEOJSON).to_crs(UTM_EPSG)
    lab = rf.rasterize(((geom, int(i)) for geom, i in zip(g.geometry, g.patch_id)),
                       out_shape=shape, transform=transform)
    both = (radar["A"] + radar["D"]) / 2               # [date, band, row, col]
    rows = []
    for pid in g.patch_id:
        m = lab == pid
        if not m.any():                                # thinner than one radar pixel
            rows.append({"patch_id": pid, "radar_hint": "too small"})
            continue
        with np.errstate(all="ignore"):
            hh = np.nanmedian(both[:, 0][:, m], axis=1)
            hv = np.nanmedian(both[:, 1][:, m], axis=1)
        hv_first, hv_last, hh_last = np.nanmean(hv[:3]), np.nanmean(hv[-3:]), np.nanmean(hh[-3:])
        hint = "building" if hh_last >= BUILT_HH else "bare or pit" if hv_last <= BARE_HV else "vegetated?"
        rows.append({"patch_id": pid, "hv_first": round(float(hv_first), 1), "hv_last": round(float(hv_last), 1),
                     "hh_last": round(float(hh_last), 1), "radar_hint": hint})
    t = pd.DataFrame(g.drop(columns="geometry")).merge(pd.DataFrame(rows), on="patch_id")
    t.to_csv(OUT_PATCHES, index=False)
    print(f"{len(t)} patches:", t.radar_hint.value_counts().to_dict())
    return t


def new_bare(radar, dates, transform, shape):
    import pyproj
    import rasterio.features as rf
    from scipy import ndimage

    hv_a, hv_d = radar["A"][:, 1], radar["D"][:, 1]
    drop = np.minimum(window_mean(hv_a, slice(0, 3)) - window_mean(hv_a, slice(-3, None)),
                      window_mean(hv_d, slice(0, 3)) - window_mean(hv_d, slice(-3, None)))
    hv_last = (window_mean(hv_a, slice(-3, None)) + window_mean(hv_d, slice(-3, None))) / 2
    hh_last = window_mean((radar["A"][:, 0] + radar["D"][:, 0]) / 2, slice(-3, None))
    fields = load_fields(shrink=False)
    near = rf.rasterize(((g, 1) for g in fields.buffer(MARGIN_M)), out_shape=shape, transform=transform) > 0
    flag = (drop >= DROP_DB) & (hv_last <= BARE_HV) & ~near
    lab, n = ndimage.label(flag, np.ones((3, 3)))
    to_ll = pyproj.Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
    rows = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < MIN_PIXELS:
            continue
        r, c = np.where(m)
        x, y = transform * (c.mean() + 0.5, r.mean() + 0.5)
        lon, lat = to_ll.transform(x, y)
        rows.append({"area_ha": m.sum() / 100, "drop_db": round(float(drop[m].mean()), 1),
                     "hv_last": round(float(hv_last[m].mean()), 1), "hh_last": round(float(hh_last[m].mean()), 1),
                     "x": x, "y": y, "lat": round(lat, 6), "lon": round(lon, 6)})
    t = pd.DataFrame(rows, columns=["area_ha", "drop_db", "hv_last", "hh_last", "x", "y", "lat", "lon"])
    print(f"radar {dates[0]}-{dates[2]} vs {dates[-3]}-{dates[-1]}: {len(t)} new bare spots outside the fields")
    return t.sort_values("area_ha", ascending=False).reset_index(drop=True)


def add_s2(t):
    """Sentinel-2 NDVI of the latest quarter (median, 30 m around each spot)."""
    import ee

    from bare_ground_patches import quarterly_composites, quarters
    from config import GEE_PROJECT_ID
    ee.Initialize(project=GEE_PROJECT_ID)
    today = date.today()
    q = quarters(pd.Timestamp(today) - pd.Timedelta(days=1), today.isoformat())
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([x, y], f"EPSG:{UTM_EPSG}").buffer(30), {"i": i})
                                for i, (x, y) in enumerate(zip(t.x, t.y))])
    img = quarterly_composites(pts.geometry(), q)[0].select("ndvi")
    got = img.reduceRegions(pts, ee.Reducer.median(), 10, f"EPSG:{UTM_EPSG}").getInfo()["features"]
    nd = {f["properties"]["i"]: f["properties"].get("median") for f in got}
    t["ndvi_last_quarter"] = [None if nd.get(i) is None else round(nd[i], 2) for i in range(len(t))]
    t["both_agree"] = t.ndvi_last_quarter.lt(0.3)
    print(f"Sentinel-2 {q[0][0]} agrees (NDVI < 0.3) at {int(t.both_agree.sum())} of {len(t)}")
    return t


def main(use_s2=True):
    radar, dates, transform, shape = load_radar()
    if PATCHES_GEOJSON.exists():
        check_patches(radar, transform, shape)
    else:
        print(f"{PATCHES_GEOJSON.name} not found: run bare_ground_patches.py first for part 1")
    t = new_bare(radar, dates, transform, shape)
    if use_s2 and len(t):
        t = add_s2(t)
    t.drop(columns=["x", "y"]).to_csv(OUT_NEW, index=False)
    print(t.drop(columns=["x", "y"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-s2", action="store_true", help="skip the Sentinel-2 cross-check (no Earth Engine)")
    main(not ap.parse_args().no_s2)
