"""Burned ground (fire scars) since the start of the season, from Sentinel-2.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/fire_scars.py                    # since 2026-06-01
    python scripts/sugarcane/fire_scars.py --start 2026-01-01

A fresh burn turns ground dark in near infrared and leaves it relatively bright in shortwave infrared.
So the Normalised Burn Ratio, NBR = (B8 - B12) / (B8 + B12), falls sharply. Bare soil from a harvest
or a pit also lowers NBR, but stays bright in near infrared, which is how the two are told apart.
For every clear Sentinel-2 photo since --start:
  before  = median of the clear photos 5 to 45 days earlier
  burned  = before NBR - photo NBR >= DNBR (a moderate burn or worse)
            AND photo near-infrared reflectance < DARK_NIR and photo NBR < MAX_NBR (charred, not
            bare or wet soil)
            AND before NDVI >= 0.3 (something was there to burn)
Clouds are masked with the scene classification and with s2cloudless, and everything within
CLOUD_BUFFER_M of a cloud is left out, because shadows and haze at cloud edges look like burns.
A pixel counts as burned when at least MIN_PHOTOS clear photos show it, and keeps the date of the
first one. Burned pixels are grouped into
patches of MIN_PIXELS or more. Each patch is checked against NASA FIRMS hot spots (MODIS, 1 km)
within 2 km and 3 days of that date, as independent support.
Cane is often burned on purpose just before harvest, so a scar inside a field may be planned. The
harvest schedule tells planned burns apart from accidents or arson. A scar outside the fields is a
bush or grass fire.

Output: data/processed/dashboard/mahonda_fire_scars.csv and .geojson
  patch_id, area_ha, burned_on (first photo showing the scar), field_id (0 = outside), share_in_fields,
  dnbr (strongest), hotspot (FIRMS fire within 2 km and 3 days), lat, lon
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, MAHONDA_AOI_BOUNDS, UTM_EPSG, load_fields

DNBR = 0.27
DARK_NIR = 0.18      # surface reflectance in B8 (after scaling by 1e-4)
MAX_NBR = -0.05      # char: NBR below this in the photo (wet soil sits around 0)
MIN_PHOTOS = 2       # a real scar lasts weeks, so it must show in at least two clear photos
CLOUD_PROB = 40      # s2cloudless probability above this counts as cloud
CLOUD_BUFFER_M = 200
MIN_PIXELS = 5
START = "2026-06-01"
OUT_CSV = DASHBOARD_DIR / "mahonda_fire_scars.csv"
OUT_GEOJSON = DASHBOARD_DIR / "mahonda_fire_scars.geojson"


def photo_stack(region, start):
    """Per clear photo since 50 days before start: dates and int16 arrays of NBR, NDVI (x1000) and B8,
    with -32768 where cloudy, on the radar window's 10 m grid. The cloud test and buffer run on
    Earth Engine; the burn test runs here, which is much faster than doing it all remotely."""
    import ee
    import pyproj

    t0 = ee.Date(start).advance(-50, "day")
    t_end = ee.Date(pd.Timestamp.today().strftime("%Y-%m-%d")).advance(1, "day")
    ids = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(t0, t_end)
           .sort("system:time_start").aggregate_array("system:index").getInfo())

    def prep(i, use_prob=True):
        img = ee.Image(f"COPERNICUS/S2_SR_HARMONIZED/{i}")
        scl = img.select("SCL")
        cloudy = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
        if use_prob:
            cloudy = cloudy.Or(ee.Image(f"COPERNICUS/S2_CLOUD_PROBABILITY/{i}").select("probability").gt(CLOUD_PROB))
        # Shadows and haze spill past the cloud mask and look like fresh burns: keep well clear of clouds
        clear = cloudy.focalMax(CLOUD_BUFFER_M, "circle", "meters").Not().And(scl.neq(1)).And(scl.neq(6))
        out = (img.normalizedDifference(["B8", "B12"]).multiply(1000)
               .addBands(img.normalizedDifference(["B8", "B4"]).multiply(1000)).addBands(img.select("B8"))
               .rename(["nbr", "ndvi", "nir"]).round().toInt16())
        return out.updateMask(clear).unmask(-32768)

    w, s, e, n = MAHONDA_AOI_BOUNDS
    t = pyproj.Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    xs, ys = t.transform([w, e, w, e], [s, s, n, n])
    x0, y1 = np.floor(min(xs) / 10) * 10, np.ceil(max(ys) / 10) * 10
    W, H = int(np.ceil((max(xs) - x0) / 10)), int(np.ceil((y1 - min(ys)) / 10))
    grid = {"dimensions": {"width": W, "height": H}, "crsCode": f"EPSG:{UTM_EPSG}",
            "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": float(x0), "shearY": 0, "scaleY": -10,
                                "translateY": float(y1)}}

    def fetch(i):
        try:
            a = ee.data.computePixels({"expression": prep(i), "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        except ee.EEException:       # no s2cloudless image for this photo: scene classification only
            a = ee.data.computePixels({"expression": prep(i, False), "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        return np.stack([a["nbr"], a["ndvi"], a["nir"]])

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as pool:
        arrays = list(pool.map(fetch, ids))
    stack, kept = [], []
    for i, a in zip(ids, arrays):
        if (a[0] != -32768).mean() < 0.05:              # almost all cloud
            continue
        stack.append(a)
        kept.append(f"{i[:4]}-{i[4:6]}-{i[6:8]}")       # ids start with the photo date, e.g. 20260716T...
    return kept, np.stack(stack), (x0, y1)


def burn_map(days, stack, start):
    """first burn date index (-1 none), photos showing it, strongest dNBR."""
    days = pd.to_datetime(days)
    ok = stack[:, 0] != -32768
    nbr = np.where(ok, stack[:, 0] / 1000, np.nan)
    ndvi = np.where(ok, stack[:, 1] / 1000, np.nan)
    nir = np.where(ok, stack[:, 2] / 1e4, np.nan)
    T = len(days)
    first = np.full(nbr.shape[1:], -1)
    seen = np.zeros(nbr.shape[1:], int)
    best = np.zeros(nbr.shape[1:])
    for i in range(T):
        if days[i] < pd.Timestamp(start):
            continue
        prior = (days >= days[i] - pd.Timedelta(days=45)) & (days <= days[i] - pd.Timedelta(days=5))
        if not prior.any():
            continue
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b_nbr = np.nanmedian(nbr[prior], axis=0)
            b_ndvi = np.nanmedian(ndvi[prior], axis=0)
        dnbr = b_nbr - nbr[i]
        hit = (dnbr >= DNBR) & (nir[i] < DARK_NIR) & (nbr[i] < MAX_NBR) & (b_ndvi >= 0.3)
        hit &= np.isfinite(dnbr)
        first[(first < 0) & hit] = i
        seen += hit
        best = np.where(hit, np.maximum(best, dnbr), best)
    return first, seen, best


def patches(days, first, seen, best, origin, start):
    """Patches of pixels seen burned in MIN_PHOTOS+ photos, as a GeoDataFrame in UTM."""
    import geopandas as gpd
    import rasterio.features as rf
    from rasterio.transform import from_origin
    from scipy import ndimage
    from shapely.geometry import shape
    from shapely.ops import unary_union

    burned = seen >= MIN_PHOTOS
    lab, n = ndimage.label(burned, np.ones((3, 3)))
    tf = from_origin(origin[0], origin[1], 10, 10)
    rows = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < MIN_PIXELS:
            continue
        geom = unary_union([shape(g) for g, v in rf.shapes(m.astype("uint8"), mask=m, transform=tf) if v == 1])
        rows.append({"doy_i": int(np.min(first[m][first[m] >= 0])), "dnbr": float(np.median(best[m])),
                     "geometry": geom})
    g = gpd.GeoDataFrame(rows, columns=["doy_i", "dnbr", "geometry"], geometry="geometry", crs=UTM_EPSG)
    g["burned_on"] = [pd.Timestamp(days[i]).strftime("%Y-%m-%d") for i in g.doy_i]
    return g


def firms_check(rows, start):
    """True where a FIRMS fire pixel lies within 2 km and 3 days of the scar's first photo."""
    import ee

    out = []
    for lon, lat, day in rows:
        t = ee.Date(day)
        fires = (ee.ImageCollection("FIRMS").filterDate(t.advance(-3, "day"), t.advance(1, "day"))
                 .select("T21").max())
        pt = ee.Geometry.Point([lon, lat]).buffer(2000)
        n = fires.reduceRegion(ee.Reducer.count(), pt, 1000).get("T21")
        out.append(n)
    got = ee.List(out).getInfo() if out else []
    return [bool(n) for n in got]


def main(start=START):
    from common import ee_init
    ee_init()
    import ee

    w, s, e, n = MAHONDA_AOI_BOUNDS
    region = ee.Geometry.Rectangle([w, s, e, n], "EPSG:4326", False)
    days, stack, origin = photo_stack(region, start)
    print(f"{len(days)} usable photos from {days[0]} to {days[-1]}", flush=True)
    first, seen, best = burn_map(days, stack, start)
    g = patches(days, first, seen, best, origin, start)
    cols = ["patch_id", "area_ha", "burned_on", "field_id", "share_in_fields", "dnbr", "hotspot", "lat", "lon"]
    if len(g):
        g["area_ha"] = (g.area / 1e4).round(2)
        f = load_fields(shrink=False).to_crs(UTM_EPSG)
        fid, share = [], []
        for geom in g.geometry:
            ov = f.intersection(geom).area
            fid.append(int(f.field_id[ov.idxmax()]) if ov.max() / geom.area >= 0.5 else 0)
            share.append(round(float(ov.sum() / geom.area), 2))
        g["field_id"], g["share_in_fields"] = fid, share
        c = g.geometry.centroid.to_crs(4326)
        g["lon"], g["lat"] = c.x.round(6), c.y.round(6)
        g["dnbr"] = g.dnbr.round(2)
        g = g.to_crs(4326).sort_values("area_ha", ascending=False).reset_index(drop=True)
        g.insert(0, "patch_id", g.index + 1)
        g["hotspot"] = firms_check(list(zip(g.lon, g.lat, g.burned_on)), start)
    else:
        g = g.to_crs(4326)
        for c in cols:
            g[c] = []
    g = g[cols + ["geometry"]]
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GEOJSON.write_text(json.dumps(json.loads(g.to_json()), separators=(",", ":")))
    g.drop(columns="geometry").to_csv(OUT_CSV, index=False)
    print(f"{len(g)} fire scars since {start}" + (f", {g.area_ha.sum():.1f} ha; "
          f"{int((g.field_id > 0).sum())} inside fields; {int(g.hotspot.sum())} with a FIRMS hot spot" if len(g) else ""))
    if len(g):
        print(g.drop(columns="geometry").head(20).to_string(index=False))
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default=START, help=f"first day to look for burns (default {START})")
    main(ap.parse_args().start)
