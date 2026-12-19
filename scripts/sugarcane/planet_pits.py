"""Sharper look at the two biggest sand-pit sites with PlanetScope (3 m, near-daily).

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    PL_API_KEY=... python scripts/sugarcane/planet_pits.py             # order new scenes, update outputs
    PL_API_KEY=... python scripts/sugarcane/planet_pits.py --dry-run   # plan only: no order, no quota used
    python scripts/sugarcane/planet_pits.py --rebuild                  # redraw outputs from saved masks only

Access: Planet's Education and Research (Basic) program.
  * Imagery is released 30 days after it is taken, so the newest image is always about a month old.
    Within that delay Planet has a picture almost every day, so changes are still dated to within days.
  * Quota 3,000 km2 a month; every scene clipped to a small area is charged at least 100 km2.
    Our clip (both sites, about 10 km2) therefore costs 100 km2 per scene. MONTHLY_KM2 below (or the
    PLANET_MONTHLY_KM2 variable) caps what this script orders per calendar month, so some quota is
    left for looking at imagery in Planet Explorer. The ledger data/processed/planet/orders.csv
    records every scene ordered.
  * Raw imagery may not be made public, and this repository is public: the GeoTIFFs are deleted as
    soon as they are processed. Only JPEG views (allowed under Planet's sharing guidelines, with the
    Planet credit on them), masks and statistics are kept.

What it orders (one scene per slot, newest slots first, until the month's budget is used):
  * one scene per week for the last RECENT_WEEKS weeks of released imagery,
  * one scene per month before that, back to HISTORY_START.
  For each slot the scene must cover both sites; among those, the one with the clearest sky over
  our area (Planet's coverage estimate from its cloud mask, or the scene's clear share if that
  estimate is not available) is ordered, if it reaches MIN_CLEAR.

Method per scene and site (2 km squares, the same as pit_timeline.py, on a 3 m UTM grid):
  * surface reflectance harmonised to Sentinel-2, Planet's cloud mask (udm2) for clear pixels,
  * open ground: NDVI < 0.3 (bare sand or soil) or NDWI > 0.1 (water in a dug pit),
  * the pit: ground open in at least half of the last 3 usable images (a single image under-reads
    it after rain, when grass greens the pit floor), connected to the flagged pit spots, after
    closing small gaps and cutting thin tracks. pit_ha_image is the same from that image alone,
  * pit growth: parts of the pit that were not in it at the previous image, in patches of at least
    NEW_MIN_HA. Images too cloudy over a site, or with faulty colours, are left out.

Output (data/processed/dashboard/planet/), read by the Alerts page:
  planet_scenes.csv        site, date, scene, satellite, clear share, pit area (steady, image alone), note
  planet_new_ground.csv    pit growth between consecutive usable images
  <site>_latest.jpg        previous and latest usable image side by side, pit growth outlined
  <site>_planet.gif        the last GIF_FRAMES clear scenes
Kept for later runs: data/processed/planet/orders.csv, masks/<site>/*.npz, views/<site>/*.jpg.
Nothing here has been checked on the ground.
"""
import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, PROCESSED, UTM_EPSG

API = "https://api.planet.com"
RELEASE_DAYS = 30           # E&R Basic: imagery is released 30 days after capture
RECENT_WEEKS = 12
HISTORY_START = "2017-01"
MONTHLY_KM2 = int(os.environ.get("PLANET_MONTHLY_KM2") or 2000)
KM2_PER_SCENE = 100         # minimum charge per clipped scene
MAX_SCENES_PER_RUN = int(os.environ.get("PLANET_MAX_SCENES") or 20)
MIN_CLEAR = 85              # % of our area clear of cloud, haze and shadow
SCENE_CLOUD_MAX = 0.3       # skip scenes more than 30% cloudy overall before asking about our area
COVER_SHARE = 0.98          # the scene must cover this share of the clip area
PX_M = 3
SITE_M = 2000
BARE_NDVI = 0.3
WATER_NDWI = 0.1
SITE_CLEAR = 0.85           # a scene counts for a site when this share of its square is clear
NEW_MIN_HA = 0.1
STEADY_N, STEADY_OF = 3, 0.5   # the pit: open in at least half of the last 3 usable images (one image
                               # alone under-reads it after rain, when grass greens the pit floor)
BAD_NDVI_MEDIAN = 0.85      # a scene whose median NDVI is above this has faulty colours (seen once)
SEED_M = 40
GIF_FRAMES = 24
CREDIT = "Image © {year} Planet Labs PBC"

# the same two sites (centres and flagged pit spots) as the Sentinel-2 timeline
SITES = {
    "north_pit": dict(
        name="Main pit, north-west of the estate",
        centre=(-5.9665, 39.2160),
        seeds=[(-5.962703, 39.216447), (-5.966935, 39.214808), (-5.973718, 39.214816), (-5.959805, 39.214863)]),
    "south_cluster": dict(
        name="Pit cluster, south-west of the estate",
        centre=(-5.9880, 39.2170),
        seeds=[(-5.993183, 39.214734), (-5.99055, 39.214663), (-5.996093, 39.217325), (-5.9840, 39.2210),
               (-5.9796, 39.2136)]),
}

STORE = PROCESSED / "planet"
LEDGER = STORE / "orders.csv"
OUT_DIR = DASHBOARD_DIR / "planet"
SCENES_CSV = OUT_DIR / "planet_scenes.csv"
NEW_CSV = OUT_DIR / "planet_new_ground.csv"
FIELDS_GEOJSON = DASHBOARD_DIR / "mahonda_blocks_fields.geojson"
LEDGER_COLS = ["item_id", "slot", "acquired", "instrument", "aoi_clear", "ordered_on", "km2", "order_id", "status"]


# ---------------------------------------------------------------- geometry
def site_grid(site):
    """(x0, y1, n): top-left corner of the site's square on the 3 m UTM grid, and its size in pixels."""
    import pyproj

    lat, lon = site["centre"]
    x, y = pyproj.Transformer.from_crs(4326, UTM_EPSG, always_xy=True).transform(lon, lat)
    x0 = np.floor((x - SITE_M / 2) / PX_M) * PX_M
    y1 = np.ceil((y + SITE_M / 2) / PX_M) * PX_M
    return float(x0), float(y1), SITE_M // PX_M


def clip_aoi():
    """Lon/lat rectangle around both sites' squares, plus 50 m."""
    import pyproj

    back = pyproj.Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
    xs, ys = [], []
    for s in SITES.values():
        x0, y1, n = site_grid(s)
        xs += [x0 - 50, x0 + n * PX_M + 50]
        ys += [y1 + 50, y1 - n * PX_M - 50]
    lo, la = back.transform([min(xs), max(xs), max(xs), min(xs)], [min(ys), min(ys), max(ys), max(ys)])
    ring = [[round(a, 6), round(b, 6)] for a, b in zip(lo, la)]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def pixel_of(site, lat, lon):
    import pyproj

    x, y = pyproj.Transformer.from_crs(4326, UTM_EPSG, always_xy=True).transform(lon, lat)
    x0, y1, _ = site_grid(site)
    return (x - x0) / PX_M, (y1 - y) / PX_M


def lonlat_of(site, col, row):
    import pyproj

    x0, y1, _ = site_grid(site)
    lon, lat = pyproj.Transformer.from_crs(UTM_EPSG, 4326, always_xy=True).transform(
        x0 + (col + 0.5) * PX_M, y1 - (row + 0.5) * PX_M)
    return lat, lon


# ---------------------------------------------------------------- Planet API
def session():
    import requests

    key = os.environ.get("PL_API_KEY", "").strip()
    if not key:
        sys.exit("PL_API_KEY is not set (Planet account page > My Settings > API key)")
    s = requests.Session()
    s.auth = (key, "")
    return s


def call(s, method, url, **kw):
    """Planet request with retries on rate limits and server errors."""
    for attempt in range(6):
        r = s.request(method, url, timeout=120, **kw)
        if r.status_code in (429, 502, 503, 504):
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {url} -> {r.status_code}: {r.text[:500]}")
        return r.json() if r.content else {}
    raise RuntimeError(f"{method} {url}: still failing after retries")


def search(s, aoi, start, end):
    """Every PSScene over the clip area between start and end that we may download."""
    body = {"item_types": ["PSScene"], "filter": {"type": "AndFilter", "config": [
        {"type": "GeometryFilter", "field_name": "geometry", "config": aoi},
        {"type": "DateRangeFilter", "field_name": "acquired",
         "config": {"gte": f"{start}T00:00:00Z", "lte": f"{end}T23:59:59Z"}},
        {"type": "RangeFilter", "field_name": "cloud_cover", "config": {"lte": SCENE_CLOUD_MAX}},
        {"type": "PermissionFilter", "config": ["assets.ortho_analytic_4b_sr:download"]},
    ]}}
    page = call(s, "POST", f"{API}/data/v1/quick-search?_page_size=250&_sort=acquired desc", json=body)
    feats = list(page.get("features", []))
    while page.get("_links", {}).get("_next"):
        page = call(s, "GET", page["_links"]["_next"])
        feats += page.get("features", [])
    return feats


def aoi_clear(s, item_id, aoi):
    """Planet's estimate of the clear share (%) of our area in one scene, from its cloud mask.
    None when the estimate is not available."""
    url = f"{API}/data/v1/item-types/PSScene/items/{item_id}/coverage?mode=UDM2&band=clear"
    try:
        for _ in range(3):
            r = call(s, "POST", url, json={"geometry": aoi})
            if r.get("status", "complete") == "complete" and r.get("clear_percent") is not None:
                return float(r["clear_percent"])
            time.sleep(3)
    except Exception as e:  # noqa: BLE001 - the scene's own clear share is the fallback
        print(f"  coverage estimate failed for {item_id}: {e}", flush=True)
    return None


def order(s, item_ids, aoi, name):
    tools = [{"clip": {"aoi": aoi}}, {"harmonize": {"target_sensor": "Sentinel-2"}}]
    body = {"name": name, "source_type": "scenes",
            "products": [{"item_ids": item_ids, "item_type": "PSScene", "product_bundle": "analytic_sr_udm2"}]}
    try:
        o = call(s, "POST", f"{API}/compute/ops/orders/v2", json={**body, "tools": tools})
    except RuntimeError as e:
        if "harmoniz" not in str(e).lower():
            raise
        print(f"  harmonise refused ({e}); ordering without it", flush=True)
        o = call(s, "POST", f"{API}/compute/ops/orders/v2", json={**body, "tools": tools[:1]})
    oid = o["id"]
    print(f"  order {oid}: {len(item_ids)} scenes", flush=True)
    t0 = time.time()
    while True:
        o = call(s, "GET", f"{API}/compute/ops/orders/v2/{oid}")
        if o["state"] in ("success", "partial", "failed", "cancelled"):
            break
        if time.time() - t0 > 3 * 3600:
            raise RuntimeError(f"order {oid} still {o['state']} after 3 hours")
        time.sleep(30)
    print(f"  order {oid}: {o['state']}", flush=True)
    if o["state"] in ("failed", "cancelled"):
        print(json.dumps(o.get("error_hints") or o.get("last_message"), indent=1), flush=True)
    return oid, o


def download(s, oid, folder):
    """{item_id: {"sr": path, "udm": path}} from an order's result links (refreshed first)."""
    o = call(s, "GET", f"{API}/compute/ops/orders/v2/{oid}")
    got = {}
    for res in o.get("_links", {}).get("results", []) or []:
        fname = Path(res["name"]).name
        m = re.match(r"(\d{8}_\d{6}(?:_\d{2})?_[0-9a-f]{4})_", fname)
        if not m or not fname.endswith(".tif"):
            continue
        kind = "udm" if "udm2" in fname else "sr" if "AnalyticMS_SR" in fname else None
        if kind is None:
            continue
        path = folder / fname
        with s.get(res["location"], stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        got.setdefault(m.group(1), {})[kind] = path
    return got


# ---------------------------------------------------------------- planning
def slots(today):
    """[(slot, start, end)] newest first: weeks for the recent past, months before that."""
    released = today - timedelta(days=RELEASE_DAYS)
    out = []
    week_end = released
    first_week = released - timedelta(weeks=RECENT_WEEKS)
    while week_end > first_week:
        start = week_end - timedelta(days=6)
        out.append((f"week to {week_end}", start, week_end))
        week_end = start - timedelta(days=1)
    for p in reversed(pd.period_range(HISTORY_START, pd.Period(week_end, "M"), freq="M")):
        start, end = p.start_time.date(), min(p.end_time.date(), week_end)
        if start <= end:
            out.append((str(p), start, end))
    return out


def read_ledger():
    if LEDGER.exists():
        return pd.read_csv(LEDGER, dtype=str)
    return pd.DataFrame(columns=LEDGER_COLS)


def write_ledger(df):
    STORE.mkdir(parents=True, exist_ok=True)
    df[LEDGER_COLS].to_csv(LEDGER, index=False)


def used_this_month(ledger, today):
    month = today.strftime("%Y-%m")
    mine = ledger[ledger.ordered_on.fillna("").str.startswith(month)]
    return int(pd.to_numeric(mine.km2, errors="coerce").fillna(0).sum())


def plan(s, today, ledger, budget_km2):
    import shapely
    from shapely.geometry import shape

    aoi = clip_aoi()
    poly = shape(aoi)
    sl = slots(today)
    charged = pd.to_numeric(ledger.km2, errors="coerce").fillna(0) > 0
    done = set(ledger.slot[charged | (ledger.status == "processed")])   # failed orders are tried again
    todo = [x for x in sl if x[0] not in done]
    if not todo:
        return [], aoi
    print(f"searching {todo[-1][1]} .. {todo[0][2]}", flush=True)
    feats = search(s, aoi, todo[-1][1], todo[0][2])
    have = set(ledger.item_id)
    cands = []
    for f in feats:
        p = f["properties"]
        if f["id"] in have or p.get("quality_category", "standard") != "standard":
            continue
        foot = shape(f["geometry"])
        if shapely.area(foot.intersection(poly)) < COVER_SHARE * poly.area:
            continue
        cands.append(dict(item_id=f["id"], acquired=p["acquired"][:10], instrument=p.get("instrument", ""),
                          scene_clear=float(p.get("clear_percent", 100 * (1 - p.get("cloud_cover", 0))))))
    cands = pd.DataFrame(cands, columns=["item_id", "acquired", "instrument", "scene_clear"])
    print(f"{len(feats)} scenes found, {len(cands)} cover both sites", flush=True)

    picks, n_max = [], min(MAX_SCENES_PER_RUN, budget_km2 // KM2_PER_SCENE)
    for slot, start, end in todo:
        if len(picks) >= n_max:
            break
        c = cands[(cands.acquired >= str(start)) & (cands.acquired <= str(end))]
        c = c.sort_values("scene_clear", ascending=False).head(3)
        best = None
        for r in c.itertuples():
            est = aoi_clear(s, r.item_id, aoi)
            clear = est if est is not None else r.scene_clear
            if clear >= MIN_CLEAR and (best is None or clear > best[1]):
                best = (r, clear)
            if est is not None and est >= 95:
                break
        if best:
            r, clear = best
            picks.append(dict(item_id=r.item_id, slot=slot, acquired=r.acquired, instrument=r.instrument,
                              aoi_clear=round(clear, 1)))
            print(f"  {slot}: {r.item_id} ({clear:.0f}% clear)", flush=True)
        else:
            print(f"  {slot}: no scene clear enough", flush=True)
    return picks, aoi


# ---------------------------------------------------------------- processing
def to_site(src_path, site, band_idx, resampling):
    """Bands of a GeoTIFF warped onto the site's 3 m grid (0 outside the scene)."""
    import rasterio
    from rasterio.warp import reproject
    from affine import Affine

    x0, y1, n = site_grid(site)
    dst = np.zeros((len(band_idx), n, n), np.float32)
    with rasterio.open(src_path) as src:
        for i, b in enumerate(band_idx):
            reproject(rasterio.band(src, b), dst[i], dst_transform=Affine(PX_M, 0, x0, 0, -PX_M, y1),
                      dst_crs=f"EPSG:{UTM_EPSG}", resampling=resampling, src_nodata=0, dst_nodata=0)
    return dst


def pit_mask(open_, site):
    from scipy import ndimage

    n = open_.shape[0]
    # close gaps of a few pixels (grass tufts, spoil heaps) first, then cut thin tracks
    o = ndimage.binary_closing(open_, np.ones((3, 3)), iterations=2)
    o = ndimage.binary_opening(o, np.ones((3, 3))) & ~edge_frame(n)
    lab, _ = ndimage.label(o, np.ones((3, 3)))
    yy, xx = np.mgrid[:n, :n]
    seed = np.zeros_like(o)
    for la, lo in site["seeds"]:
        px, py = pixel_of(site, la, lo)
        seed |= (xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2 <= (SEED_M / PX_M) ** 2
    keep = np.setdiff1d(np.unique(lab[seed & o]), [0])
    return np.isin(lab, keep) & open_


def edge_frame(n, w=1):
    f = np.zeros((n, n), bool)
    f[:w], f[-w:], f[:, :w], f[:, -w:] = True, True, True, True
    return f


def q8(v):
    """-1..1 index as uint8 (0..254), 255 = no data."""
    return np.clip(np.round((v + 1) * 127), 0, 254).astype(np.uint8)


def open_ground(clear, ndvi_q, ndwi_q):
    ndvi, ndwi = ndvi_q / 127.0 - 1, ndwi_q / 127.0 - 1
    return clear & ((ndvi < BARE_NDVI) | (ndwi > WATER_NDWI))


def rgb_view(sr):
    """uint8 true-colour view of surface reflectance (B, G, R, NIR x 10000)."""
    rgb = np.stack([sr[2], sr[1], sr[0]], -1) / 10000
    rgb = np.clip(rgb / 0.30, 0, 1) ** (1 / 1.6)
    return (rgb * 255).astype(np.uint8)


def label(img, text):
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    w = d.textlength(text)
    d.rectangle([4, img.height - 22, 12 + w, img.height - 4], fill=(0, 0, 0))
    d.text((8, img.height - 20), text, fill=(255, 255, 255))
    return img


def process(item, paths):
    """Save the clear and open masks and the JPEG view of one scene for each site."""
    from PIL import Image
    from rasterio.enums import Resampling

    day = item["acquired"]
    for key, site in SITES.items():
        sr = to_site(paths["sr"], site, [1, 2, 3, 4], Resampling.bilinear)
        udm = to_site(paths["udm"], site, [1], Resampling.nearest)[0]
        b, g, r, nir = sr
        valid = (b > 0) & (udm == 1)
        ndvi = np.divide(nir - r, nir + r, out=np.zeros_like(r), where=(nir + r) > 0)
        ndwi = np.divide(g - nir, g + nir, out=np.zeros_like(r), where=(g + nir) > 0)
        open_ = valid & ((ndvi < BARE_NDVI) | (ndwi > WATER_NDWI))
        (STORE / "masks" / key).mkdir(parents=True, exist_ok=True)
        (STORE / "views" / key).mkdir(parents=True, exist_ok=True)
        # indices kept (rounded to 1/127) so the thresholds can be changed without ordering again
        np.savez_compressed(STORE / "masks" / key / f"{day}_{item['item_id']}.npz",
                            clear=np.packbits(valid), open=np.packbits(open_), n=valid.shape[0],
                            ndvi=np.where(valid, q8(ndvi), 255).astype(np.uint8),
                            ndwi=np.where(valid, q8(ndwi), 255).astype(np.uint8),
                            vis=np.where(valid, np.clip(np.round((b + g + r) / 3 / 10000 * 508), 0, 254),
                                         255).astype(np.uint8))   # visible brightness, 0..0.5 reflectance
        img = Image.fromarray(rgb_view(sr))
        label(img, f"{day}  PlanetScope 3 m   {CREDIT.format(year=day[:4])}")
        img.save(STORE / "views" / key / f"{day}_{item['item_id']}.jpg", quality=82)


def load_masks(key):
    rows = []
    for f in sorted((STORE / "masks" / key).glob("*.npz")):
        z = np.load(f)
        n = int(z["n"])
        clear = np.unpackbits(z["clear"])[: n * n].reshape(n, n).astype(bool)
        extra = {}
        if "ndvi" in z:
            open_ = open_ground(clear, z["ndvi"], z["ndwi"])
            v = z["ndvi"][z["ndvi"] < 255]
            extra["ndvi_median"] = float(np.median(v)) / 127 - 1 if v.size else 0.5
        else:   # scenes saved before the indices were kept
            open_ = np.unpackbits(z["open"])[: n * n].reshape(n, n).astype(bool)
        day, item = f.stem.split("_", 1)
        rows.append(dict(date=day, item_id=item, clear=clear, open=open_, view=STORE / "views" / key / f"{f.stem}.jpg",
                         **extra))
    return rows


def field_mask(site):
    """True inside the estate fields, on the site's grid."""
    import geopandas as gpd
    from rasterio.features import rasterize
    from affine import Affine

    x0, y1, n = site_grid(site)
    if not FIELDS_GEOJSON.exists():
        return np.zeros((n, n), bool)
    fields = gpd.read_file(FIELDS_GEOJSON).to_crs(UTM_EPSG)
    if fields.empty:
        return np.zeros((n, n), bool)
    return rasterize(((g, 1) for g in fields.geometry), out_shape=(n, n),
                     transform=Affine(PX_M, 0, x0, 0, -PX_M, y1)).astype(bool)


def outline_img(img, mask, colour, width=2):
    from scipy import ndimage

    edge = mask & ~ndimage.binary_erosion(mask, iterations=width)
    a = np.array(img)
    a[edge] = colour
    return a


def rebuild():
    """All dashboard outputs from the saved masks and views."""
    from PIL import Image
    from scipy import ndimage

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    instruments = read_ledger().set_index("item_id").instrument.to_dict()
    px_ha = PX_M * PX_M / 1e4
    scene_rows, new_rows = [], []
    for key, site in SITES.items():
        scenes = load_masks(key)
        fields = field_mask(site)
        good = []
        for sc in scenes:
            share = float(sc["clear"].mean())
            note = ""
            if share < SITE_CLEAR:
                note = "too cloudy"
            elif sc.get("ndvi_median", 0.5) > BAD_NDVI_MEDIAN:
                note = "faulty colours"
            sc["pit"] = pit_mask(sc["open"], site) if not note else None
            sc["row"] = dict(site=key, date=sc["date"], item_id=sc["item_id"],
                             satellite=instruments.get(sc["item_id"], ""), clear_share=round(share, 2),
                             pit_ha_image=round(float(sc["pit"].sum() * px_ha), 2) if sc["pit"] is not None else np.nan,
                             pit_ha=np.nan, note=note)
            scene_rows.append(sc["row"])
            if not note:
                good.append(sc)
        # steady outline: open in at least STEADY_OF of the last STEADY_N usable images where the pixel was clear
        for i, sc in enumerate(good):
            win = good[max(0, i - STEADY_N + 1): i + 1]
            n_clear = sum(w["clear"].astype(int) for w in win)
            n_open = sum(w["open"].astype(int) for w in win)
            need = np.ceil(STEADY_OF * n_clear)
            steady = (n_clear > 0) & (n_open >= np.maximum(need, 1))
            sc["steady"] = pit_mask(steady, site)
            sc["row"]["pit_ha"] = round(float(sc["steady"].sum() * px_ha), 2)
            sc["new"] = np.zeros_like(steady)
        for prev, cur in zip(good, good[1:]):
            grow = ndimage.binary_opening(cur["steady"] & ~prev["steady"], np.ones((3, 3)))
            lab, _ = ndimage.label(grow, np.ones((3, 3)))
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                patch = lab[sl] == i
                ha = patch.sum() * px_ha
                if ha < NEW_MIN_HA:
                    continue
                cur["new"][sl] |= patch
                rr, cc = np.nonzero(patch)
                lat, lon = lonlat_of(site, cc.mean() + sl[1].start, rr.mean() + sl[0].start)
                new_rows.append(dict(site=key, before=prev["date"], after=cur["date"], lat=round(lat, 6),
                                     lon=round(lon, 6), area_ha=round(ha, 2),
                                     in_field=bool(fields[sl][patch].mean() >= 0.5)))
        if len(good) >= 2:
            prev, cur = good[-2], good[-1]
            a = outline_img(Image.open(prev["view"]).convert("RGB"), prev["steady"], (255, 220, 0))
            b = outline_img(Image.open(cur["view"]).convert("RGB"), cur["new"], (255, 40, 40))
            b = outline_img(Image.fromarray(b), prev["steady"], (255, 220, 0))   # yellow: the pit before
            gap = np.full((a.shape[0], 8, 3), 255, np.uint8)
            Image.fromarray(np.hstack([a, gap, b])).save(OUT_DIR / f"{key}_latest.jpg", quality=85)
        frames = []
        for sc in good[-GIF_FRAMES:]:
            im = Image.fromarray(outline_img(Image.open(sc["view"]).convert("RGB"), sc["steady"], (255, 40, 40)))
            frames.append(im.resize((500, 500), Image.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE))
        if frames:
            frames[0].save(OUT_DIR / f"{key}_planet.gif", save_all=True, append_images=frames[1:],
                           duration=900, loop=0)
    cols = ["site", "date", "item_id", "satellite", "clear_share", "pit_ha", "pit_ha_image", "note"]
    pd.DataFrame(scene_rows, columns=cols).sort_values(["site", "date"]).to_csv(SCENES_CSV, index=False)
    pd.DataFrame(new_rows, columns=["site", "before", "after", "lat", "lon", "area_ha", "in_field"]).sort_values(
        ["site", "after", "area_ha"], ascending=[True, False, False]).to_csv(NEW_CSV, index=False)
    print(f"wrote {SCENES_CSV.name} ({len(scene_rows)} rows), {NEW_CSV.name} ({len(new_rows)} patches)", flush=True)


def reprocess():
    """Process the scenes of earlier orders again, from Planet's download links (no quota used).
    Planet keeps delivered orders for a limited time; scenes it no longer has keep their old masks."""
    s = session()
    ledger = read_ledger()
    done = ledger[ledger.status == "processed"]
    for oid, grp in done.groupby("order_id"):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                got = download(s, oid, Path(tmp))
            except Exception as e:  # noqa: BLE001
                print(f"  order {oid}: download failed: {e}", flush=True)
                continue
            for r in grp.itertuples():
                files = got.get(r.item_id, {})
                if "sr" in files and "udm" in files:
                    process(dict(item_id=r.item_id, acquired=r.acquired), files)
                    print(f"  {r.item_id}: processed again", flush=True)
                else:
                    print(f"  {r.item_id}: no longer downloadable, old masks kept", flush=True)
    rebuild()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="plan the orders, order nothing")
    ap.add_argument("--rebuild", action="store_true", help="only redraw the outputs from saved masks")
    ap.add_argument("--reprocess", action="store_true",
                    help="download the scenes of earlier orders again (no quota) and process them again")
    args = ap.parse_args()
    if args.rebuild:
        return rebuild()
    if args.reprocess:
        return reprocess()

    today = datetime.now(timezone.utc).date()
    s = session()
    ledger = read_ledger()
    used = used_this_month(ledger, today)
    budget = max(0, MONTHLY_KM2 - used)
    print(f"{today}: {used} km2 ordered this month, {budget} km2 left of the {MONTHLY_KM2} km2 cap", flush=True)
    if budget < KM2_PER_SCENE:
        print("monthly cap reached; nothing ordered", flush=True)
        return rebuild()
    picks, aoi = plan(s, today, ledger, budget)
    if args.dry_run or not picks:
        print(f"{len(picks)} scenes would be ordered ({len(picks) * KM2_PER_SCENE} km2)" if args.dry_run
              else "nothing new to order", flush=True)
        return None if args.dry_run else rebuild()

    oid, o = order(s, [p["item_id"] for p in picks], aoi, f"mahonda-pits-{today}")
    with tempfile.TemporaryDirectory() as tmp:       # raw imagery never leaves this folder
        got = {}
        if o["state"] in ("success", "partial"):
            try:
                got = download(s, oid, Path(tmp))
            except Exception as e:  # noqa: BLE001 - still record the order, so it is not paid for twice
                print(f"  download failed: {e}", flush=True)
        for p in picks:
            files = got.get(p["item_id"], {})
            ok = "sr" in files and "udm" in files
            if ok:
                try:
                    process(p, files)
                except Exception as e:  # noqa: BLE001 - one bad scene should not stop the run
                    print(f"  {p['item_id']}: processing failed: {e}", flush=True)
                    ok = False
            charged = KM2_PER_SCENE if o["state"] in ("success", "partial") else 0
            ledger.loc[len(ledger)] = {**p, "ordered_on": str(today), "km2": charged, "order_id": oid,
                                       "status": "processed" if ok else f"order {o['state']}, not processed"}
    write_ledger(ledger)
    rebuild()


if __name__ == "__main__":
    main()
