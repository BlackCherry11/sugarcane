"""Evidence pack: a dated before-and-after PDF for the top sand-pit and clearing sites.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/evidence_pack.py                 # top 6 high-priority sites
    python scripts/sugarcane/evidence_pack.py --ids A001 A004 # chosen alerts

For each site, one A4 page:
  - one true-colour Sentinel-2 image per year (median of the clear photos from July to December,
    the dry season) from 2019 to now, all at the same scale, with the site outlined in red;
  - the site's greenness (median NDVI) for every quarter since 2019, from the same photos;
  - the NISAR radar (HV, both passes) at the site since June 2026, if the radar tiles are on disk;
  - coordinates, size, dates, the reasons it was flagged, and the data sources.
After the sites, one page per pit from the growth timeline (pit_timeline.py), if it has been run:
where each pit opened in each year since 2019 and how its area grew month by month.
The first page lists the sites. Everything comes from free public satellite data. None of it has
been checked on the ground, which the pack says plainly so it is not mistaken for proof.

Output: data/processed/evidence/mahonda_evidence_<date>.pdf
"""
import argparse
from datetime import date

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, PROCESSED, UTM_EPSG

KINDS = ("Possible sand pit", "New clearing since June")
CHIP_M = 700          # smallest width of each image, metres (wider for big sites)
FIRST_YEAR = 2019
OUT_DIR = PROCESSED / "evidence"


def pick_sites(ids=None, n=6):
    a = pd.read_csv(DASHBOARD_DIR / "mahonda_alerts.csv")
    if ids:
        return a[a.alert_id.isin(ids)]
    a = a[a.kind.isin(KINDS) & (a.confidence == "high")]
    return a.sort_values("area_ha", ascending=False).head(n)


def site_geometry(r):
    """The bare-ground outline nearest the alert (UTM), or a 30 m circle around it."""
    import geopandas as gpd
    from shapely.geometry import Point

    pt = gpd.GeoSeries([Point(r.lon, r.lat)], crs=4326).to_crs(UTM_EPSG).iloc[0]
    p = DASHBOARD_DIR / "mahonda_bare_patches.geojson"
    if r.kind == "Possible sand pit" and p.exists():
        g = gpd.read_file(p).to_crs(UTM_EPSG)
        d = g.distance(pt)
        if d.min() < 30:
            return g.geometry[d.idxmin()], pt
    return pt.buffer(30), pt


def s2():
    import ee

    def prep(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        nd = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
        return img.select(["B4", "B3", "B2"]).addBands(nd).updateMask(clear).copyProperties(img, ["system:time_start"])

    return ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").map(prep)


def chip_width(geom):
    x0, y0, x1, y1 = geom.bounds
    return max(CHIP_M, int(np.ceil(1.4 * max(x1 - x0, y1 - y0) / 100) * 100))


def chips(col, centre, years, width):
    """{year: uint8 RGB array} of the July to December median around centre (UTM point)."""
    import ee

    half = width / 2
    W = int(width / 10)
    grid = {"dimensions": {"width": W, "height": W},
            "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": centre.x - half, "shearY": 0,
                                "scaleY": -10, "translateY": centre.y + half}, "crsCode": f"EPSG:{UTM_EPSG}"}
    region = ee.Geometry.Point([centre.x, centre.y], f"EPSG:{UTM_EPSG}").buffer(width)
    out = {}
    for y in years:
        im = (col.filterBounds(region).filterDate(f"{y}-07-01", f"{y + 1}-01-01").median()
              .visualize(bands=["B4", "B3", "B2"], min=0, max=2200, gamma=1.2))
        a = ee.data.computePixels({"expression": im, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        out[y] = np.dstack([a["vis-red"], a["vis-green"], a["vis-blue"]]).astype(np.uint8)
    return out


def ndvi_series(col, geom_utm):
    import ee

    from bare_ground_patches import quarters
    g = ee.Geometry(geom_utm.__geo_interface__, f"EPSG:{UTM_EPSG}", False)
    qs = quarters(f"{FIRST_YEAR}-01-01", date.today().isoformat())
    vals = ee.List([col.filterBounds(g).filterDate(a, b).select("ndvi").median()
                    .reduceRegion(ee.Reducer.median(), g, 10).get("ndvi") for _, a, b in qs]).getInfo()
    return pd.DataFrame({"quarter": [pd.Period(q, "Q").start_time + pd.Timedelta(days=45)
                                     for q, *_ in qs], "ndvi": vals})


def radar_series(geom_utm):
    import rasterio
    import rasterio.features as rf

    from common import nisar_files, parse_scene_name
    rows = []
    for f in nisar_files():
        s = parse_scene_name(f)
        with rasterio.open(f) as src:
            m = rf.rasterize([(geom_utm, 1)], out_shape=src.shape, transform=src.transform, all_touched=True) > 0
            if not m.any():
                continue
            hv, ok = src.read(2), src.read(3) > 0
        v = hv[m & ok]
        if v.size:
            rows.append({"date": pd.Timestamp(s["date"]), "pass": s["direction"], "hv": float(np.median(v))})
    return pd.DataFrame(rows)


def outline_px(geom_utm, centre, width):
    """Outline of geom in chip pixel coordinates."""
    half = width / 2
    polys = [geom_utm] if geom_utm.geom_type == "Polygon" else list(geom_utm.geoms)
    out = []
    for p in polys:
        x, y = p.exterior.xy
        out.append(((np.array(x) - (centre.x - half)) / 10, ((centre.y + half) - np.array(y)) / 10))
    return out


def page(pdf, r, imgs, nd, hv, geom, centre, width, made):
    import textwrap

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.965, f"Site {r.alert_id}: {r.kind}", fontsize=17, weight="bold")
    fig.text(0.06, 0.945, f"{r.lat:.5f}, {r.lon:.5f}   ·   {r.area_ha:.2f} ha   ·   seen since {r.seen_since}"
             f"   ·   first flagged {r.first_flagged}", fontsize=9.5)
    years = sorted(imgs)
    cols = 4
    rows_n = int(np.ceil(len(years) / cols))
    for i, y in enumerate(years):
        ax = fig.add_axes([0.06 + (i % cols) * 0.225, 0.77 - (i // cols) * 0.17, 0.21, 0.155])
        ax.imshow(imgs[y])
        for xs, ys in outline_px(geom, centre, width):
            ax.plot(xs, ys, color="#ff2020", lw=1.1)
        ax.set_xlim(0, imgs[y].shape[1]), ax.set_ylim(imgs[y].shape[0], 0)
        ax.set_title(f"Jul–Dec {y}", fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])
    y0 = 0.77 - (rows_n - 1) * 0.17 - 0.025
    fig.text(0.06, y0, f"True colour, Sentinel-2, median of clear photos; each image {width} m across, north up. "
             "Red: the flagged area.", fontsize=7.5, style="italic")
    ax = fig.add_axes([0.09, y0 - 0.165, 0.84, 0.12])
    ax.plot(nd.quarter, nd.ndvi, "-o", ms=2.5, color="#15803d")
    ax.axhline(0.25, color="#999", lw=0.8, ls="--")
    ax.text(nd.quarter.iloc[0], 0.27, "bare below this line", fontsize=7, color="#666")
    ax.set_ylabel("greenness (NDVI)", fontsize=8), ax.set_ylim(-0.1, 0.9), ax.tick_params(labelsize=7)
    ax.set_title("Greenness of the flagged area, each quarter", fontsize=9)
    if len(hv):
        ax2 = fig.add_axes([0.09, y0 - 0.33, 0.84, 0.11])
        for p, c in (("A", "#1d4ed8"), ("D", "#7c3aed")):
            s = hv[hv["pass"] == p].sort_values("date")
            ax2.plot(s.date, s.hv, "-o", ms=2.5, color=c, label="ascending" if p == "A" else "descending")
        ax2.axhline(-16, color="#16a34a", lw=0.8, ls="--")
        ax2.text(hv.date.min(), -15.6, "standing cane is about here", fontsize=7, color="#16a34a")
        ax2.set_ylabel("radar HV (dB)", fontsize=8), ax2.tick_params(labelsize=7), ax2.legend(fontsize=7, loc="lower right")
        ax2.set_ylim(min(-24, hv.hv.min() - 1), -14)
        ax2.set_title("NISAR L-band radar at the flagged area (lower = less plant structure)", fontsize=9)
        ytext = y0 - 0.36
    else:
        ytext = y0 - 0.2
    text = (f"Why it was flagged: {r.detail}\n\n"
            "What this is and is not: satellite evidence that the ground here lost its vegetation and stayed "
            "bare. It does not show who did it or why, and it has not been checked on the ground. A sand pit, "
            "a building site or a cleared plot can look alike from space.\n\n"
            "Sources: contains modified Copernicus Sentinel-2 data (ESA), Level-2A surface reflectance, "
            "via Google Earth Engine; NISAR L-band GCOV (NASA/ISRO, via the Alaska Satellite Facility). "
            f"Prepared {made} with the Mahonda pilot pipeline (scripts/sugarcane/).")
    wrapped = "\n".join(textwrap.fill(par, 118) if par else "" for par in text.split("\n"))
    fig.text(0.06, ytext, wrapped, fontsize=7.5, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def timeline_pages(pdf):
    """The growth pages written by pit_timeline.py, one landscape page per pit."""
    import matplotlib.pyplot as plt

    from pit_timeline import OUT_DIR, SITES
    n = 0
    for key in SITES:
        f = OUT_DIR / f"{key}_growth.png"
        if not f.exists():
            continue
        fig = plt.figure(figsize=(11.69, 8.27))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(plt.imread(f))
        ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)
        n += 1
    return n


def cover(pdf, sites, made):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.94, "Mahonda estate: satellite evidence pack", fontsize=20, weight="bold")
    fig.text(0.06, 0.915, f"Prepared {made}. Sites where the ground lost its vegetation and stayed bare.", fontsize=10)
    lines = ["Site    Kind                       Size (ha)  Seen since     Location (lat, lon)"]
    for r in sites.itertuples():
        lines.append(f"{r.alert_id:<7} {r.kind:<26} {r.area_ha:>8.2f}  {r.seen_since:<14} {r.lat:.5f}, {r.lon:.5f}")
    fig.text(0.06, 0.88, "\n".join(lines), family="monospace", fontsize=8.5, va="top")
    fig.text(0.06, 0.12, "Each following page shows one site: a true-colour image per year, the area's greenness "
             "since 2019 and, where available, radar since June 2026.\nThe last pages show how the biggest pits "
             "grew month by month since 2019.\nNone of these sites has been checked on the "
             "ground. Treat them as places to inspect, not as proof of illegal activity.", fontsize=8.5, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main(ids=None, n=6):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages

    from common import ee_init
    ee_init()
    sites = pick_sites(ids, n)
    if sites.empty:
        print("no sites to put in the pack")
        return None
    made = date.today().isoformat()
    col = s2()
    years = list(range(FIRST_YEAR, date.today().year + 1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"mahonda_evidence_{made}.pdf"
    with PdfPages(out) as pdf:
        cover(pdf, sites, made)
        for r in sites.itertuples():
            geom, centre = site_geometry(r)
            width = chip_width(geom)
            imgs = chips(col, centre, years, width)
            nd = ndvi_series(col, geom)
            hv = radar_series(geom)
            page(pdf, r, imgs, nd, hv, geom, centre, width, made)
            print(f"{r.alert_id} {r.kind} {r.area_ha} ha", flush=True)
        print(f"{timeline_pages(pdf)} pit growth page(s)")
    print("written", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ids", nargs="*", help="alert ids to include (default: the biggest high-priority sites)")
    ap.add_argument("-n", type=int, default=6, help="how many sites by default (default 6)")
    a = ap.parse_args()
    main(a.ids, a.n)
