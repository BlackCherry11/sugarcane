"""Pit growth timeline: how the biggest sand-pit sites grew, month by month, since 2019.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/pit_timeline.py            # both sites, January 2019 to this month
    python scripts/sugarcane/pit_timeline.py --refetch  # ignore the monthly images kept from earlier runs

Sites (SITES below): the 19.6 ha pit north-west of the estate (-5.9627, 39.2164) with the small
pits next to it, and the pit cluster to the south-west (around -5.990, 39.215). Each site is a
square of SITE_M metres.

Method
  1. Sentinel-2 L2A, one median per calendar month of the clear pixels (scene classification and
     s2cloudless, as in fire_scars.py), on a 10 m UTM grid. Computed on Earth Engine, read with
     computePixels and kept in data/processed/timeline_cache/ so later runs only read new months.
  2. A pixel is "open ground" in a month when NDVI < 0.3 (bare sand or soil, at most a little grass) or MNDWI > 0.1
     (open water: dug pits fill with water).
  3. The pit outline is today's open ground (open in at least 70% of the clear months of the last
     twelve; a harvested cane field grows back within a few months) that is connected to the flagged pit spots, after a 1-pixel opening that cuts thin roads.
  4. "Open since" per pixel: the first month after which it stayed open in at least 80% of its
     clear months up to now. Pixels already open in early 2019 count from January 2019.
  5. Two area curves: the area that had opened for good by each month (cumulative, does not depend
     on clouds) and the open area seen in that month (only months where 70% of the outline was clear).

Output (data/processed/dashboard/timeline/):
  pit_timeline.csv              site, month, clear share, open area seen, area opened for good
  <site>_timeline.gif           one frame per clear month, pit outline in red
  <site>_growth.png             map coloured by the year each part opened, and the area curves
  mahonda_pit_timeline.pdf      the same for both sites, with a dated image strip, for the authorities
Nothing here has been checked on the ground.
"""
import argparse
from datetime import date

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, PROCESSED, UTM_EPSG

START = "2019-01"         # Sentinel-2 L2A over Zanzibar starts around December 2018
SITE_M = 2000             # width of each site's square, metres
PX_M = 10
BARE_NDVI = 300           # NDVI x1000 below this: bare or nearly (sand with a little grass)
WATER_MNDWI = 100         # MNDWI x1000 above this: open water
CLOUD_PROB = 40
NOW_MONTHS = 12           # "today's" outline: the last twelve months
BASE_MONTHS = 6           # background image of the growth map: the last six months
NOW_SHARE = 0.70
STAY_SHARE = 0.80
FRAME_CLEAR = 0.85        # GIF frame only when this share of the square is clear
AREA_CLEAR = 0.70         # monthly "seen" area only when this share of the outline is clear
SEED_M = 40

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
OUT_DIR = DASHBOARD_DIR / "timeline"
CACHE = PROCESSED / "timeline_cache"
OUT_CSV = OUT_DIR / "pit_timeline.csv"
OUT_PDF = OUT_DIR / "mahonda_pit_timeline.pdf"
BANDS = ["B4", "B3", "B2", "ndvi", "mndwi"]
NODATA = -32768


def months(start=START, end=None):
    end = end or date.today().strftime("%Y-%m")
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def site_grid(site):
    import pyproj

    lat, lon = site["centre"]
    x, y = pyproj.Transformer.from_crs(4326, UTM_EPSG, always_xy=True).transform(lon, lat)
    x0, y1 = np.floor((x - SITE_M / 2) / PX_M) * PX_M, np.ceil((y + SITE_M / 2) / PX_M) * PX_M
    n = SITE_M // PX_M
    return {"dimensions": {"width": n, "height": n}, "crsCode": f"EPSG:{UTM_EPSG}",
            "affineTransform": {"scaleX": PX_M, "shearX": 0, "translateX": float(x0), "shearY": 0,
                                "scaleY": -PX_M, "translateY": float(y1)}}


def to_px(grid, lat, lon):
    import pyproj

    x, y = pyproj.Transformer.from_crs(4326, UTM_EPSG, always_xy=True).transform(lon, lat)
    a = grid["affineTransform"]
    return (x - a["translateX"]) / PX_M, (a["translateY"] - y) / PX_M


def s2_clear(region):
    import ee

    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
    prob = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY").filterBounds(region)
    joined = ee.Join.saveFirst("prob").apply(s2, prob, ee.Filter.equals(leftField="system:index",
                                                                        rightField="system:index"))

    def prep(img):
        img = ee.Image(img)
        scl = img.select("SCL")
        cloudy = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
        p = ee.Image(ee.Algorithms.If(img.get("prob"), ee.Image(img.get("prob")).select("probability"),
                                      ee.Image.constant(0)))
        cloudy = cloudy.Or(p.gt(CLOUD_PROB))
        clear = cloudy.focalMax(30, "circle", "meters").Not().And(scl.neq(1))
        nd = img.normalizedDifference(["B8", "B4"]).multiply(1000).rename("ndvi")
        mw = img.normalizedDifference(["B3", "B11"]).multiply(1000).rename("mndwi")
        return img.select(["B4", "B3", "B2"]).toFloat().addBands(nd).addBands(mw).updateMask(clear)

    return ee.ImageCollection(joined.map(prep))


def fetch_months(key, site, ms, refetch=False):
    """{month: int16 array (5, n, n)}, NODATA where no clear pixel that month."""
    import ee
    from concurrent.futures import ThreadPoolExecutor

    grid = site_grid(site)
    lat, lon = site["centre"]
    region = ee.Geometry.Point([lon, lat]).buffer(SITE_M)
    col = s2_clear(region)
    d = CACHE / key
    d.mkdir(parents=True, exist_ok=True)
    recent = set(ms[-2:])      # the last two months can still gain photos

    def one(m):
        f = d / f"{m}.npy"
        if f.exists() and not refetch and m not in recent:
            return m, np.load(f)
        t0 = pd.Period(m, "M").start_time
        img = (col.filterDate(t0.strftime("%Y-%m-%d"), (t0 + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d"))
               .median())
        img = ee.Image(ee.Algorithms.If(img.bandNames().size().gt(0), img,
                                        ee.Image.constant([0] * 5).rename(BANDS).updateMask(0)))
        img = img.select(BANDS).round().toInt16().unmask(NODATA)
        a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        arr = np.stack([a[b] for b in BANDS]).astype(np.int16)
        np.save(f, arr)
        return m, arr

    with ThreadPoolExecutor(6) as pool:
        out = dict(pool.map(one, ms))
    return out


def analyse(stack, ms, grid, seeds):
    """Outline, open-since month index per pixel (-1 outside), and the monthly table."""
    from scipy import ndimage

    ndvi, mndwi = stack[:, 3], stack[:, 4]
    valid = ndvi != NODATA
    open_ = valid & ((ndvi < BARE_NDVI) | (mndwi > WATER_MNDWI))
    n = ndvi.shape[1]

    recent = slice(len(ms) - NOW_MONTHS, None)
    nv = valid[recent].sum(0)
    share = np.divide(open_[recent].sum(0), nv, out=np.zeros(nv.shape), where=nv > 0)
    now = (share >= NOW_SHARE) & (nv >= 2)
    now = ndimage.binary_opening(now, np.ones((3, 3)))
    lab, _ = ndimage.label(now, np.ones((3, 3)))
    yy, xx = np.mgrid[:n, :n]
    seed = np.zeros_like(now)
    for la, lo in seeds:
        px, py = to_px(grid, la, lo)
        seed |= (xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2 <= (SEED_M / PX_M) ** 2
    keep = np.setdiff1d(np.unique(lab[seed & now]), [0])
    outline = np.isin(lab, keep)

    # first month after which the pixel stayed open in >= STAY_SHARE of its clear months
    nv_after = np.cumsum(valid[::-1], 0)[::-1]
    no_after = np.cumsum(open_[::-1], 0)[::-1]
    ok = (no_after >= STAY_SHARE * nv_after) & (nv_after > 0)
    since = np.where(ok.any(0), ok.argmax(0), -1)
    since = np.where(outline, np.where(since < 0, len(ms) - 1, since), -1)

    px_ha = PX_M * PX_M / 1e4
    rows = []
    for i, m in enumerate(ms):
        v = valid[i][outline]
        clear = float(v.mean()) if outline.any() else 0.0
        seen = float(open_[i][outline][v].mean() * outline.sum() * px_ha) if clear >= AREA_CLEAR else np.nan
        rows.append(dict(month=m, clear_share_site=round(float(valid[i].mean()), 2),
                         clear_share_pit=round(clear, 2),
                         open_ha_seen=round(seen, 2) if seen == seen else np.nan,
                         opened_ha=round(float(((since >= 0) & (since <= i)).sum() * px_ha), 2)))
    return outline, since, pd.DataFrame(rows)


def seed_check(stack, ms, grid, seeds, outline):
    """Print what the last six months look like at each flagged spot, to see why one was left out."""
    rec = stack[len(ms) - BASE_MONTHS:]
    for la, lo in seeds:
        px, py = (int(v) for v in to_px(grid, la, lo))
        win = rec[:, :, py - 2:py + 3, px - 2:px + 3]
        nd = np.where(win[:, 3] == NODATA, np.nan, win[:, 3] / 1000)
        mw = np.where(win[:, 4] == NODATA, np.nan, win[:, 4] / 1000)
        print(f"  spot {la:.5f},{lo:.5f}: in outline {bool(outline[py, px])}, NDVI by month "
              + " ".join(f"{v:.2f}" for v in np.nanmedian(nd.reshape(len(rec), -1), 1))
              + " | MNDWI " + " ".join(f"{v:.2f}" for v in np.nanmedian(mw.reshape(len(rec), -1), 1)), flush=True)


def rgb(arr):
    """uint8 true colour from the int16 B4, B3, B2 bands (same stretch as the evidence pack)."""
    x = np.clip(arr[:3].astype(np.float32) / 2200, 0, 1) ** (1 / 1.2)
    x = (x * 255).astype(np.uint8).transpose(1, 2, 0)
    x[arr[3] == NODATA] = (40, 40, 40)
    return x


def edge(mask):
    from scipy import ndimage
    return mask & ~ndimage.binary_erosion(mask)


def make_gif(key, site, stack, ms, outline, table, path):
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
        small = ImageFont.truetype("DejaVuSans.ttf", 11)
    except OSError:
        font, small = ImageFont.load_default(17), ImageFont.load_default(11)
    border = np.kron(edge(outline), np.ones((scale, scale), bool))
    frames, used = [], []
    for i, m in enumerate(ms):
        if table.clear_share_site[i] < FRAME_CLEAR:
            continue
        im = np.kron(rgb(stack[i]), np.ones((scale, scale, 1), np.uint8))
        im[border] = (255, 40, 40)
        img = Image.fromarray(im)
        d = ImageDraw.Draw(img)
        label = pd.Period(m, "M").strftime("%B %Y")
        d.rectangle([0, 0, img.width, 28], fill=(0, 0, 0))
        d.text((8, 4), label, font=font, fill=(255, 255, 255))
        d.text((img.width - 8, 8), f"opened so far: {table.opened_ha[i]:.1f} ha", font=small,
               fill=(255, 200, 200), anchor="ra")
        d.rectangle([0, img.height - 18, img.width, img.height], fill=(0, 0, 0))
        d.text((6, img.height - 15), f"{site['name']} · Sentinel-2 · {SITE_M / 1000:g} km across, north up",
               font=small, fill=(220, 220, 220))
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=96))
        used.append(m)
    if frames:
        durations = [450] * len(frames)
        durations[-1] = 2500
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return used


def year_colours(ms):
    import matplotlib

    years = sorted({int(m[:4]) for m in ms})
    cmap = matplotlib.colormaps["plasma"]
    return years, {y: cmap(0.08 + 0.84 * i / max(1, len(years) - 1)) for i, y in enumerate(years)}


def growth_figure(site, stack, ms, outline, since, table, made):
    """One A4-landscape figure: where the pit opened each year, and the area curves."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    recent = [i for i in range(len(ms) - BASE_MONTHS, len(ms))]
    base = np.where(stack[recent, :3] == NODATA, np.nan, stack[recent, :3].astype(float))
    base = np.nanmedian(base, 0)
    base_rgb = rgb(np.concatenate([np.nan_to_num(base, nan=0), stack[-1, 3:4] * 0], 0).astype(np.int16))
    years, col = year_colours(ms)
    yr = np.array([int(m[:4]) for m in ms])
    over = base_rgb.astype(float) / 255
    for y in years:
        sel = outline & (since >= 0) & (yr[np.clip(since, 0, None)] == y)
        over[sel] = np.array(col[y][:3])

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.94, site["name"], fontsize=17, weight="bold")
    lat, lon = site["centre"]
    t = table.dropna(subset=["opened_ha"])
    first, last = t.opened_ha.iloc[0], t.opened_ha.iloc[-1]
    fig.text(0.04, 0.905, f"Centre {lat:.4f}, {lon:.4f}  ·  open ground now {outline.sum() * PX_M ** 2 / 1e4:.1f} ha"
             f"  ·  already open in early 2019: {first:.1f} ha  ·  opened since: {last - first:.1f} ha", fontsize=10)
    ax = fig.add_axes([0.04, 0.1, 0.42, 0.76])
    ax.imshow(over)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"Colour: the year each part of the pit opened for good (background: Sentinel-2, last "
                 f"{BASE_MONTHS} months, {SITE_M / 1000:g} km across, north up)", fontsize=7.5)
    ax.legend(handles=[Patch(color=col[y], label=("2019 or before" if y == years[0] else str(y))) for y in years],
              loc="lower left", fontsize=7, framealpha=0.85)
    ax2 = fig.add_axes([0.53, 0.5, 0.43, 0.36])
    x = pd.PeriodIndex(table.month, freq="M").to_timestamp() + pd.Timedelta(days=14)
    ax2.plot(x, table.opened_ha, color="#b91c1c", lw=2, label="opened for good by then")
    ax2.plot(x, table.open_ha_seen, "o", ms=2.5, color="#555", alpha=0.6, label="open in that month's photos")
    ax2.set_ylabel("hectares", fontsize=9), ax2.tick_params(labelsize=8), ax2.grid(alpha=0.3)
    ax2.set_ylim(bottom=0)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_title("Area of the pit outline that is open ground (sand, soil or water)", fontsize=9.5)
    yearly = table.assign(year=table.month.str[:4]).groupby("year").opened_ha.last().diff()
    yearly.iloc[0] = np.nan
    ax3 = fig.add_axes([0.53, 0.25, 0.43, 0.17])
    ax3.bar(yearly.index[1:], yearly.values[1:], color=[col[int(y)] for y in yearly.index[1:]])
    ax3.set_ylabel("ha opened", fontsize=9), ax3.tick_params(labelsize=8), ax3.grid(alpha=0.3, axis="y")
    ax3.set_title("Newly opened each year", fontsize=9.5)
    fig.text(0.53, 0.2, (
        "How to read this: a pixel counts as opened for good from the first month after which it stayed bare\n"
        "or under water in at least 80% of its cloud-free photos. Months with too much cloud are left out of the\n"
        "grey dots but not of the red line. 10 m pixels: edges are uncertain by about one pixel (10 m).\n"
        "A sand pit, a building site and a widened road can look alike at this resolution. Not checked on the\n"
        "ground. Contains modified Copernicus Sentinel-2 data (ESA), via Google Earth Engine.\n"
        f"Prepared {made} with the Mahonda pilot pipeline (scripts/sugarcane/pit_timeline.py)."),
        fontsize=7.5, va="top")
    return fig


def strip_figure(site, stack, ms, outline, table):
    """A4 portrait: the clearest month of each half-year, dated, with today's outline."""
    import matplotlib.pyplot as plt

    halves = {}
    for i, m in enumerate(ms):
        h = f"{m[:4]}-{'H1' if int(m[5:]) <= 6 else 'H2'}"
        if table.clear_share_site[i] >= 0.6 and table.clear_share_site[i] > halves.get(h, (None, -1))[1]:
            halves[h] = (i, table.clear_share_site[i])
    picks = [v[0] for _, v in sorted(halves.items())]
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.05, 0.965, f"{site['name']}: image every six months", fontsize=14, weight="bold")
    fig.text(0.05, 0.948, "The clearest monthly Sentinel-2 image of each half-year. Red: the open ground today. "
             "Dark grey: cloud.", fontsize=8.5)
    cols, w, h = 4, 0.215, 0.135
    ys, xs = np.nonzero(edge(outline))
    for k, i in enumerate(picks[:24]):
        r, c = divmod(k, cols)
        ax = fig.add_axes([0.05 + c * (w + 0.015), 0.79 - r * (h + 0.022), w, h])
        ax.imshow(rgb(stack[i]))
        ax.plot(xs, ys, ",", color="#ff2020")
        ax.set_title(f"{pd.Period(ms[i], 'M').strftime('%b %Y')}  ·  {table.opened_ha[i]:.1f} ha", fontsize=7.5)
        ax.set_xticks([]), ax.set_yticks([])
    return fig


def cover(pdf, results, made):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.94, "Mahonda: how the sand pits grew, 2019 to now", fontsize=19, weight="bold")
    fig.text(0.06, 0.915, f"Prepared {made} from free Sentinel-2 satellite images, one per month.", fontsize=10)
    lines = ["Site                                      Open now   Open in 2019   Opened since   Centre (lat, lon)"]
    for key, (site, t, outline) in results.items():
        a0, a1 = t.opened_ha.iloc[0], t.opened_ha.iloc[-1]
        lat, lon = site["centre"]
        lines.append(f"{site['name'][:40]:<41} {outline.sum() / 100:>6.1f} ha  {a0:>9.1f} ha  {a1 - a0:>10.1f} ha"
                     f"   {lat:.4f}, {lon:.4f}")
    fig.text(0.06, 0.88, "\n".join(lines), family="monospace", fontsize=7.5, va="top")
    fig.text(0.06, 0.78, (
        "For each site the following pages show where the pit opened in each year, how its area grew month by "
        "month,\nand one dated image per half-year. An animation with one frame per clear month is kept with the "
        "dashboard\n(data/processed/dashboard/timeline/).\n\n"
        "What this is and is not: satellite evidence that the ground here lost its vegetation and stayed bare or "
        "flooded,\nand when. It does not show who dug or why, and none of it has been checked on the ground."),
        fontsize=8.5, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main(refetch=False, end=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from common import ee_init
    ee_init()
    ms = months(end=end)
    made = date.today().isoformat()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables, results, figs = [], {}, []
    for key, site in SITES.items():
        arrs = fetch_months(key, site, ms, refetch)
        stack = np.stack([arrs[m] for m in ms])
        grid = site_grid(site)
        outline, since, t = analyse(stack, ms, grid, site["seeds"])
        seed_check(stack, ms, grid, site["seeds"], outline)
        used = make_gif(key, site, stack, ms, outline, t, OUT_DIR / f"{key}_timeline.gif")
        g = growth_figure(site, stack, ms, outline, since, t, made)
        g.savefig(OUT_DIR / f"{key}_growth.png", dpi=110)
        figs += [g, strip_figure(site, stack, ms, outline, t)]
        results[key] = (site, t, outline)
        tables.append(t.assign(site=key))
        print(f"{key}: {outline.sum() / 100:.1f} ha open now, {t.opened_ha.iloc[0]:.1f} ha already open in "
              f"{ms[0]}, {len(used)} clear months in the animation", flush=True)
        print(t.assign(year=t.month.str[:4]).groupby("year").agg(opened_ha=("opened_ha", "last"),
              clear_months=("clear_share_site", lambda s: int((s >= FRAME_CLEAR).sum()))).to_string(), flush=True)
    pd.concat(tables)[["site", "month", "clear_share_site", "clear_share_pit", "open_ha_seen", "opened_ha"]] \
        .to_csv(OUT_CSV, index=False)
    with PdfPages(OUT_PDF) as pdf:
        cover(pdf, results, made)
        for f in figs:
            pdf.savefig(f)
            plt.close(f)
    print("written", OUT_DIR)
    return OUT_DIR


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refetch", action="store_true", help="read every month again from Earth Engine")
    ap.add_argument("--end", help="last month, YYYY-MM (default: this month)")
    a = ap.parse_args()
    main(a.refetch, a.end)
