"""Temporal summary of the Mahonda NISAR windows (averaging over dates cuts speckle).

Crop type in this AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:
    python scripts/nisar_timeseries_summary.py [input_dir]     # default: data/processed/nisar_mahonda

Reads every <date>_<track>_<dir>_<frame>_<mode>.tif in the folder, groups them by pass
(track/direction/frame/mode), and writes to data/processed/previews/:
    nisar_mean_maps.png       per pass: mean HV (dB), local anomaly (mean HV minus a local median),
                              temporal variability (std of HV dB over dates); red line = AOI polygon
    nisar_polygon_series.png  per-date median HH and HV (dB) inside the polygon, all passes
Also prints a per-date table and the share of polygon pixels clearly below their surroundings.
"""
import sys, os, glob, warnings
from collections import defaultdict
from datetime import datetime

import numpy as np
import rasterio
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

IN_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/processed/nisar_mahonda"
OUT_DIR = "data/processed/previews"
WIN = 31        # local-median window in pixels (31 px = 310 m at 10 m)
ANOM_DB = 3.0   # "clearly below its surroundings" threshold, in dB

# ---- group files by pass ------------------------------------------------------------------
passes = defaultdict(list)
for path in sorted(glob.glob(os.path.join(IN_DIR, "*.tif"))):
    parts = os.path.basename(path)[:-4].split("_")
    if len(parts) != 5:
        print("skipping unexpected filename:", os.path.basename(path))
        continue
    date, track, direction, frame, mode = parts
    passes[(track, direction, frame, mode)].append((date, path))
if not passes:
    sys.exit(f"No GeoTIFFs found in {IN_DIR}")


def read_pass(items):
    dates, hh, hv, inside, meta = [], [], [], None, None
    for date, path in sorted(items):
        with rasterio.open(path) as src:
            a = src.read([1, 2, 4])  # HH_dB, HV_dB, in_polygon
            if meta is None:
                meta, inside = (src.bounds, a[0].shape), a[2] > 0.5
            elif a[0].shape != meta[1]:
                print("  skipping (shape differs):", path)
                continue
        dates.append(datetime.strptime(date, "%Y%m%d"))
        hh.append(a[0])
        hv.append(a[1])
    return dates, np.stack(hh), np.stack(hv), inside, meta


def mean_db(stack_db):
    """Average in linear power, then convert back to dB (the right way to average backscatter)."""
    lin = np.where(np.isfinite(stack_db), 10 ** (stack_db / 10), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return 10 * np.log10(np.nanmean(lin, axis=0))


def local_anomaly(img):
    fill = np.where(np.isfinite(img), img, np.nanmedian(img))
    return img - median_filter(fill, size=WIN, mode="reflect")


# ---- per-pass maps ------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
fig, axes = plt.subplots(len(passes), 3, figsize=(15, 6.2 * len(passes)), squeeze=False)
series = {}
print(f"{'pass':<22}{'date':<10}{'HH med dB':>10}{'HV med dB':>10}")
for row, (key, items) in enumerate(sorted(passes.items())):
    dates, hh, hv, inside, (bounds, _) = read_pass(items)
    label = f"track {key[0]} {key[1]} frame {key[2]} mode {key[3]} ({len(dates)} dates)"
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)

    hh_med = [np.nanmedian(h[inside]) for h in hh]
    hv_med = [np.nanmedian(v[inside]) for v in hv]
    series[key] = (dates, hh_med, hv_med)
    for d, a, b in zip(dates, hh_med, hv_med):
        print(f"{'/'.join(key):<22}{d:%Y-%m-%d}  {a:>9.1f} {b:>9.1f}")

    m = mean_db(hv)
    anom = local_anomaly(m)
    std = np.nanstd(hv, axis=0)
    low = np.nanmean(anom[inside] < -ANOM_DB)
    print(f"  -> {low:.1%} of polygon pixels are more than {ANOM_DB:g} dB below their local median in the mean HV map\n")

    lo, hi = np.nanpercentile(m, [2, 98])
    panels = [
        (m, "gray", lo, hi, "Mean HV (dB)"),
        (anom, "RdBu", -4, 4, f"Mean HV minus {WIN}-px local median (dB)"),
        (std, "viridis", 0, np.nanpercentile(std, 98), "Std of HV over dates (dB)"),
    ]
    for ax, (img, cmap, vmin, vmax, title) in zip(axes[row], panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin="upper")
        ax.contour(inside.astype(float), levels=[0.5], colors="red", linewidths=1.1,
                   origin="upper", extent=extent)
        ax.set_title(f"{title}\n{label}", fontsize=9)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        plt.colorbar(im, ax=ax, shrink=0.75)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "nisar_mean_maps.png"), dpi=130)

# ---- per-date polygon medians -------------------------------------------------------------
fig2, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
for key, (dates, hh_med, hv_med) in sorted(series.items()):
    name = f"{key[1]} (track {key[0]}, mode {key[3]})"
    a1.plot(dates, hv_med, marker="o", label=name)
    a2.plot(dates, hh_med, marker="o", label=name)
a1.set_ylabel("Median HV in polygon (dB)")
a2.set_ylabel("Median HH in polygon (dB)")
for a in (a1, a2):
    a.grid(alpha=0.3)
a1.legend()
a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
fig2.autofmt_xdate()
fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "nisar_polygon_series.png"), dpi=130)
print("wrote", os.path.join(OUT_DIR, "nisar_mean_maps.png"), "and", os.path.join(OUT_DIR, "nisar_polygon_series.png"))