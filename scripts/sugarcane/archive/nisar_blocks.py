"""Segment the Mahonda AOI into field blocks from NISAR and plot per-block HV through time.

Crop type in this AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:
    python scripts/nisar_blocks.py [--scale 150] [--min 150] [input_dir]

  --scale  segmentation coarseness (higher = fewer, bigger blocks). Default 150.
  --min    smallest block in pixels (150 px = 1.5 ha at 10 m). Default 150.

Features used for segmentation (both passes combined): mean HV, mean HH, temporal std of HV.
Outputs:
  data/processed/nisar_mahonda_blocks.tif   block id per pixel (0 = none), same grid as the windows
  data/processed/nisar_mahonda_blocks.csv   per-block stats
  data/processed/previews/nisar_blocks.png          block outlines + ids on mean HV
  data/processed/previews/nisar_block_heatmap.png   per-block HV deviation from its own median, by date
  data/processed/previews/nisar_block_series.png    HV time series of the most variable blocks
Blocks are in-polygon if at least half of their pixels are inside the hand-drawn AOI.
"""
import sys, os, glob, csv, warnings
from collections import defaultdict
from datetime import datetime

import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter
from skimage.segmentation import felzenszwalb, find_boundaries
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

args = sys.argv[1:]


def opt(name, default):
    if name in args:
        i = args.index(name)
        v = type(default)(args[i + 1])
        del args[i:i + 2]
        return v
    return default


SCALE = opt("--scale", 150.0)
MIN_PX = opt("--min", 150)
IN_DIR = args[0] if args else "data/processed/nisar_mahonda"
OUT_DIR = "data/processed/previews"
TOP_N = 40      # blocks in the heatmap
SER_N = 8       # blocks in the line plot

# ---- load ---------------------------------------------------------------------------------
passes = defaultdict(list)
for path in sorted(glob.glob(os.path.join(IN_DIR, "*.tif"))):
    p = os.path.basename(path)[:-4].split("_")
    if len(p) == 5:
        passes[tuple(p[1:])].append((p[0], path))
if not passes:
    sys.exit(f"No GeoTIFFs found in {IN_DIR}")

data, profile, inside = {}, None, None
for key, items in sorted(passes.items()):
    dates, hh, hv = [], [], []
    for date, path in sorted(items):
        with rasterio.open(path) as src:
            a = src.read([1, 2, 4])
            if profile is None:
                profile, inside = src.profile, a[2] > 0.5
            if a[0].shape != inside.shape:
                print("skipping (shape differs):", path)
                continue
        dates.append(datetime.strptime(date, "%Y%m%d"))
        hh.append(a[0]); hv.append(a[1])
    data[key] = (dates, np.stack(hh), np.stack(hv))
    print(f"loaded {key}: {len(dates)} dates")
H, W = inside.shape


def mean_db(s):
    lin = np.where(np.isfinite(s), 10 ** (s / 10), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return 10 * np.log10(np.nanmean(lin, axis=0))


# ---- segmentation features (both passes combined) -----------------------------------------
mhv = np.nanmean([mean_db(v[2]) for v in data.values()], axis=0)
mhh = np.nanmean([mean_db(v[1]) for v in data.values()], axis=0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    sd = np.nanmean([np.nanstd(v[2], axis=0) for v in data.values()], axis=0)


def norm(a):
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    lo, hi = np.percentile(a, [2, 98])
    return gaussian_filter(np.clip((a - lo) / (hi - lo + 1e-9), 0, 1), 1.0)


feat = np.dstack([norm(mhv), norm(mhh), norm(sd)])
labels = felzenszwalb(feat, scale=SCALE, sigma=0.5, min_size=MIN_PX, channel_axis=-1) + 1
ids = np.unique(labels)
print(f"{len(ids)} blocks (scale={SCALE:g}, min={MIN_PX} px)")

order = np.argsort(labels.ravel(), kind="stable")
sl = labels.ravel()[order]
starts = np.searchsorted(sl, ids)
groups = np.split(order, starts[1:])
npx = np.array([len(g) for g in groups])
frac_in = np.array([inside.ravel()[g].mean() for g in groups])
cy = np.array([(g // W).mean() for g in groups]); cx = np.array([(g % W).mean() for g in groups])

# ---- per-block series (median HV per date, per pass) --------------------------------------
series = {}
for key, (dates, hh, hv) in data.items():
    flat = hv.reshape(len(dates), -1)
    series[key] = np.array([[np.nanmedian(flat[t, g]) for t in range(len(dates))] for g in groups])  # (B,T)

var = np.mean([np.nanstd(s, axis=1) for s in series.values()], axis=0)
mean_block = np.mean([np.nanmedian(s, axis=1) for s in series.values()], axis=0)
isin = frac_in >= 0.5

# ---- outputs ------------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
prof = profile.copy(); prof.update(count=1, dtype="int32", nodata=0)
with rasterio.open("data/processed/nisar_mahonda_blocks.tif", "w", **prof) as dst:
    dst.write(labels.astype("int32"), 1)
    dst.set_band_description(1, "block_id")
with open("data/processed/nisar_mahonda_blocks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["block_id", "area_ha", "frac_in_polygon", "median_HV_dB", "HV_temporal_std_dB"])
    for i, b in enumerate(ids):
        w.writerow([b, round(npx[i] * 0.01, 2), round(frac_in[i], 2), round(mean_block[i], 1), round(var[i], 2)])
print(f"{isin.sum()} blocks in polygon; median size {np.median(npx[isin]) * 0.01:.1f} ha "
      f"(range {npx[isin].min() * 0.01:.1f}-{npx[isin].max() * 0.01:.1f} ha)")

# block outline map
fig, ax = plt.subplots(figsize=(9, 11.5))
b = rasterio.transform.array_bounds(H, W, profile["transform"])  # (W,S,E,N)
ext = (b[0], b[2], b[1], b[3])
lo, hi = np.nanpercentile(mhv, [2, 98])
ax.imshow(mhv, cmap="gray", vmin=lo, vmax=hi, extent=ext, origin="upper")
edge = find_boundaries(labels, mode="inner").astype(float)
ax.imshow(np.ma.masked_where(edge == 0, edge), cmap="autumn", alpha=0.9, extent=ext, origin="upper")
ax.contour(inside.astype(float), levels=[0.5], colors="cyan", linewidths=1.2, origin="upper", extent=ext)
px = profile["transform"].a
for i, bid in enumerate(ids):
    if npx[i] >= 300:
        ax.text(ext[0] + cx[i] * px, ext[3] - cy[i] * px, str(bid), color="yellow", fontsize=6, ha="center", va="center")
ax.set_title(f"NISAR blocks: {len(ids)} total, {isin.sum()} in polygon (cyan). Labels = block id")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "nisar_blocks.png"), dpi=130); plt.close(fig)

# heatmap + line plot for the most variable in-polygon blocks
cand = np.where(isin)[0]
top = cand[np.argsort(-var[cand])][:TOP_N]
fig, axs = plt.subplots(1, len(series), figsize=(7 * len(series), 0.28 * len(top) + 2.5), squeeze=False)
for ax, (key, s) in zip(axs[0], sorted(series.items())):
    dates = data[key][0]
    dev = s[top] - np.nanmedian(s[top], axis=1, keepdims=True)
    im = ax.imshow(dev, cmap="RdBu", vmin=-4, vmax=4, aspect="auto")
    ax.set_yticks(range(len(top))); ax.set_yticklabels([str(ids[i]) for i in top], fontsize=6)
    ax.set_xticks(range(len(dates))); ax.set_xticklabels([d.strftime("%d %b") for d in dates], rotation=60, fontsize=7)
    ax.set_title(f"HV minus block's own median (dB)\ntrack {key[0]} {key[1]}", fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "nisar_block_heatmap.png"), dpi=130); plt.close(fig)

fig, axs = plt.subplots(len(series), 1, sharex=True, figsize=(10, 4.2 * len(series)), squeeze=False)
for ax, (key, s) in zip(axs[:, 0], sorted(series.items())):
    for i in top[:SER_N]:
        ax.plot(data[key][0], s[i], marker="o", ms=3, label=f"block {ids[i]} ({npx[i] * 0.01:.1f} ha)")
    ax.set_ylabel("Median HV (dB)"); ax.set_title(f"track {key[0]} {key[1]}", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
axs[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "nisar_block_series.png"), dpi=130)
print("wrote nisar_blocks.png, nisar_block_heatmap.png, nisar_block_series.png, nisar_mahonda_blocks.tif/.csv")