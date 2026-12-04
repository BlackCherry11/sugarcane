import glob, os, warnings
import numpy as np, pandas as pd, rasterio
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.warp import transform as warp_transform

K = 5          # spot size in pixels (5 x 10 m = 50 m)
THRESH = 4.0   # dB below the rest of the field, on both passes
OUT = "data/processed/dashboard/mahonda_disturbances.csv"
warnings.filterwarnings("ignore", category=RuntimeWarning)

with rasterio.open("data/processed/nisar_mahonda_fields.tif") as s:
    ids = s.read(1); tf = s.transform; crs = s.crs

by = {"A": {}, "D": {}}
for f in sorted(glob.glob("data/processed/nisar_mahonda/*.tif")):
    d, _, p = os.path.basename(f).split("_")[:3]
    with rasterio.open(f) as s:
        by[p][d] = s.read(2).astype("float32")
dates = sorted(by["A"])
A = np.stack([by["A"][d] for d in dates])
D = np.stack([by["D"][d] for d in dates])
print("dates:", len(dates), "| fields:", len(np.unique(ids)) - 1, "| spot:", K * 10, "m | threshold:", THRESH, "dB")

def longest_run(q):
    best, start, cur, cs = 0, 0, 0, 0
    for i, v in enumerate(q):
        if v:
            if cur == 0: cs = i
            cur += 1
            if cur > best: best, start = cur, cs
        else:
            cur = 0
    return best, start

cands, tested = [], 0
for fid in np.unique(ids[ids > 0]):
    fm = ids == fid
    rr, cc = np.where(fm)
    fa, fd = A[:, rr, cc], D[:, rr, cc]
    inside = sliding_window_view(fm, (K, K)).all(axis=(2, 3))
    found = []
    for r, c in zip(*np.where(inside)):
        sp = (rr >= r) & (rr < r + K) & (cc >= c) & (cc < c + K)
        if (~sp).sum() < 25:
            continue
        tested += 1
        gA = np.nanmedian(fa[:, sp], axis=1) - np.nanmedian(fa[:, ~sp], axis=1)
        gD = np.nanmedian(fd[:, sp], axis=1) - np.nanmedian(fd[:, ~sp], axis=1)
        s_t = np.minimum(-gA, -gD)               # drop size that BOTH passes show, per date
        s_t = np.where(np.isnan(s_t), -np.inf, s_t)
        strength = float(np.max(np.minimum(s_t[1:], s_t[:-1])))   # holds on two dates in a row
        if strength < THRESH:
            continue
        run, start = longest_run(s_t >= THRESH)
        found.append((strength, r, c, run, start, float(s_t[-1])))
    found.sort(reverse=True)                      # strongest first, then drop overlaps
    kept = []
    for st, r, c, run, start, last in found:
        if all(abs(r - r2) >= K or abs(c - c2) >= K for _, r2, c2, *_ in kept):
            kept.append((st, r, c, run, start, last))
    for st, r, c, run, start, last in kept:
        x, y = tf * (c + K / 2, r + K / 2)
        lon, lat = warp_transform(crs, "EPSG:4326", [x], [y])
        cands.append({"field_id": int(fid), "lat": lat[0], "lon": lon[0],
                      "strength_db": round(st, 1), "size_m": K * 10,
                      "first_seen": dates[start], "n_dates": run,
                      "still_present": bool(last >= THRESH / 2)})

df = pd.DataFrame(cands)
if len(df):
    df = df.sort_values("strength_db", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
df.to_csv(OUT, index=False)
print(f"{tested} spots tested | {len(df)} separate flagged spots in {df.field_id.nunique() if len(df) else 0} fields")
if len(df):
    print("still present on the last date:", int(df.still_present.sum()))
    print(df.head(15).to_string(index=False))
    print("\nflags in the cleanest harvest fields (59, 68, 58, 67):", df[df.field_id.isin([59, 68, 58, 67])].field_id.value_counts().to_dict())
