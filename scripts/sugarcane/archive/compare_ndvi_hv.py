import re, glob, os
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HV_BAND = 2                 # band order: HH_dB, HV_dB, mask, in_polygon
MIN_NDVI_DROP = 0.20
MIN_HV_DROP = 3.0           # dB
MIN_VALID = 0.8
FOCUS = [80, 215, 129, 174, 59, 164, 173]

blocks_path = "data/processed/nisar_mahonda_blocks.tif"
ndvi_path = "data/processed/s2_block_ndvi.csv"
scene_glob = "data/processed/nisar_mahonda/*.tif"

with rasterio.open(blocks_path) as src:
    blocks = src.read(1)
print("block raster shape:", blocks.shape)

# --- per-date block HV (median per file, then mean across passes) ---
rows = []
for f in sorted(glob.glob(scene_glob)):
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", os.path.basename(f))
    if not m:
        print("skip (no date):", f); continue
    date = pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    with rasterio.open(f) as src:
        hv = src.read(HV_BAND).astype("float64")
    if hv.shape != blocks.shape:
        print("skip (shape mismatch):", f, hv.shape); continue
    df = pd.DataFrame({"b": blocks.ravel(), "v": hv.ravel()}).dropna()
    med = df.groupby("b")["v"].median()
    for b, v in med.items():
        rows.append((int(b), date, v))
hv_all = pd.DataFrame(rows, columns=["block_id", "date", "hv"])
hv_df = hv_all.groupby(["block_id", "date"], as_index=False)["hv"].mean()
print("HV dates:", hv_df["date"].nunique(), " blocks:", hv_df["block_id"].nunique())

# --- NDVI ---
nd = pd.read_csv(ndvi_path, parse_dates=["date"])
nd = nd[nd["valid_frac"] >= MIN_VALID].dropna(subset=["ndvi"])

def biggest_drop(dates, vals):
    """Largest fall between consecutive observations -> (drop, start, end)."""
    if len(vals) < 2:
        return 0.0, None, None
    d = vals[:-1] - vals[1:]
    i = int(np.argmax(d))
    return float(d[i]), dates[i], dates[i + 1]

def mid(a, b):
    return a + (b - a) / 2

out = []
for b in sorted(set(nd["block_id"]) & set(hv_df["block_id"])):
    n = nd[nd["block_id"] == b].sort_values("date")
    h = hv_df[hv_df["block_id"] == b].sort_values("date")
    nd_drop, n0, n1 = biggest_drop(n["date"].to_numpy(), n["ndvi"].to_numpy())
    hv_drop, h0, h1 = biggest_drop(h["date"].to_numpy(), h["hv"].to_numpy())
    rec = {"block_id": b, "n_ndvi": len(n), "ndvi_drop": round(nd_drop, 3),
           "hv_drop_dB": round(hv_drop, 2)}
    ok = nd_drop >= MIN_NDVI_DROP and hv_drop >= MIN_HV_DROP
    if ok:
        n0, n1, h0, h1 = map(pd.Timestamp, (n0, n1, h0, h1))
        rec.update({
            "ndvi_win": f"{n0:%d %b}-{n1:%d %b}",
            "ndvi_win_days": (n1 - n0).days,
            "hv_win": f"{h0:%d %b}-{h1:%d %b}",
            "gap_days": (mid(h0, h1) - mid(n0, n1)).days,
        })
    else:
        rec["note"] = "no clear drop in one or both series"
    # correlation: NDVI interpolated to HV dates, inside NDVI date range
    tn = n["date"].astype("int64").to_numpy() / 8.64e13
    th = h["date"].astype("int64").to_numpy() / 8.64e13
    inside = (th >= tn.min()) & (th <= tn.max()) if len(tn) > 1 else np.zeros(len(th), bool)
    if inside.sum() >= 5:
        ni = np.interp(th[inside], tn, n["ndvi"].to_numpy())
        rec["corr"] = round(float(np.corrcoef(ni, h["hv"].to_numpy()[inside])[0, 1]), 2)
    out.append(rec)

res = pd.DataFrame(out)
res.to_csv("data/processed/ndvi_hv_drop_comparison.csv", index=False)

pd.set_option("display.width", 200)
print("\nBlocks with a clear drop in both series:")
clear = res[res.get("gap_days").notna()] if "gap_days" in res else res.iloc[0:0]
print(clear.sort_values("gap_days").to_string(index=False))
if len(clear):
    print(f"\nclear blocks: {len(clear)}  median gap: {clear['gap_days'].median():.0f} d  "
          f"(positive = HV later)")
print("\nFocus blocks:")
print(res[res["block_id"].isin(FOCUS)].to_string(index=False))

# --- plot ---
fb = [b for b in FOCUS if b in set(nd["block_id"])]
fig, axes = plt.subplots(len(fb), 1, figsize=(9, 2.3 * len(fb)), sharex=True)
axes = np.atleast_1d(axes)
for ax, b in zip(axes, fb):
    n = nd[nd["block_id"] == b].sort_values("date")
    h = hv_df[hv_df["block_id"] == b].sort_values("date")
    ax.plot(n["date"], n["ndvi"], "o-", color="tab:green", ms=3)
    ax.set_ylabel(f"block {b}\nNDVI", color="tab:green")
    ax2 = ax.twinx()
    ax2.plot(h["date"], h["hv"], "s-", color="tab:blue", ms=3)
    ax2.set_ylabel("HV dB", color="tab:blue")
fig.tight_layout()
fig.savefig("data/processed/previews/ndvi_vs_hv_blocks.png", dpi=150)
print("\nwrote data/processed/ndvi_hv_drop_comparison.csv and previews/ndvi_vs_hv_blocks.png")