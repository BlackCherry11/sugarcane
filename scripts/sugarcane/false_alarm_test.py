import glob, os
import numpy as np, pandas as pd, rasterio

N_PER_FIELD = 300
SIZES = [3, 5, 7]
THRESHOLDS = [2, 3, 4, 5]
rng = np.random.default_rng(0)

with rasterio.open("data/processed/nisar_mahonda_fields.tif") as s:
    ids = s.read(1)

by = {"A": {}, "D": {}}
for f in sorted(glob.glob("data/processed/nisar_mahonda/*.tif")):
    d, _, p = os.path.basename(f).split("_")[:3]
    with rasterio.open(f) as s:
        by[p][d] = s.read(2).astype("float32")
dates = sorted(by["A"])
A = np.stack([by["A"][d] for d in dates])
D = np.stack([by["D"][d] for d in dates])
print("dates:", len(dates), "| fields:", len(np.unique(ids)) - 1)

def run_len_min(g):  # best "persists on two dates in a row" strength
    a = np.abs(g)
    return float(np.max(np.minimum(a[1:], a[:-1])))

rows = []
for fid in np.unique(ids[ids > 0]):
    fm = ids == fid
    rr, cc = np.where(fm)
    for k in SIZES:
        cands = [(r, c) for r, c in zip(rr, cc)
                 if r + k <= ids.shape[0] and c + k <= ids.shape[1]
                 and (ids[r:r + k, c:c + k] == fid).all()]
        if len(cands) < 10:
            continue
        pick = rng.choice(len(cands), size=min(N_PER_FIELD, len(cands)), replace=False)
        for i in pick:
            r, c = cands[i]
            sm = np.zeros(ids.shape, bool); sm[r:r + k, c:c + k] = True
            rest = fm & ~sm
            gA = np.nanmedian(A[:, sm], axis=1) - np.nanmedian(A[:, rest], axis=1)
            gD = np.nanmedian(D[:, sm], axis=1) - np.nanmedian(D[:, rest], axis=1)
            gB = (gA + gD) / 2
            rows.append({"field_id": int(fid), "size_px": k,
                         "page_strength": run_len_min(gB),
                         "strict_strength": min(run_len_min(gA), run_len_min(gD))})

df = pd.DataFrame(rows)
df.to_csv("data/processed/false_alarm_spots.csv", index=False)

print(f"\n{len(df)} random healthy spots")
print("false-alarm rate (share of spots flagged), by spot size and dB threshold")
for k in SIZES:
    s = df[df.size_px == k]
    print(f"\n{k}x{k} px ({k * 10} m), n = {len(s)}")
    for t in THRESHOLDS:
        print(f"  {t} dB: page rule {(s.page_strength >= t).mean():6.1%} | both passes agree {(s.strict_strength >= t).mean():6.1%}")

s = df[df.size_px == 3]
rate = s.groupby("field_id").apply(lambda g: (g.page_strength >= 3).mean()).sort_values(ascending=False)
print("\nfields with the highest 30 m false-alarm rate at 3 dB (page rule):")
print(rate.head(10).round(2).to_string())
print("fields with zero false alarms:", int((rate == 0).sum()), "of", len(rate))