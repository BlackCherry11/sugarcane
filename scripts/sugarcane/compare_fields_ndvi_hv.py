import numpy as np, pandas as pd, matplotlib.pyplot as plt

hv = (pd.read_csv("data/processed/fields_nisar_series.csv", parse_dates=["date"])
      .groupby(["field_id", "date"]).hv_db.mean().reset_index())
nd = pd.read_csv("data/processed/s2_field_ndvi.csv", parse_dates=["date"])
nd = nd[(nd.valid_frac >= 0.95) & nd.ndvi.notna()]

def biggest_drop(d, col):
    d = d.sort_values("date")
    if len(d) < 3:
        return None
    v, t = d[col].values, d.date.values
    k = int(np.argmin(np.diff(v)))
    return {"drop": float(v[k + 1] - v[k]), "t0": t[k], "t1": t[k + 1]}

def mid(r):
    return r["t0"] + (r["t1"] - r["t0"]) / 2

D = np.timedelta64(1, "D")
rows = []
for fid in sorted(hv.field_id.unique()):
    h = hv[hv.field_id == fid]
    n = nd[nd.field_id == fid]
    bh, bn = biggest_drop(h, "hv_db"), biggest_drop(n, "ndvi")
    if bh is None or bn is None:
        continue
    d0 = h.date.min()
    x = np.interp((h.sort_values("date").date - d0).dt.days,
                  (n.sort_values("date").date - d0).dt.days, n.sort_values("date").ndvi)
    corr = np.corrcoef(x, h.sort_values("date").hv_db)[0, 1]
    rows.append({
        "field_id": fid, "hv_drop_db": round(bh["drop"], 1), "ndvi_drop": round(bn["drop"], 2),
        "hv_window": f"{pd.Timestamp(bh['t0']):%d %b}-{pd.Timestamp(bh['t1']):%d %b}",
        "ndvi_window": f"{pd.Timestamp(bn['t0']):%d %b}-{pd.Timestamp(bn['t1']):%d %b}",
        "hv_width_d": int((bh["t1"] - bh["t0"]) / D), "ndvi_width_d": int((bn["t1"] - bn["t0"]) / D),
        "gap_days": round((mid(bh) - mid(bn)) / D, 1),
        "corr": round(corr, 2),
        "real_drop": bool(bh["drop"] <= -3 and bn["drop"] <= -0.15),
        "n_clear": len(n),
    })

out = pd.DataFrame(rows)
out.to_csv("data/processed/fields_ndvi_hv_comparison.csv", index=False)

real = out[out.real_drop].sort_values("gap_days")
print(len(out), "fields compared |", len(real), "with a real drop in both sensors")
print(real.drop(columns="real_drop").to_string(index=False))
print("gap_days among real drops: median %.1f, IQR %.1f to %.1f" % (
    real.gap_days.median(), real.gap_days.quantile(.25), real.gap_days.quantile(.75)))
print("real drops where |gap| <= both window widths (indistinguishable from 0):",
      int((real.gap_days.abs() <= real[["hv_width_d", "ndvi_width_d"]].min(axis=1)).sum()))

focus = [f for f in [26, 27, 57, 78, 56, 66] if f in set(out.field_id)]
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
for ax, f in zip(axes.ravel(), focus):
    h = hv[hv.field_id == f].sort_values("date"); n = nd[nd.field_id == f].sort_values("date")
    ax.plot(h.date, h.hv_db, "o-", color="tab:blue"); ax.set_ylabel("HV (dB)", color="tab:blue")
    a2 = ax.twinx(); a2.plot(n.date, n.ndvi, "s--", color="tab:green"); a2.set_ylabel("NDVI", color="tab:green")
    ax.set_title(f"field {f}"); ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig("data/processed/previews/fields_ndvi_vs_hv.png", dpi=150)