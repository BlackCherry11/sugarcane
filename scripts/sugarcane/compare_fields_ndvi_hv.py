"""Compare each field's radar (HV) and greenness (NDVI) over the season and find its biggest drops.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/compare_fields_ndvi_hv.py           # writes the comparison table
    python scripts/sugarcane/compare_fields_ndvi_hv.py --plot    # also saves a preview figure of six fields

Inputs : data/processed/fields_nisar_series.csv (ascending and descending averaged per date)
         data/processed/s2_field_ndvi.csv (only photos with at least 95% of the field clear)
Output : data/processed/fields_ndvi_hv_comparison.csv, read by app.py. One row per field:
         biggest drop between consecutive dates for each sensor, when it happened, their timing gap,
         season correlation, whether both sensors dropped (real_drop), and the field status
         from sugarcane_rules.py.
"""
import argparse

import numpy as np
import pandas as pd

from common import COMPARISON_CSV, HV_SERIES, NDVI_CSV, PREVIEWS
from sugarcane_rules import both_dropped, field_status

MIN_CLEAR = 0.95
D = np.timedelta64(1, "D")


def biggest_drop(d, col):
    d = d.sort_values("date")
    if len(d) < 3:
        return None
    v, t = d[col].values, d.date.values
    k = int(np.argmin(np.diff(v)))
    return {"drop": float(v[k + 1] - v[k]), "t0": t[k], "t1": t[k + 1]}


def mid(r):
    return r["t0"] + (r["t1"] - r["t0"]) / 2


def window(r):
    return f"{pd.Timestamp(r['t0']):%d %b}-{pd.Timestamp(r['t1']):%d %b}"


def load(hv_path=HV_SERIES, ndvi_path=NDVI_CSV):
    hv = (pd.read_csv(hv_path, parse_dates=["date"])
          .groupby(["field_id", "date"]).hv_db.mean().reset_index())
    nd = pd.read_csv(ndvi_path, parse_dates=["date"])
    nd = nd[(nd.valid_frac >= MIN_CLEAR) & nd.ndvi.notna()]
    return hv, nd


def compare(hv, nd):
    rows = []
    for fid, h in hv.groupby("field_id"):
        h = h.sort_values("date")
        n = nd[nd.field_id == fid].sort_values("date")
        bh, bn = biggest_drop(h, "hv_db"), biggest_drop(n, "ndvi")
        if bh is None or bn is None:
            continue
        d0 = h.date.min()
        x = np.interp((h.date - d0).dt.days, (n.date - d0).dt.days, n.ndvi)
        real = bool(both_dropped(bh["drop"], bn["drop"]))
        hv_drop = round(bh["drop"], 1)
        rows.append({
            "field_id": fid, "hv_drop_db": hv_drop, "ndvi_drop": round(bn["drop"], 2),
            "hv_window": window(bh), "ndvi_window": window(bn),
            "hv_width_d": int((bh["t1"] - bh["t0"]) / D), "ndvi_width_d": int((bn["t1"] - bn["t0"]) / D),
            "gap_days": round((mid(bh) - mid(bn)) / D, 1),
            "corr": round(np.corrcoef(x, h.hv_db)[0, 1], 2),
            "real_drop": real,
            "n_clear": len(n),
            "status": field_status(hv_drop, real),  # same rounded value the dashboard reads
        })
    return pd.DataFrame(rows)


def report(out):
    real = out[out.real_drop].sort_values("gap_days")
    print(len(out), "fields compared |", len(real), "with a drop in both sensors |",
          out.status.value_counts().reindex(["Changed sharply", "Changed", "No change"], fill_value=0).to_dict())
    if len(real):
        print("gap_days among drops in both sensors: median %.1f, IQR %.1f to %.1f" % (
            real.gap_days.median(), real.gap_days.quantile(.25), real.gap_days.quantile(.75)))
        print("of those, |gap| within both window widths (indistinguishable from 0):",
              int((real.gap_days.abs() <= real[["hv_width_d", "ndvi_width_d"]].min(axis=1)).sum()))


def plot(hv, nd, out, focus=(26, 27, 57, 78, 56, 66)):
    import matplotlib.pyplot as plt

    focus = [f for f in focus if f in set(out.field_id)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for ax, f in zip(axes.ravel(), focus):
        h, n = hv[hv.field_id == f].sort_values("date"), nd[nd.field_id == f].sort_values("date")
        ax.plot(h.date, h.hv_db, "o-", color="tab:blue")
        ax.set_ylabel("HV (dB)", color="tab:blue")
        a2 = ax.twinx()
        a2.plot(n.date, n.ndvi, "s--", color="tab:green")
        a2.set_ylabel("NDVI", color="tab:green")
        ax.set_title(f"field {f}")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    plt.savefig(PREVIEWS / "fields_ndvi_vs_hv.png", dpi=150)


def main(make_plot=False, hv_path=HV_SERIES, ndvi_path=NDVI_CSV, out_path=COMPARISON_CSV):
    hv, nd = load(hv_path, ndvi_path)
    out = compare(hv, nd)
    out.to_csv(out_path, index=False)
    report(out)
    if make_plot:
        plot(hv, nd, out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plot", action="store_true", help="also save data/processed/previews/fields_ndvi_vs_hv.png")
    main(ap.parse_args().plot)
