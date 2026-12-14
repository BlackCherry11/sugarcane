"""Check whether the radar jumps where NASA's release changes (e.g. provisional V1 -> V1).

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/check_release_jump.py

A processing change shows up as the whole area shifting at once, including places that barely
change all season (buildings, woodland). For each pass this compares the step across the release
boundary with the normal 12-day steps, for
  - steady places: 50 m blocks outside the fields whose radar varied least over the earlier
    release's dates (picked without looking at the boundary step), and
  - the fields: median over fields of each field's step.
A boundary step for the steady places larger than every normal step is flagged.
"""
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from common import HV_SERIES, NISAR_MANIFEST, load_fields, nisar_files, parse_scene_name, short_release

BLOCK = 5            # 5 x 5 pixels = 50 m blocks, to beat down speckle
STEADY_SHARE = 0.2   # the steadiest 20% of outside blocks


def block_db(hv_db, outside):
    """Mean power per 50 m block (in dB); NaN where a block is not wholly outside fields and valid."""
    h, w = (s // BLOCK * BLOCK for s in hv_db.shape)
    p = 10 ** (hv_db[:h, :w] / 10)
    ok = outside[:h, :w] & np.isfinite(p)
    p = np.where(ok, p, np.nan).reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)
    full = ok.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).all(axis=(1, 3))
    return np.where(full, 10 * np.log10(np.nanmean(p, axis=(1, 3))), np.nan).ravel()


def main():
    files = nisar_files()
    releases = pd.read_csv(NISAR_MANIFEST, index_col="file")["release"]
    fields = load_fields(shrink=False)
    with rasterio.open(files[0]) as ds:
        inside_any = rasterize([(g, 1) for g in fields.geometry.buffer(20)], out_shape=(ds.height, ds.width),
                               transform=ds.transform, fill=0, dtype="uint8")
    outside = inside_any == 0

    series = pd.read_csv(HV_SERIES, parse_dates=["date"])
    flagged = []
    for direction in ("A", "D"):
        scenes = [f for f in files if parse_scene_name(f)["direction"] == direction]
        dates = [pd.Timestamp(parse_scene_name(f)["date"]) for f in scenes]
        rel = [short_release(releases.get(f.name, "unknown")) for f in scenes]
        if len(set(rel)) < 2:
            print(f"pass {direction}: one release only ({rel[0]}), nothing to check")
            continue
        blocks = []
        for f in scenes:
            with rasterio.open(f) as ds:
                blocks.append(block_db(ds.read(2).astype("float64"), outside))
        B = np.vstack(blocks)                                  # dates x blocks
        first = np.array([r == rel[0] for r in rel])
        usable = np.isfinite(B).all(axis=0) & (np.nanmedian(B, axis=0) > -25)
        spread = np.nanstd(B[first][:, usable], axis=0)
        steady = np.flatnonzero(usable)[spread <= np.quantile(spread, STEADY_SHARE)]
        ref = np.median(B[:, steady], axis=1)

        f = series[series["pass"] == direction].pivot_table(index="date", columns="field_id", values="hv_db")
        field_step = f.diff().median(axis=1)

        rows = []
        for k in range(1, len(scenes)):
            rows.append({"from": f"{dates[k-1]:%d %b}", "to": f"{dates[k]:%d %b}",
                         "steady places (dB)": round(ref[k] - ref[k - 1], 2),
                         "fields, median (dB)": round(field_step.loc[dates[k]], 2),
                         "release change": f"{rel[k-1]} -> {rel[k]}" if rel[k] != rel[k - 1] else ""})
        t = pd.DataFrame(rows)
        normal = t[t["release change"] == ""]
        edge = t[t["release change"] != ""]
        print(f"\npass {direction}: {len(steady)} steady 50 m blocks outside the fields")
        print(t.to_string(index=False))
        for _, r in edge.iterrows():
            lim = normal["steady places (dB)"].abs().max()
            verdict = "LARGER than every normal step" if abs(r["steady places (dB)"]) > lim else "within the normal range"
            print(f"  release boundary {r['from']} -> {r['to']}: steady places moved {r['steady places (dB)']:+.2f} dB; "
                  f"normal steps reach ±{lim:.2f} dB -> {verdict}")
            if abs(r["steady places (dB)"]) > lim:
                flagged.append((direction, r["from"], r["to"], r["steady places (dB)"]))
    print("\nRESULT:", "possible processing jump at " + "; ".join(f"pass {d} {a}->{b} ({v:+.2f} dB)" for d, a, b, v in flagged)
          if flagged else "no sign of a processing jump at the release boundary")
    return flagged


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)  # blocks with no valid pixels
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
    main()
