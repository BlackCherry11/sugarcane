"""Fields whose edges have gone weaker than their middle: a possible sign of grazing (low confidence).

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/field_edges.py

Cattle usually graze cane from the outside in, so a grazed field tends to have a thinner, less green
edge than its middle. Edges also differ for ordinary reasons, such as roads, dust or shade. So
each field is compared with its own past instead of with other fields:
  1. For every field, the outer EDGE_M strip and the interior are split apart.
  2. For each of the last QUARTERS quarters (Sentinel-2, clear pixels, median NDVI), the gap is
     interior NDVI minus edge NDVI.
  3. The field's usual gap is the median over the earlier quarters. A field is flagged when its gap
     in each of the last two quarters is at least ANOMALY above that usual gap.
  4. For each flagged field, the weakest 50 m stretch of edge in the latest quarter gives the point
     to send a scout to.
On the December 2026 data the gaps are small (most within ±0.03), so a flag here is a reason to
look, not evidence of grazing.

Output: data/processed/dashboard/mahonda_field_edges.csv
  field_id, gap_usual, gap_prev, gap_last, flagged, lat, lon (weakest stretch of edge)
"""
from datetime import date

import pandas as pd

from bare_ground_patches import quarterly_composites, quarters
from common import DASHBOARD_DIR, UTM_EPSG, load_fields

EDGE_M = 30        # width of the edge strip
QUARTERS = 8       # quarters of history used
ANOMALY = 0.05     # gap above the field's usual gap that counts, in NDVI
OUT = DASHBOARD_DIR / "mahonda_field_edges.csv"


def main():
    import ee

    from config import GEE_PROJECT_ID
    ee.Initialize(project=GEE_PROJECT_ID)
    f = load_fields(shrink=False)
    rings, cores, ring_geom = [], [], {}
    for g, i in zip(f.geometry, f.field_id):
        core = g.buffer(-EDGE_M)
        if core.is_empty or core.area < 2000:          # too small to have a middle
            continue
        to_ee = lambda geom: ee.Geometry(geom.__geo_interface__, f"EPSG:{UTM_EPSG}", False)  # noqa: E731
        ring_geom[int(i)] = to_ee(g.difference(core))
        rings.append(ee.Feature(ring_geom[int(i)], {"field_id": int(i), "part": "edge"}))
        cores.append(ee.Feature(to_ee(core), {"field_id": int(i), "part": "core"}))
    parts = ee.FeatureCollection(rings + cores)
    today = date.today()
    qs = quarters("2019-01-01", today.isoformat())[-QUARTERS:]
    comps = quarterly_composites(parts.geometry(1).bounds(1), qs)
    rows = []
    for (label, *_), c in zip(qs, comps):
        got = c.select("ndvi").reduceRegions(parts, ee.Reducer.median(), 10, f"EPSG:{UTM_EPSG}").getInfo()
        for feat in got["features"]:
            p = feat["properties"]
            rows.append({"field_id": p["field_id"], "part": p["part"], "quarter": label, "ndvi": p.get("median")})
        print(label, flush=True)
    t = pd.DataFrame(rows).pivot_table(index=["field_id", "quarter"], columns="part", values="ndvi")
    gap = (t["core"] - t["edge"]).unstack("quarter")[[q for q, *_ in qs]]
    out = pd.DataFrame({"gap_usual": gap.iloc[:, :-2].median(axis=1), "gap_prev": gap.iloc[:, -2],
                        "gap_last": gap.iloc[:, -1]}).round(3)
    out["flagged"] = ((out.gap_prev - out.gap_usual) >= ANOMALY) & ((out.gap_last - out.gap_usual) >= ANOMALY)

    # Weakest 50 m of edge in the latest quarter, for the flagged fields
    out["lat"], out["lon"] = None, None
    latest = comps[-1].select("ndvi").focalMedian(25, "square", "meters")
    for fid in out.index[out.flagged]:
        pt = (latest.multiply(-1).rename("weak").addBands(ee.Image.pixelLonLat())
              .reduceRegion(ee.Reducer.max(3).setOutputs(["weak", "lon", "lat"]), ring_geom[int(fid)],
                            10, f"EPSG:{UTM_EPSG}").getInfo())
        out.loc[fid, "lon"], out.loc[fid, "lat"] = round(pt["lon"], 6), round(pt["lat"], 6)
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(OUT, index=False)
    print(f"{int(out.flagged.sum())} of {len(out)} fields flagged:", list(out.index[out.flagged]))
    return out


if __name__ == "__main__":
    main()
