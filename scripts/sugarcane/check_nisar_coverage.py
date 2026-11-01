"""Check NISAR GCOV coverage over the Mahonda pilot AOI.

Crop type in this AOI is ASSUMED to be sugarcane (not yet confirmed).
Run from repo root:  python scripts/check_nisar_coverage.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from collections import defaultdict

import asf_search as asf
from shapely.geometry import box, shape

from config import MAHONDA_AOI_BOUNDS

MAX_RESULTS = 1000

aoi = box(*MAHONDA_AOI_BOUNDS)  # (west, south, east, north), lon/lat

results = asf.geo_search(
    intersectsWith=aoi.wkt,
    dataset=asf.DATASET.NISAR,
    processingLevel="GCOV",
    start="2026-06-17",  # calibrated L-band data starts here
    maxResults=MAX_RESULTS,
)

print(len(results), "GCOV products")
if len(results) >= MAX_RESULTS:
    print("WARNING: hit the result cap, so this list is truncated. Raise MAX_RESULTS.")

groups = defaultdict(set)
for r in results:
    parts = r.properties["fileID"].split("_")
    track, direction, frame = parts[5], parts[6], parts[7]
    cover = shape(r.geometry).intersection(aoi).area / aoi.area
    groups[(track, direction, frame)].add((r.properties["startTime"][:10], round(cover, 2)))

for (track, direction, frame), items in sorted(groups.items()):
    items = sorted(items)
    best = max(c for _, c in items)
    print(f"track {track} {direction} frame {frame}: {len(items)} dates, AOI coverage up to {best}")
    print("   ", [d for d, _ in items])