import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ee
from config import GEE_PROJECT_ID
ee.Initialize(project=GEE_PROJECT_ID)

from config import AOI_BOUNDS
aoi_ee = ee.Geometry.Rectangle(AOI_BOUNDS)

# Expected from original candidate list
expected = {
    '2025-12-12': ('S2A_MSIL2A_20251212T074441_N0511_R049_T37MEP_20251212T101009', 1.57),
    '2026-07-23': ('S2B_MSIL2A_20260723T072619_N0512_R049_T37MEP_20260723T112037', 5.40),
    '2025-01-09': ('S2B_MSIL2A_20250109T073209_N0511_R049_T37MEP_20250109T092922', 6.88),
    '2025-11-30': ('S2C_MSIL2A_20251130T073301_N0511_R049_T37MEP_20251130T110210', 9.06),
    '2025-04-19': ('S2B_MSIL2A_20250419T072619_N0511_R049_T37MEP_20250419T092922', 10.22),
    '2025-03-17': ('S2A_MSIL2A_20250317T073021_N0511_R049_T37MEP_20250317T120016', 10.74),
    '2025-02-28': ('S2B_MSIL2A_20250228T072739_N0511_R049_T37MEP_20250228T092936', 10.97),
    '2025-05-24': ('S2C_MSIL2A_20250524T072631_N0511_R049_T37MEP_20250524T112205', 11.79),
    '2025-09-16': ('S2B_MSIL2A_20250916T072609_N0511_R049_T37MEP_20250916T094647', 14.14),
}

for date, (expected_id, expected_cloud) in expected.items():
    from datetime import datetime, timedelta
    next_day = (datetime.strptime(date, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')

    collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                  .filterBounds(aoi_ee)
                  .filterDate(date, next_day))

    n = collection.size().getInfo()
    scene_list = collection.toList(n)

    ids_found = []
    for i in range(n):
        img = ee.Image(scene_list.get(i))
        pid = img.get('PRODUCT_ID').getInfo()
        cloud = img.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
        ids_found.append((pid, cloud))

    match = any(pid == expected_id for pid, c in ids_found)
    status = "OK" if (n == 1 and match) else "MISMATCH"
    print(f"{date} | scenes found: {n} | expected match: {match} | {status}")
    if status == "MISMATCH":
        print(f"  expected: {expected_id}")
        for pid, c in ids_found:
            print(f"  found:    {pid} (cloud {c:.2f}%)")