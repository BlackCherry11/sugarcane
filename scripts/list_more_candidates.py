import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ee
from config import GEE_PROJECT_ID
ee.Initialize(project=GEE_PROJECT_ID)

from config import AOI_BOUNDS
aoi_ee = ee.Geometry.Rectangle(AOI_BOUNDS)

already_tried = {
    '2025-12-12', '2026-07-23', '2025-01-09', '2025-11-30',
    '2025-04-19', '2025-03-17', '2025-02-28', '2025-05-24', '2025-09-16'
}

collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
              .filterBounds(aoi_ee)
              .filterDate('2025-01-01', '2026-08-12')
              .sort('CLOUDY_PIXEL_PERCENTAGE'))

scene_list = collection.toList(collection.size())
n = scene_list.size().getInfo()

count = 0
for i in range(n):
    img = ee.Image(scene_list.get(i))
    date = img.date().format('YYYY-MM-dd').getInfo()
    if date in already_tried:
        continue
    cloud_pct = img.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
    product_id = img.get('PRODUCT_ID').getInfo()
    print(f"{date} | tile cloud: {cloud_pct:.2f}% | {product_id}")
    count += 1
    if count >= 20:
        break

print(f"\nListed {count} new candidates (excluding already-tried dates)")