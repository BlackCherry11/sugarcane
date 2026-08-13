import ee
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GEE_PROJECT_ID, AOI_BOUNDS
from datetime import datetime, timedelta

ee.Initialize(project=GEE_PROJECT_ID)
aoi_ee = ee.Geometry.Rectangle(AOI_BOUNDS)

# Months with zero verified keepers so far
target_months = [2, 4, 6, 7, 8, 9, 10, 11]  # Feb, Apr, Jun, Jul, Aug, Sep, Oct, Nov

already_tried_dates = set()  # fill from your CSV if you want to hard-exclude, otherwise leave empty to see everything

for month in target_months:
    print(f"\n--- Month {month} ---")
    candidates = []
    for year in [2025, 2026]:
        try:
            start = datetime(year, month, 1)
        except ValueError:
            continue
        end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)  # first of next month

        collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                      .filterBounds(aoi_ee)
                      .filterDate(start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d'))
                      .sort('CLOUDY_PIXEL_PERCENTAGE'))

        n = collection.size().getInfo()
        scene_list = collection.toList(min(n, 15))  # top 5 lowest-cloud per year/month
        for i in range(min(n, 15)):
            img = ee.Image(scene_list.get(i))
            date = img.date().format('YYYY-MM-dd').getInfo()
            cloud = img.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
            pid = img.get('PRODUCT_ID').getInfo()
            print(f"  {date} | tile cloud: {cloud:.2f}% | {pid}")