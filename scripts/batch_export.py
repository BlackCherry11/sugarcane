import ee
import csv
from datetime import datetime, timedelta
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GEE_PROJECT_ID
ee.Initialize(project=GEE_PROJECT_ID)

from config import AOI_BOUNDS
aoi_ee = ee.Geometry.Rectangle(AOI_BOUNDS)

csv_path = "data/candidate_scenes.csv"

with open(csv_path, newline='') as f:
    rows = list(csv.DictReader(f))

pending = [r for r in rows if r['status'] == 'pending']
print(f"Found {len(pending)} pending scenes to export\n")

for r in pending:
    scene_name = r['scene_name']
    date = r['date']
    next_day = (datetime.strptime(date, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')

    collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                  .filterBounds(aoi_ee)
                  .filterDate(date, next_day))

    image = collection.first()

    reflectance_bands = image.select(['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'])
    scl_band = image.select('SCL').toUint16()
    export_image = reflectance_bands.addBands(scl_band)

    task = ee.batch.Export.image.toDrive(
        image=export_image,
        description=scene_name,
        folder='Lumora',
        region=aoi_ee,
        scale=10,
        crs='EPSG:32737'
    )
    task.start()
    print(f"Started export: {scene_name} ({date})")

print("\nAll exports started. Check Google Drive in a few minutes.")