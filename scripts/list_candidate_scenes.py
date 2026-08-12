import ee
ee.Initialize(project='project-13ea4bd3-bb0c-4895-8d6')

aoi_ee = ee.Geometry.Rectangle([39.3478137, -6.23202703, 39.4021863, -6.17797297])

collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
              .filterBounds(aoi_ee)
              .filterDate('2025-01-01', '2026-08-12')
              .sort('CLOUDY_PIXEL_PERCENTAGE'))

# Get list of scene info: date, tile-wide cloud %, product ID
scene_list = collection.toList(collection.size())
n = scene_list.size().getInfo()
print(f"Found {n} scenes in date range\n")

for i in range(n):
    img = ee.Image(scene_list.get(i))
    date = img.date().format('YYYY-MM-dd').getInfo()
    cloud_pct = img.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
    product_id = img.get('PRODUCT_ID').getInfo()
    print(f"{i}: {date} | tile cloud: {cloud_pct:.2f}% | {product_id}")