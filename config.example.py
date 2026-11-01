GEE_PROJECT_ID = 'your-gee-project-id-here'
AOI_BOUNDS = [39.3478137, -6.23202703, 39.4021863, -6.17797297]  # [west, south, east, north]
# Mahonda sugarcane pilot AOI. Crop type is ASSUMED to be sugarcane, not yet confirmed.
# Hand-drawn polygon around the fields west of the factory, as (lon, lat), used for masking:
MAHONDA_AOI_POLYGON = [
    (39.23146, -5.96237),
    (39.22200, -5.98759),
    (39.24634, -5.99833),
    (39.24639, -5.96316),
]
# ~5 km wide x ~6.5 km tall, extended ~1.5 km south to include the southern estate blocks: (west, south, east, north)
MAHONDA_AOI_BOUNDS = [39.21161, -6.01652, 39.25678, -5.95774]