from datetime import datetime
import matplotlib.dates as mdates
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import ee
import matplotlib.pyplot as plt
from config import GEE_PROJECT_ID

ee.Initialize(project=GEE_PROJECT_ID)

# (lon, lat) -- replace with coordinates copied from Google Maps (swap the order!)
POINTS = {
    "green_block": (39.23824521042526, -5.975054971410806),
    "brown_block": (39.23403011648696, -5.966836001669924), 
    "tan_block":   (39.235305737020916, -5.981729345986083), 
}

def ndvi_series(lon, lat):
    pt = ee.Geometry.Point([lon, lat]).buffer(20)
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterBounds(pt).filterDate("2024-10-01", "2026-10-25"))
    def f(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        nd = img.updateMask(ok).normalizedDifference(["B8", "B4"]).rename("ndvi")
        v = nd.reduceRegion(ee.Reducer.mean(), pt, 10).get("ndvi")
        return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "ndvi": v})
    fc = ee.FeatureCollection(col.map(f)).filter(ee.Filter.notNull(["ndvi"]))
    return [(x["properties"]["date"], x["properties"]["ndvi"]) for x in fc.getInfo()["features"]]

fig, axes = plt.subplots(len(POINTS), 1, sharex=True, figsize=(11, 8))
for ax, (name, (lon, lat)) in zip(axes, POINTS.items()):
    s = sorted(ndvi_series(lon, lat))
    dates = [datetime.strptime(d, "%Y-%m-%d") for d, _ in s]
    vals = [v for _, v in s]
    print(name, len(s), "clear observations")
    ax.plot(dates, vals, marker="o", ms=3, lw=1)
    ax.set_ylabel(f"{name}\nNDVI")
    ax.set_ylim(-0.1, 0.95)
    ax.grid(alpha=0.3)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.autofmt_xdate()
fig.tight_layout()
os.makedirs("docs", exist_ok=True)
fig.savefig("docs/sugarcane/cane_cycle_check.png", dpi=150)
print("saved docs/sugarcane/cane_cycle_check.png")