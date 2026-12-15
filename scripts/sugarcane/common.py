"""Shared paths and helpers for the Mahonda sugarcane pipeline.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
Every path is absolute, so the scripts run from any folder.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # config.py and sugarcane_rules.py live at the repo root

from config import MAHONDA_AOI_BOUNDS, MAHONDA_AOI_POLYGON  # noqa: E402,F401

FIELDS_GPKG = ROOT / "data/aoi/mahonda_fields_manual.gpkg"
PROCESSED = ROOT / "data/processed"
NISAR_DIR = PROCESSED / "nisar_mahonda"            # one 4-band GeoTIFF per radar scene
NISAR_MANIFEST = NISAR_DIR / "manifest.csv"         # which NASA release each scene came from
FIELDS_TIF = PROCESSED / "nisar_mahonda_fields.tif"  # field id per radar pixel (0 = outside)
HV_SERIES = PROCESSED / "fields_nisar_series.csv"
NDVI_CSV = PROCESSED / "s2_field_ndvi.csv"
COMPARISON_CSV = PROCESSED / "fields_ndvi_hv_comparison.csv"
DASHBOARD_DIR = PROCESSED / "dashboard"
PREVIEWS = PROCESSED / "previews"

UTM_EPSG = 32737          # WGS 84 / UTM 37S
INNER_BUFFER_M = 20       # fields are shrunk by this much so edge pixels (roads, neighbours) are left out
NISAR_START = "2026-06-17"  # calibrated L-band data starts here
S2_START = "2026-06-01"


def load_fields(shrink=True):
    """Hand-drawn fields in UTM 37S, optionally shrunk by INNER_BUFFER_M."""
    import geopandas as gpd

    fields = gpd.read_file(FIELDS_GPKG).to_crs(UTM_EPSG)
    fields["field_id"] = fields.field_id.astype(int)
    if shrink:
        fields["geometry"] = fields.geometry.buffer(-INNER_BUFFER_M)
    return fields


def reproject(geom, transformer):
    """Reproject a shapely geometry with a pyproj Transformer built with always_xy=True."""
    import numpy as np
    import shapely

    return shapely.transform(geom, lambda xy: np.column_stack(transformer.transform(xy[:, 0], xy[:, 1])))


def scene_name(s):
    """File name for one radar scene: <date>_<track>_<dir>_<frame>_<mode>.tif"""
    return f"{s['date']}_{s['track']}_{s['direction']}_{s['frame']}_{s['mode']}.tif"


def parse_scene_name(path):
    m = re.match(r"(\d{8})_(\d+)_([AD])_(\d+)_(\d+)\.tif$", Path(path).name)
    if not m:
        raise ValueError(f"not a radar scene file name: {path}")
    date, track, direction, frame, mode = m.groups()
    return dict(date=date, track=track, direction=direction, frame=frame, mode=mode)


def nisar_files():
    """Radar scene files on disk (half-written *.part.tif files are skipped)."""
    return sorted(p for p in NISAR_DIR.glob("*.tif") if not p.name.endswith(".part.tif"))


def release_rank(release):
    """Order NASA releases: beta < provisional < validated; higher version number wins within a stage."""
    r = release.upper()
    stage = 0 if "BETA" in r else 1 if "PROVISIONAL" in r else 2
    m = re.search(r"_V(\d+)", r)
    return stage, int(m.group(1)) if m else 0


def short_release(release):
    """'NISAR_L2_GCOV_PROVISIONAL_V1' -> 'provisional V1'; 'NISAR_L2_GCOV_V1' -> 'V1'."""
    r = re.sub(r"^NISAR_L2_GCOV_?", "", release.upper())
    return " ".join(w if re.fullmatch(r"V\d+", w) else w.lower() for w in r.split("_")) or release


def ee_init():
    """Start Earth Engine on GEE_PROJECT_ID. Uses the service account key named by the
    GEE_SERVICE_ACCOUNT_FILE environment variable if it is set (the monthly GitHub job),
    otherwise your own login from `earthengine authenticate`."""
    import json
    import os

    import ee

    from config import GEE_PROJECT_ID
    key = os.environ.get("GEE_SERVICE_ACCOUNT_FILE")
    if key:
        with open(key) as f:
            email = json.load(f)["client_email"]
        ee.Initialize(ee.ServiceAccountCredentials(email, key), project=GEE_PROJECT_ID)
    else:
        ee.Initialize(project=GEE_PROJECT_ID)
