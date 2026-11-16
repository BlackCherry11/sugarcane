"""
Lumora Dashboard - Stage 3: classified map + summary stats + spectral signature
+ file upload + date selector for keeper scenes
Run with: streamlit run app.py
"""
import os
import streamlit as st
import rasterio
import rasterio.warp
from rasterio.warp import transform_bounds
import numpy as np
import folium
from streamlit_folium import st_folium
from PIL import Image
import io
import base64
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Lumora - Crop Stress Dashboard", layout="wide")

CLASSIFIED_SCENE_PATH = "data/processed/classified/S2_20251212_classified.tif"
PREPROCESSED_SCENE_PATH = "data/processed/preprocessed/S2_20251212.tif"
PREPROCESSED_DIR = "data/processed/preprocessed"
MODEL_PATH = "models/rf_baseline.pkl"
AVAILABLE_SCENES = ["S2_20250109", "S2_20250315", "S2_20250524", "S2_20251120", "S2_20251205", "S2_20251212", "S2_20260404"]

# Must match the leakage-safe feature order used in train_baseline_rf.py:
# 10 raw bands + EVI. EVI is band-derived, computed here at classification time.
FEATURE_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']

# Class colormap - must match classify_scene.py's embedded colormap
# 0 = bare_soil (brown), 1 = healthy (green), 2 = stressed (orange), 255 = nodata
CLASS_COLORS = {
    0: (139, 90, 43, 255),    # bare_soil - brown
    1: (34, 139, 34, 255),    # healthy - green
    2: (255, 140, 0, 255),    # stressed - orange
}
CLASS_NAMES = {0: "Bare Soil", 1: "Healthy", 2: "Stressed"}

BAND_NAMES = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
# Approximate Sentinel-2 central wavelengths (nm) for each band, for x-axis labeling
BAND_WAVELENGTHS = [492, 560, 665, 704, 740, 783, 833, 865, 1610, 2190]


@st.cache_data
def load_classified_scene(path):
    with rasterio.open(path) as src:
        arr = src.read(1)  # single band, class labels
        src_crs = src.crs
        src_bounds = src.bounds
        nodata = src.nodata if src.nodata is not None else 255

    # Reproject just the bounding box to WGS84 for map placement
    wgs84_bounds = transform_bounds(src_crs, "EPSG:4326", *src_bounds)
    # transform_bounds returns (left, bottom, right, top) = (west, south, east, north)

    return arr, wgs84_bounds, nodata


def array_to_rgba_image(arr, nodata):
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for class_val, color in CLASS_COLORS.items():
        mask = arr == class_val
        rgba[mask] = color
    # nodata / cloud-masked pixels -> fully transparent
    rgba[arr == nodata] = (0, 0, 0, 0)
    return Image.fromarray(rgba, mode="RGBA")


def image_to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def sample_pixel_spectrum(lat, lon, scene_path):
    """Read raw band values at a clicked lat/lon by transforming into the
    scene's native CRS and indexing the raster directly."""
    with rasterio.open(scene_path) as src:
        # Transform click coordinates (EPSG:4326) into the scene's CRS (EPSG:32737)
        xs, ys = rasterio.warp.transform("EPSG:4326", src.crs, [lon], [lat])
        row, col = src.index(xs[0], ys[0])

        if row < 0 or row >= src.height or col < 0 or col >= src.width:
            return None  # clicked outside the scene extent

        values = src.read(window=((row, row + 1), (col, col + 1))).flatten()
        if np.all(values == 0):
            return None  # likely a cloud-masked / nodata pixel
        return values


def compute_evi(bands_dict):
    """EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1), clipped to [-1, 2.5]
    — must match preprocess_pipeline.py exactly."""
    nir, red, blue = bands_dict['B8'], bands_dict['B4'], bands_dict['B2']
    denom = nir + 6 * red - 7.5 * blue + 1
    evi = np.where(denom != 0, 2.5 * (nir - red) / denom, 0)
    return np.clip(evi, -1, 2.5)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def classify_uploaded_scene(file_bytes, model):
    CLASS_TO_INT = {"bare_soil": 0, "healthy": 1, "stressed": 2}
    with rasterio.MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            descriptions = src.descriptions
            if not all(b in descriptions for b in FEATURE_BANDS):
                return None, None, None, "Uploaded file is missing expected band descriptions (B2,B3,...B12). Was it run through preprocess_pipeline.py?"

            band_data = {}
            for i, desc in enumerate(descriptions, start=1):
                if desc in FEATURE_BANDS:
                    band_data[desc] = src.read(i).astype(np.float32)

            src_crs = src.crs
            src_bounds = src.bounds
            wgs84_bounds = transform_bounds(src_crs, "EPSG:4326", *src_bounds)

    evi = compute_evi(band_data)
    h, w = evi.shape

    # Stack in the exact feature order the model was trained on
    feature_stack = np.stack([band_data[b] for b in FEATURE_BANDS] + [evi], axis=-1)
    flat = feature_stack.reshape(-1, len(FEATURE_BANDS) + 1)

    # nodata pixels: all-zero across raw bands (matches preprocess_pipeline.py convention)
    nodata_mask = np.all(flat[:, :len(FEATURE_BANDS)] == 0, axis=1)

    preds = np.full(flat.shape[0], 255, dtype=np.uint8)  # 255 = nodata
    if (~nodata_mask).any():
        string_preds = model.predict(flat[~nodata_mask])
        preds[~nodata_mask] = np.array([CLASS_TO_INT[p] for p in string_preds], dtype=np.uint8)
    classified = preds.reshape(h, w)
    return classified, wgs84_bounds, 255, None


def classify_local_scene(scene_name, model):
    """Same as classify_uploaded_scene, but reads a local keeper scene file
    instead of an uploaded one - lets the date selector reuse the exact same
    classification logic as the upload path."""
    path = os.path.join(PREPROCESSED_DIR, f"{scene_name}.tif")
    with open(path, "rb") as f:
        file_bytes = f.read()
    return classify_uploaded_scene(file_bytes, model)


st.title("Lumora — Crop Stress Detection Dashboard")
st.caption("Sentinel-2 based crop-stress classification, Zanzibar AOI")
st.divider()

uploaded_file = st.file_uploader(
    "Run prediction on a new preprocessed scene (.tif with B2-B12 + description tags)",
    type=["tif", "tiff"],
)

scene_label = "S2_20251212 (default)"
active_scene_path = PREPROCESSED_SCENE_PATH  # tracks which scene's spectral data to sample

if uploaded_file is not None:
    model = load_model(MODEL_PATH)
    with st.spinner("Classifying uploaded scene..."):
        new_arr, new_bounds, new_nodata, error = classify_uploaded_scene(uploaded_file.getvalue(), model)
    if error:
        st.error(error)
    else:
        arr, wgs84_bounds, nodata = new_arr, new_bounds, new_nodata
        scene_label = f"{uploaded_file.name} (uploaded)"
        st.success(f"Classified {uploaded_file.name} — showing results below.")

st.divider()
st.subheader("Or select a keeper scene")
selected_scene = st.selectbox(
    "Choose a date to classify",
    options=["(none)"] + AVAILABLE_SCENES,
    index=0,
)

if selected_scene != "(none)" and uploaded_file is None:
    model = load_model(MODEL_PATH)
    with st.spinner(f"Classifying {selected_scene}..."):
        new_arr, new_bounds, new_nodata, error = classify_local_scene(selected_scene, model)
    if error:
        st.error(error)
    else:
        arr, wgs84_bounds, nodata = new_arr, new_bounds, new_nodata
        scene_label = f"{selected_scene} (from keeper scenes)"
        active_scene_path = os.path.join(PREPROCESSED_DIR, f"{selected_scene}.tif")
        st.success(f"Showing {selected_scene}")

st.divider()
if uploaded_file is None and selected_scene == "(none)":
    arr, wgs84_bounds, nodata = load_classified_scene(CLASSIFIED_SCENE_PATH)
west, south, east, north = wgs84_bounds

col_map, col_stats = st.columns([2, 1])

with col_map:
    st.subheader("Classified Map")
    center_lat = (south + north) / 2
    center_lon = (west + east) / 2
    m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles=None)

    folium.TileLayer("CartoDB positron", name="Street Map").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics",
        name="Satellite",
    ).add_to(m)

    rgba_img = array_to_rgba_image(arr, nodata)
    data_url = image_to_data_url(rgba_img)

    folium.raster_layers.ImageOverlay(
        image=data_url,
        bounds=[[south, west], [north, east]],
        opacity=0.75,
        name="Classified crop stress",
    ).add_to(m)

    folium.LayerControl().add_to(m)
    map_data = st_folium(m, width=700, height=550)

with col_stats:
    st.subheader("Summary Statistics")
    valid = arr[arr != nodata]
    total = valid.size
    for class_val, name in CLASS_NAMES.items():
        count = np.sum(valid == class_val)
        pct = 100 * count / total if total > 0 else 0
        st.metric(name, f"{pct:.2f}%")

    st.divider()
    st.caption(f"Scene: {scene_label} · Total valid pixels: {total:,}")

st.divider()
st.subheader("Spectral Signature")

if map_data and map_data.get("last_clicked"):
    click_lat = map_data["last_clicked"]["lat"]
    click_lon = map_data["last_clicked"]["lng"]

    spectrum = sample_pixel_spectrum(click_lat, click_lon, active_scene_path)

    if spectrum is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=BAND_WAVELENGTHS,
            y=spectrum,
            mode="lines+markers",
            text=BAND_NAMES,
            hovertemplate="%{text}: %{y:.4f} (%{x} nm)<extra></extra>",
        ))
        fig.update_layout(
            xaxis_title="Wavelength (nm)",
            yaxis_title="Reflectance (normalized)",
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Clicked: {click_lat:.5f}, {click_lon:.5f}")
    else:
        st.info("Clicked pixel is outside the scene or cloud-masked — try another point.")
else:
    st.info("Click a point on the map above to see its spectral signature.")