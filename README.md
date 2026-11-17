# Lumora — Hyperspectral Intelligence Platform

Crop-stress detection and flood monitoring in Zanzibar and coastal Tanzania using
Sentinel-2 and EnMAP satellite imagery, spectral indices (NDVI, NDWI, NDRE, EVI),
and Random Forest / CNN models.

## Setup (Local Research Environment)

```bash
conda env create -f environment.dev.yml
conda activate hsi
```

For an exact reproducible snapshot instead, use `environment.lock.dev.yml`. For lightweight web deployment (e.g. Streamlit Cloud), `requirements.txt` is used.

## Project Structure

data/
aoi/ - study area boundary (tracked)
raw/ - downloaded satellite scenes (gitignored)
processed/ - derived products, indices, masks (gitignored)
scripts/ - reusable processing scripts
notebooks/ - exploratory Jupyter notebooks
docs/ - project documentation

## Status

See [Progress.md](Progress.md) for milestone updates.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md)
