import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rasterio
import joblib

SCENE_NAME = "S2_20251212"
MODEL_PATH = "models/rf_baseline.pkl"
BASE_PATH = f"data/processed/preprocessed/{SCENE_NAME}.tif"
EVI_PATH = f"data/processed/evi/{SCENE_NAME}.tif"
OUT_PATH = f"data/processed/classified/{SCENE_NAME}_classified.tif"

# must match the exact order the model was trained on: RAW_BANDS + ["evi"]
BAND_ORDER = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# same class-to-int mapping as sorted(y_test.unique()) used in the confusion matrix
CLASS_TO_INT = {"bare_soil": 0, "healthy": 1, "stressed": 2}
NODATA_VALUE = 255

def main():
    os.makedirs("data/processed/classified", exist_ok=True)

    model = joblib.load(MODEL_PATH)

    with rasterio.open(BASE_PATH) as src:
        bands = src.read()  # shape: (10, H, W)
        profile = src.profile

    with rasterio.open(EVI_PATH) as src:
        evi = src.read(1)  # shape: (H, W)

    H, W = evi.shape
    stack = np.vstack([bands, evi[np.newaxis, :, :]])  # shape: (11, H, W)

    # flatten to (pixels, 11) for prediction
    flat = stack.reshape(11, -1).T  # shape: (H*W, 11)

    # valid pixel mask: no NaN in any of the 11 features
    valid_mask = ~np.isnan(flat).any(axis=1)

    print(f"Total pixels: {flat.shape[0]}, valid (non-cloud-masked): {valid_mask.sum()} "
          f"({100 * valid_mask.sum() / flat.shape[0]:.2f}%)")

    predictions = np.full(flat.shape[0], NODATA_VALUE, dtype=np.uint8)
    valid_preds = model.predict(flat[valid_mask])
    predictions[valid_mask] = [CLASS_TO_INT[p] for p in valid_preds]

    classified = predictions.reshape(H, W)

    out_profile = profile.copy()
    out_profile.update({
        'count': 1,
        'dtype': 'uint8',
        'nodata': NODATA_VALUE,
    })

    with rasterio.open(OUT_PATH, 'w', **out_profile) as dst:
        dst.write(classified, 1)
        dst.write_colormap(1, {
            0: (194, 143, 79, 255),   # bare_soil - brown
            1: (34, 139, 34, 255),    # healthy - green
            2: (255, 165, 0, 255),    # stressed - orange
            NODATA_VALUE: (0, 0, 0, 0),  # nodata - transparent
        })

    unique, counts = np.unique(classified[classified != NODATA_VALUE], return_counts=True)
    int_to_class = {v: k for k, v in CLASS_TO_INT.items()}
    print("\nClassified pixel counts:")
    for u, c in zip(unique, counts):
        print(f"  {int_to_class[u]}: {c} pixels ({100*c/valid_mask.sum():.2f}%)")

    print(f"\nWrote classified map to {OUT_PATH}")

if __name__ == "__main__":
    main()