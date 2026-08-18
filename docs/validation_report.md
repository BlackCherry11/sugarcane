# Model Validation Report — Random Forest and 1D CNN

**Models:** Random Forest classifier and 1D CNN (PyTorch), both on the leakage-safe feature set: 10 raw Sentinel-2 bands + EVI
**Dataset:** `data/processed/training_data/labelled_dataset.csv` — 6,274 proxy-labelled points across 7 keeper scenes
**Classes:** `healthy`, `stressed`, `bare_soil` (proxy-labelled via literature NDVI/NDRE/NDWI thresholds — see labelling caveat below)

Sections 1-5 below cover the Random Forest in detail (hyperparameters, test metrics, spatial CV, feature importance, error analysis). Section 7 adds the 1D CNN and a direct RF-vs-CNN comparison.

---

## 1. Hyperparameters

Tuned via `GridSearchCV`, using `PredefinedSplit` to respect the existing spatial-block train/val split (not a random re-shuffle):

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `max_depth` | None |
| `min_samples_leaf` | 1 |

Search grid: `n_estimators` [100, 200, 400], `max_depth` [None, 10, 20, 30], `min_samples_leaf` [1, 2, 4]. Best validation accuracy during search: 0.9941, only marginally above the untuned baseline (0.9929) — near-default hyperparameters were already close to optimal for this dataset.

Feature set used: `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, evi`. NDVI/NDRE/NDWI were deliberately excluded — these are the exact quantities the proxy-label thresholds were defined on, so including them lets the model trivially re-derive the labelling rule rather than learn a real spectral relationship (a leakage sanity-check run with them included confirmed this: 100% validation accuracy, not a meaningful result).

---

## 2. Held-Out Test Set Performance

Single spatial-block split (train 72% / val 14% / test 14%), test set untouched until final evaluation.

**Overall Accuracy:** 0.9865
**Cohen's Kappa:** 0.9797

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| bare_soil | 1.00 | 1.00 | 1.00 | 269 |
| healthy | 1.00 | 0.97 | 0.98 | 320 |
| stressed | 0.96 | 1.00 | 0.98 | 300 |

### Confusion Matrix

| Actual \ Predicted | bare_soil | healthy | stressed |
|---|---|---|---|
| **bare_soil** | 269 | 0 | 0 |
| **healthy** | 0 | 309 | 11 |
| **stressed** | 0 | 1 | 299 |

### Producer's and User's Accuracy

| Class | Producer's Accuracy | User's Accuracy |
|---|---|---|
| bare_soil | 1.0000 | 1.0000 |
| healthy | 0.9656 | 0.9968 |
| stressed | 0.9967 | 0.9645 |

---

## 3. Leave-One-Block-Out Spatial Cross-Validation

To confirm the single-split test result wasn't inflated by spatial autocorrelation (adjacent pixels leaking information between train and test), the model was re-evaluated using leave-one-block-out CV across all 100 spatial blocks — each of the 100 blocks held out in turn as the test set, model retrained on the remaining 99 blocks each time.

| Metric | Value |
|---|---|
| Mean accuracy (100 folds) | 0.9903 |
| Std. dev. of fold accuracy | 0.0141 |
| Min fold accuracy | 0.9394 |
| Max fold accuracy | 1.0000 |
| Mean Kappa (excluding single-class folds) | 0.9761 |

The spatial-CV mean (0.9903) sits within half a percentage point of the single-split test accuracy (0.9865), and Kappa is similarly close (0.9761 vs 0.9797). This closeness indicates the original spatial-block split was not leaking adjacent-pixel information into the test set — the reported test performance is a reliable estimate, not an artifact of a favorable single split. Some individual blocks are class-homogeneous (e.g. entirely `healthy`), which makes Kappa undefined for those folds; these are excluded from the Kappa mean but retained in the accuracy mean, and this is an expected property of the AOI's field structure rather than a data issue.

---

## 4. Feature Importance

| Feature | Importance |
|---|---|
| evi | 0.2954 |
| B4 (red) | 0.2814 |
| B2 (blue) | 0.0895 |
| B3 (green) | 0.0679 |
| B5 (red edge) | 0.0587 |
| B8 (NIR) | 0.0563 |
| B8A (narrow NIR) | 0.0368 |
| B7 (red edge) | 0.0337 |
| B12 (SWIR) | 0.0333 |
| B6 (red edge) | 0.0252 |
| B11 (SWIR) | 0.0218 |

EVI and the red band (B4) dominate by a wide margin, together accounting for over half of total feature importance. This is physiologically consistent: B4 sits in the chlorophyll absorption region, and EVI directly encodes vegetation vigor while correcting for soil background and atmospheric effects. The remaining bands contribute comparatively little individually.

---

## 5. Error Analysis

**Which classes are confused?** The only confusion in the test set is between `healthy` and `stressed` (11 healthy pixels predicted stressed, 1 stressed pixel predicted healthy). `bare_soil` is perfectly separated from both vegetation classes in every fold.

**Why?** This asymmetry is expected given the labelling rule: `stressed` is defined to include not just the "obvious" low-NDVI case but also a red-edge-only case — NDVI still high (canopy visually full) but NDRE below threshold (early chlorophyll decline invisible to NDVI). This creates a genuine boundary zone between `healthy` and `stressed` in spectral space near the NDRE threshold, which is where the small number of misclassifications concentrate. Since EVI and B4 are the dominant features and neither directly encodes the red-edge signal that defines this boundary case, some boundary-zone pixels are expected to be harder to separate than the bulk of each class.

**Spatial pattern in the full-scene classification (updated 2026-08-18):** the full-scene classified map (see Weeks 6-8 notes) shows the `stressed` class forming a dense, spatially structured cluster in one part of the AOI, following a visible grid pattern. This was initially interpreted as a labelling-process artifact — built-up/settlement pixels falling into the same NDVI range as stressed vegetation, due to no land-cover mask being applied before proxy-label sampling — and logged as a limitation requiring an ESA WorldCover mask fix. **On closer visual inspection (satellite basemap alone, classified layer toggled off), no structures or road infrastructure are present in this area; it is farmland, with the grid pattern coming from field boundaries or irrigation-related divisions.** This is therefore not a labelling artifact but a genuine, spatially coherent cluster of stressed cropland. No land-cover mask fix is required. The underlying cause of elevated stress specifically in this cluster (crop type, irrigation pattern, or another agronomic factor) has not been investigated and is a candidate follow-up thread rather than a validated finding.

---

## 6. Labelling Caveat

All metrics in this report are against **proxy labels** (literature-threshold-derived spectral classes), not field-verified ground truth — field visits are currently not possible. This means the reported accuracy reflects how well the model recovers the proxy labelling rule from raw spectral bands, not necessarily how well it identifies real crop stress on the ground. Real ground truth collection remains the goal once field access resumes; this validation should be re-run against real labels at that point.

---

## 7. Deep Learning: 1D CNN and RF-vs-CNN Comparison

**Architecture** (per roadmap spec): `Conv1d(64) → ReLU → Conv1d(128) → ReLU → GlobalAvgPool → FC(64) → FC(n_classes)`, with softmax handled internally by the `CrossEntropyLoss` training criterion rather than as a separate output layer. Input: same 11 leakage-safe features as the RF (10 raw bands + EVI), treated as a 1-channel, 11-length sequence per pixel.

**Training:** Adam optimizer, lr=1e-3, batch size 64, max 100 epochs, early stopping on validation loss (patience 10 epochs). Training loss dropped from ~1.04 to ~0.05 over the first ~10 epochs, then plateaued with normal minibatch-scale noise. Early stopping triggered at epoch 71; the best model (validation loss 0.0456, from epoch 61) was restored rather than the final epoch's weights. No signs of divergence or instability at any point in training (see `docs/cnn_training_curve.png`).

### Test Set Performance

| Metric | RF | CNN |
|---|---|---|
| Accuracy | 0.9865 | 0.9876 |
| Cohen's Kappa | 0.9797 | 0.9814 |

| Class | RF F1 | CNN F1 |
|---|---|---|
| bare_soil | 1.00 | 1.00 |
| healthy | 0.98 | 0.98 |
| stressed | 0.98 | 0.98 |

The CNN edges out the RF by roughly 0.1 percentage point on both accuracy and Kappa — both models perform essentially at parity, with `bare_soil` perfectly separated by both and the CNN showing marginally fewer healthy↔stressed misclassifications (11 total vs. RF's 12), consistent with the same NDRE-boundary explanation given in Section 5.

### Interpretation

This near-tie is expected, not a disappointing result, and is itself worth stating explicitly in the discussion section. The roadmap's CNN architecture is designed with true hyperspectral input in mind (200+ narrow spectral bands, e.g. from EnMAP), where a convolutional model's ability to learn local patterns across many adjacent bands provides real advantage over a tree-based model. This project's actual sensor is Sentinel-2, a multispectral (not hyperspectral) instrument with only 11 usable features after preprocessing — EnMAP was evaluated for this AOI and found to have no usable coverage (see Key Findings in the master project file). With only 11 input features, there is limited room for a deeper architecture to discover patterns a well-tuned Random Forest cannot already capture from the same raw information.

A reasonable framing for the paper: *Random Forest is sufficient at this feature count; a CNN's advantage over tree-based methods would likely grow with a genuinely hyperspectral input, which this study's sensor could not provide for the study AOI.* This also motivates the value of a future hyperspectral extension (e.g. EnMAP over a different AOI with confirmed coverage) as follow-up work, rather than treating the near-tie as a shortcoming of the CNN implementation.

**Model saved to** `models/cnn_baseline.pth` (gitignored, regenerable via `scripts/train_cnn.py`).