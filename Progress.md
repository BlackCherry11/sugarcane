# Lumora — Progress Log

Running log of milestones for the Lumora project.

---

## Week 1-2: Environment & AOI Setup

- Environment set up (`hsi`, Python 3.11), all core packages verified
- Registered on all four data portals; GEE pipeline verified end-to-end
- AOI finalized: south-central Unguja, 6x6 km, validated for cropland
- First Sentinel-2 scene downloaded and verified (Jan 2025, <7% cloud)

## Week 3-4: Preprocessing Pipeline & Scene Collection

- Built full preprocessing pipeline: cloud masking (SCL-based),
  normalization, NDVI/NDWI/NDRE/EVI computation — refactored into a
  reusable `preprocess_scene()` function
- Verified outputs visually (matplotlib previews) — real field
  boundaries, roads, and cloud patterns confirmed
- Ran the Sentinel-2 candidate hunt: 56 scenes evaluated across
  Jan 2025 - Aug 2026, only 7 passed the 20% AOI-masked threshold
  (~87.5% discard rate)
- **Key finding:** tile-level cloud % (Sentinel-2 metadata) does not
  reliably predict AOI-level cloud % — every candidate had to be
  downloaded and actually masked to know if it was usable
- **Key finding:** zero keeper scenes in Feb/Jun/Jul/Aug/Sep/Oct —
  points to a wet/cloudy season pattern for this AOI, not bad luck
- EnMAP evaluated via DLR EOC STAC API — only 2 scenes exist over this
  AOI, both ~100% cloud cover. Dropped from the pipeline
- Sentinel-1 / flood monitoring module explicitly deferred indefinitely
  — scope narrowed to crop-stress detection only
- Infrastructure hardening: centralized `config.py`/`config.example.py`,
  fixed script import paths, automated Drive sync via rclone,
  self-cleaning discard logic, scene log spreadsheet sync

## Week 5: Proxy Labelling & Training Data Prep (2026-08-14)

Field ground truth visits aren't currently possible, so training data
prep proceeded using a literature-threshold proxy-labelling approach
instead of waiting on field access.

- Defined 4 classes via NDVI/NDRE/NDWI thresholds (binary stress, no
  severity grading): `healthy`, `stressed`, `bare_soil`, `water`
- Built `build_proxy_labels.py` — sampled up to 300 points/class/scene
  across all 7 keeper scenes, min 3px spacing to reduce spatial
  autocorrelation
- Raw output: 6,315 points. `water` returned only 15 total (AOI has
  minimal open water) — dropped, too few to train/validate on
- Found 26 `bare_soil` points with anomalous negative NDVI, several
  recurring at the same coordinates across multiple scene dates —
  identified as a real small wet-soil/pond feature at the AOI edge, not
  a bug. Dropped for label cleanliness
- Final proxy-labelled set: 6,274 points (healthy 2,100 / stressed 2,100
  / bare_soil 2,074)
- Built `build_training_dataset.py` — joins raw 10 bands + EVI to each
  point, spatial-block train/val/test split (not random, per roadmap)
- First split attempt (6×6 grid, 36 blocks) produced class-imbalanced
  splits (test set 53% healthy vs. 33% expected) — a few spatially
  homogeneous blocks skewed random block assignment. Fixed by increasing
  to a 10×10 grid (100 blocks); rerun came back balanced
- **Output:** `data/processed/training_data/labelled_dataset.csv` —
  6,274 rows, ~72/14/14 train/val/test split
- Training data prep (roadmap Week 5 deliverable) is functionally
  complete. **Caveat:** labels are proxy/literature-derived, not
  field-verified — flagged in master file and to be mentioned in Friday
  report. Real ground truth still the goal once field access resumes;
  will replace/supplement proxy labels through the same pipeline when
  available

## Week 6-8: Baseline Modelling, Validation & Deep Learning (2026-08-15)

- Built `train_baseline_rf.py` — trained Random Forest on two feature
  sets: `full_with_indices` (includes ndvi/ndre/ndwi, val accuracy
  1.0000 — label leakage, kept only as a sanity check) and
  `leakage_safe` (10 raw bands + evi only, val accuracy 0.9929)
- Tuned `leakage_safe` model via GridSearchCV (PredefinedSplit
  respecting the spatial-block split). Best params: `max_depth=None,
  min_samples_leaf=1, n_estimators=100`
- **Test-set result:** accuracy 0.9865, Cohen's Kappa 0.9797. Only
  confusion is healthy↔stressed (12 pixels total) — expected, given
  `stressed` includes a red-edge-only boundary case. `bare_soil`
  perfectly separated
- Feature importance: EVI (0.295) and B4/red band (0.281) dominate —
  consistent with chlorophyll absorption and vegetation vigor
- Built `classify_scene.py` — applied model to full scene `S2_20251212`
  (0% masked): 74.59% healthy, 22.81% stressed, 2.61% bare_soil.
  Visually checked in QGIS
- **Limitation found:** `stressed` class picks up built-up/settlement
  pixels in the southern AOI corner — no land-cover mask applied before
  proxy-label sampling. Documented as a known limitation, not fixed
  yet; proper fix (ESA WorldCover mask) deferred to Phase 3
- Added leave-one-block-out spatial CV (100 folds) to
  `train_baseline_rf.py`: mean accuracy 0.9903 (std 0.0141), mean Kappa
  0.9761 — close to the single-split test result, confirming the
  original split wasn't leaking adjacent-pixel information
- Added Producer's/User's Accuracy per class, confirming the same
  healthy↔stressed asymmetry in standard remote-sensing terms
- Built `train_cnn.py` — 1D CNN in PyTorch (same 11 leakage-safe
  features as RF): Conv1d(64)→ReLU→Conv1d(128)→ReLU→GlobalAvgPool→
  FC(64)→FC(3), Adam lr=1e-3, batch 64, early stopping on val loss.
  Training ran cleanly, early stopping at epoch 71 (best at epoch 61)
- **CNN test-set result:** accuracy 0.9876, Kappa 0.9814 — essentially
  at parity with RF (~0.1 point better). Expected given only 11 input
  features rather than the 200+ band hyperspectral input the CNN
  architecture is really designed for
- Wrote up full validation report (`docs/validation_report.md`):
  hyperparameters, test metrics, confusion matrix, Producer's/User's
  Accuracy, spatial CV, feature importance, error analysis, RF-vs-CNN
  comparison, proxy-labelling caveat
- Friday progress report sent to professor, covering Lumora and
  ultrasonics track
- Module 2 (flood detection) deferred per the roadmap's own official
  End-Wk-8 fallback ("drop flood, go deep on agriculture only") — not
  a missed deliverable
- **All four Weeks 6-8 roadmap rows now complete:** RF baseline, 1D
  CNN, flood detection (deferred per roadmap), model validation

## Next Up

- Real ground truth collection whenever field access resumes — will
  replace/supplement proxy labels and trigger a re-train/re-evaluate of
  both RF and CNN
- Settlement-mask fix (ESA WorldCover, applied before proxy-label
  sampling or at prediction time) — Phase 3, not urgent
- EnMAP mainland Tanzania coverage check — open thread, not urgent;
  first STAC API query attempt failed (bbox filtering didn't work),
  needs a corrected query or manual check via EOWEB-GeoPortal