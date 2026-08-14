# Lumora — Progress Log

Running log of milestones for the Lumora project.

---

## Week 1-2: Environment & AOI Setup

- Environment set up (`hsi`, Python 3.11), all core packages verified
- Registered on all four data portals; GEE pipeline verified end-to-end
- AOI finalized: south-central Unguja, 6x6 km, validated for cropland
- First Sentinel-2 scene downloaded and verified (Jan 2025, <7% cloud)
- Literature review (5 paper summaries) and spectral band diagram
  explicitly deprioritized — dropped from active scope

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

## Next Up

- Random Forest baseline (Phase 2, Weeks 6-8): train on
  `labelled_dataset.csv`, tune via GridSearchCV, evaluate accuracy/
  Kappa/per-class F1/confusion matrix, plot feature importance
- Literature review (crop classification, flood mapping) — still
  deprioritized, needed eventually to support proxy-label threshold
  citations in methodology
- Real ground truth collection whenever field access resumes
