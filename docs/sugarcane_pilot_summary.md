# Lumora Sugarcane Pilot Summary

## Bottom line

Lumora's current flagship is an operational monitoring prototype for the
Mahonda Sugar Estate in Zanzibar. It combines:

- **NISAR L-band radar** for standing plant structure through clouds and rain.
- **Sentinel-2 optical imagery** for field greenness and NDVI.
- Hand-drawn field boundaries for **79 estate fields**.
- A Streamlit dashboard classifying each field as:
  - Changed sharply
  - Changed
  - No change

The pilot is designed for harvest detection and scouting prioritisation, not
yet as a validated production agronomic system.

## Study area and data

The pilot configuration is in [`config.py`](../config.py):

- Mahonda AOI: approximately 5 x 6.5 km.
- Field boundaries:
  [`mahonda_fields_manual.gpkg`](../data/aoi/mahonda_fields_manual.gpkg).
- Crop type is explicitly marked as **assumed sugarcane, not yet confirmed**.
- The current field GeoJSON contains 79 fields with approximately **517.4
  hectares** total. This conflicts with the dashboard and documentation, which
  repeatedly state approximately 430 hectares.

### NISAR

The NISAR ingestion workflow is implemented in
[`batch_read_nisar.py`](../scripts/sugarcane/batch_read_nisar.py):

- Searches ASF/Earthdata for full-coverage NISAR GCOV scenes.
- Uses dual-polarisation 10 m products containing HH and HV.
- Extracts only the Mahonda window rather than downloading complete scenes.
- Converts backscatter to dB.
- Produces four-band GeoTIFFs:
  - HH dB
  - HV dB
  - Validity mask
  - AOI polygon mask

The repository contains **20 NISAR observations**: 10 dates across ascending
and descending passes from June through October 2026.

### Sentinel-2

The optical workflow is implemented in
[`s2_field_ndvi.py`](../scripts/sugarcane/s2_field_ndvi.py):

- Queries Sentinel-2 Level-2A through Google Earth Engine.
- Calculates NDVI.
- Masks cloud, shadow, and cirrus using SCL classes 3, 8, 9, and 10.
- Aggregates median NDVI per field.
- Records the clear-pixel fraction so cloudy observations can be filtered.

The current field dataset contains 3,634 Sentinel-2 field observations, though
availability varies by field and date.

## Spatial processing

Field statistics deliberately avoid boundaries and mixed pixels:

1. Field polygons are shrunk by 20 m.
2. The shrunken polygons are rasterised onto the NISAR grid.
3. Median HV and HH are calculated per field and date.
4. Full field outlines are retained separately for dashboard display.

This logic is implemented in
[`build_fields_for_pilot_page.py`](../scripts/sugarcane/build_fields_for_pilot_page.py)
and [`fields_nisar_series.py`](../scripts/sugarcane/fields_nisar_series.py).

## Change detection method

[`compare_fields_ndvi_hv.py`](../scripts/sugarcane/compare_fields_ndvi_hv.py):

- Finds each field's largest consecutive HV decline.
- Finds its largest consecutive NDVI decline.
- Interpolates NDVI onto radar dates.
- Calculates radar/optical correlation.
- Marks a field as a confirmed “real drop” when:
  - HV declines by at least 3 dB, and
  - NDVI declines by at least 0.15.

The current comparison output reports:

- **9 fields** with a cross-sensor drop.
- **70 fields** without a qualifying cross-sensor drop.
- The dashboard then applies its three-state presentation:
  - 9 sharp changes
  - 27 moderate changes
  - 43 with no change

The dashboard's core implementation is [`app.py`](../app.py).

## False-alarm testing

[`false_alarm_test.py`](../scripts/sugarcane/false_alarm_test.py) tests random
sub-field areas assumed to be healthy:

- 46,153 sampled spots.
- Spot sizes:
  - 3 x 3 pixels = 30 m
  - 5 x 5 pixels = 50 m
  - 7 x 7 pixels = 70 m
- At a 3 dB threshold, the 30 m spot false-alarm rate is approximately
  **7.6%**.
- At a 4 dB threshold requiring agreement between both radar passes, the 50 m
  false-alarm rate is approximately **0.5%**.

This supports the operational distinction between:

- Severe drops: likely harvest or clearing.
- Moderate drops: scouting priority, but not proof of harvest.
- Small changes: likely normal variability, soil moisture, or radar noise.

## Dashboard functionality

The current dashboard provides:

- 79-field interactive map.
- Satellite imagery and street-map basemaps.
- Field selection by clicking polygons or using an annotated selector.
- Three-state status colours.
- Quick demonstrations using Fields 59, 68, 60, 67, 12, 1, and 13.
- Field size and football-pitch equivalents.
- Plain-language field summaries.
- Technical specialist details showing:
  - Radar dB change
  - NDVI change
  - Cross-sensor correlation
  - Detection window
- Synchronized NDVI and radar time-series charts.
- Date slider and map display modes.
- Local scout inspection logging to CSV.
- Downloadable field inspection reports.

The dashboard is intentionally written for farm managers and field scouts
rather than remote-sensing specialists.

## Demonstrated pilot findings

The project documentation highlights several representative cases:

- **Field 59:** approximately 66% estimated plant-cover loss during an August
  harvest window.
- **Field 68:** approximately 72% loss during July.
- **Field 67:** a late-August cut with very high cross-sensor agreement.
- **Field 12:** moderate gradual change requiring field inspection.
- **Fields 1 and 13:** stable standing crop examples.

The primary operational message is: **use radar to identify structural
crop-cover changes, use Sentinel-2 to corroborate them, and send scouts to
moderate or ambiguous cases.**

## Relationship to the earlier Lumora project

The repository also contains an older Sentinel-2 research system:

- Original 6 x 6 km South-Central Unguja AOI.
- Seven usable Sentinel-2 scenes.
- Proxy classes: healthy, stressed, and bare soil.
- Random Forest and 1D CNN models.
- Accuracy around 0.99 against proxy labels.
- Flood monitoring was deferred.

That material is documented in [`Progress.md`](../Progress.md),
[`validation_report.md`](validation_report.md), and the archived dashboard
[`app_crop_stress.py`](../archive/app_crop_stress.py).

The sugarcane pilot is therefore a redesign from a research classification
demonstrator into a field-level monitoring and decision-support application.

## Main limitations

1. **Sugarcane is not field-verified**; it remains an assumption in the
   configuration and processing scripts.
2. **No independent harvest ground truth** is present yet. The scout logger is
   intended to collect it prospectively.
3. **The 517.4 ha computed area conflicts with the documented “~430 ha” figure.**
4. Radar thresholds are empirically tested but still based on this pilot
   dataset, not broad multi-estate validation.
5. Sentinel-2 observations are irregular because cloud masking removes many
   dates.
6. Cross-sensor correlation indicates agreement, not necessarily causal
   agronomic diagnosis.
7. Scout logs are stored in a local CSV with no authentication, database, or
   multi-user synchronisation.
8. The dashboard depends on pre-generated CSV and GeoJSON products; it does not
   currently refresh satellite data automatically.

Overall, the codebase contains a credible end-to-end **research prototype for
harvest/change screening**, with strong preprocessing and false-alarm analysis,
but it still needs field validation, crop confirmation, area reconciliation,
and operational data infrastructure before production deployment.
