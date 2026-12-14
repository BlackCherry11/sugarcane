# Lumora Sugarcane Pilot Summary

## Bottom line

The Mahonda sugarcane pilot is a monitoring prototype for the Mahonda Sugar
Estate in Zanzibar. It is kept separate from the main Lumora crop-stress
project: it lives on the `feature/sugarcane-pilot` branch, which is not merged
into `dev` or `main`. It combines:

- **NISAR L-band radar** for standing plant structure through clouds and rain.
- **Sentinel-2 multispectral imagery** for field greenness (NDVI).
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
- The 79 field outlines cover about **517 hectares** in total. The dashboard
  computes this from the outlines. Older notes gave about 430 ha, which does not
  match the outlines.

### NISAR

The NISAR ingestion workflow is implemented in
[`batch_read_nisar.py`](../scripts/sugarcane/batch_read_nisar.py):

- Searches ASF/Earthdata for full-coverage NISAR GCOV scenes.
- Uses dual-polarisation 10 m products containing HH and HV.
- Extracts only the Mahonda window rather than downloading complete scenes,
  three scenes at a time.
- Records which NASA release each scene came from in `manifest.csv`.
- Converts backscatter to dB.
- Produces four-band GeoTIFFs:
  - HH dB
  - HV dB
  - Validity mask
  - AOI polygon mask

The current data cover **14 radar dates** (28 scenes, ascending and
descending) from 23 June to 8 December 2026. There is one 24-day gap, from
17 July to 10 August; every other step is 12 days. June to October comes from
NASA's provisional V1 release and November to December from V1. A check at
places that barely change (buildings, woodland) found no jump between the two
releases; see [the pipeline notes](../scripts/sugarcane/README.md).

### Sentinel-2

The optical workflow is implemented in
[`s2_field_ndvi.py`](../scripts/sugarcane/s2_field_ndvi.py):

- Queries Sentinel-2 Level-2A through Google Earth Engine.
- Calculates NDVI.
- Masks cloud, shadow, and cirrus using SCL classes 3, 8, 9, and 10.
- Aggregates median NDVI per field.
- Records the clear-pixel fraction so cloudy observations can be filtered.

The field dataset holds 4,582 per-field Sentinel-2 readings from 58 image dates
(3 June to 10 December 2026). Many are cloudy and are filtered out by their
clear share, so the number of usable photos varies by field.

## Spatial processing

Field statistics deliberately avoid boundaries and mixed pixels:

1. Field polygons are shrunk by 20 m.
2. The shrunken polygons are rasterised onto the NISAR grid.
3. Median HV and HH are calculated per field and date.
4. Full field outlines are retained separately for dashboard display.

The field medians come from
[`fields_nisar_series.py`](../scripts/sugarcane/fields_nisar_series.py) and the
dashboard files from
[`build_fields_for_pilot_page.py`](../scripts/sugarcane/build_fields_for_pilot_page.py).
[`update_data.py`](../scripts/sugarcane/update_data.py) runs the whole pipeline in
one go.

## Change detection method

[`compare_fields_ndvi_hv.py`](../scripts/sugarcane/compare_fields_ndvi_hv.py):

- Finds each field's largest consecutive HV decline.
- Finds its largest consecutive NDVI decline.
- Interpolates NDVI onto radar dates.
- Calculates radar/optical correlation.
- Marks a cross-sensor drop (`real_drop`) when:
  - HV declines by at least 3 dB, and
  - NDVI declines by at least 0.15.
- Assigns each field a status with the rule in
  [`sugarcane_rules.py`](../sugarcane_rules.py), which the dashboard also uses:
  changed sharply if the radar drop is 3.5 dB or more, or a cross-sensor drop;
  changed if it is 1.5 dB or more; no change otherwise.

With data up to 8 December 2026:

- **9 fields** with a cross-sensor drop, **70** without.
- Status: **9 changed sharply, 30 changed, 40 no change.**
- Before the November–December data the split was 9 / 27 / 43. Fields 8, 14
  and 21 moved from no change to changed after moderate radar drops (about
  2 dB) in late November or early December, without a matching fall in
  greenness.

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

These rates come from the June to October data and compare small spots with
the rest of their own field. They are not false-alarm rates for the whole-field
statuses, which have not been measured; that needs records from the estate.

## Dashboard functionality

The current dashboard provides:

- 79-field interactive map.
- Satellite imagery and street-map basemaps.
- Field selection by clicking polygons or using an annotated selector.
- Three-state status colours.
- Quick demonstrations using Fields 59, 68, 60, 67, 12, 34, and 45.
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

## Example fields

The dashboard's example fields, with data up to 8 December 2026:

- **Field 59:** radar fell 4.7 dB (to about a third of its earlier signal)
  between 17 July and 10 August; greenness fell 0.19 between 28 and 30 July.
- **Field 68:** radar fell 5.6 dB between 17 July and 10 August; greenness fell
  0.33 between 30 July and 2 August.
- **Fields 60 and 67:** radar fell 3.7 to 3.8 dB in the same window, with
  greenness falling about 0.35 in mid to late July.
- **Field 12:** a moderate radar drop of 2.1 dB between 9 and 21 October.
- **Fields 34 and 45:** no big radar drop and little change in greenness over
  the season.

The four red fields look like cutting or clearing, but none has been checked
on the ground yet.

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

The sugarcane pilot applies the same satellite monitoring idea at field level
for one estate. It is kept separate from that earlier work and is not merged
into it.

## Main limitations

1. **Sugarcane is not field-verified**; it remains an assumption in the
   configuration and processing scripts.
2. **No independent harvest ground truth** is present yet. The scout logger is
   intended to collect it prospectively.
3. **The season mixes two NASA radar releases** (provisional V1 up to
   21 October, V1 from 2 November). No jump was found between them, but the
   earlier dates should be re-read when NASA reprocesses them.
4. Radar thresholds are empirically tested but still based on this pilot
   dataset, not broad multi-estate validation.
5. Sentinel-2 observations are irregular because cloud masking removes many
   dates.
6. Cross-sensor correlation indicates agreement, not necessarily causal
   agronomic diagnosis.
7. Scout logs are stored in a local CSV with no authentication, database, or
   multi-user synchronisation.
8. The dashboard reads pre-generated CSV and GeoJSON files and does not
   refresh by itself. `update_data.py` brings them up to date in one command;
   the result is then committed and pushed by hand.

Overall, the codebase contains a credible end-to-end **research prototype for
harvest/change screening**, with careful preprocessing and a spot-level false-alarm test,
but it still needs field validation, crop confirmation and operational data
infrastructure before production deployment.
