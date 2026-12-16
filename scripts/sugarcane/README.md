# Mahonda sugarcane pilot: data pipeline

The crop in this area is assumed to be sugarcane; that has not been confirmed on the ground.
This work lives on the `feature/sugarcane-pilot` branch and is kept separate from the main
Lumora project: do not merge it into `dev` or `main`.

## Updating the dashboard data

```bash
conda activate hsi
python scripts/sugarcane/update_data.py --dry   # what is new; fetches nothing
python scripts/sugarcane/update_data.py         # fetch, check, rebuild
```

It needs the NASA Earthdata login saved in `~/.netrc` and Earth Engine access for
`GEE_PROJECT_ID` in `config.py`. Four new radar dates take about two minutes. The run ends with
the fields whose status changed.

Then look at the dashboard locally (`streamlit run app.py`), commit the files it reads
(`data/processed/dashboard/mahonda_*_fields.*` and `data/processed/fields_ndvi_hv_comparison.csv`)
and push. Pushing `feature/sugarcane-pilot` updates the live Streamlit app.

NISAR passes over the estate about every 12 days, once ascending and once descending on the
same date. Sentinel-2 photos arrive every few days, but in the rainy season most are cloudy.

## Steps

| Script | What it does | Writes (under `data/processed/`) |
|---|---|---|
| `batch_read_nisar.py` | Finds NISAR GCOV scenes that cover the whole area and reads only the Mahonda window, three at a time. Never replaces a file on disk unless given `--upgrade`. | `nisar_mahonda/*.tif`, `nisar_mahonda/manifest.csv` |
| `fields_nisar_series.py` | Median HV and HH per field (fields shrunk by 20 m) for every scene. | `fields_nisar_series.csv`, `nisar_mahonda_fields.tif` |
| `s2_field_ndvi.py` | Per-field NDVI and clear share for new Sentinel-2 images; re-checks the last 10 days for late arrivals. | `s2_field_ndvi.csv` |
| `check_release_jump.py` | Compares the radar step where NASA's release changes with the normal 12-day steps. `update_data.py` stops if it finds a jump. | (prints only) |
| `compare_fields_ndvi_hv.py` | Biggest drops, timing, correlation and field status. | `fields_ndvi_hv_comparison.csv` |
| `build_fields_for_pilot_page.py` | The three files `app.py` reads. | `dashboard/` |

Shared paths and helpers are in `common.py`. The status rule is in `sugarcane_rules.py` at the
repo root, used by both this pipeline and `app.py`. Each script can also be run on its own.

Only the comparison table and the three dashboard files are in git. Everything else in
`data/processed/` stays on this computer.

## NASA radar releases

June to October 2026 comes from NASA's provisional V1 release; November onwards from V1.
`manifest.csv` records the release of every scene, and the dashboard's specialist details show it.
[ASF's NISAR user guide](https://nisar-docs.asf.alaska.edu/availability-overview/) says data from
before 21 October 2026 is due to be reprocessed in 2027. When that appears,
`batch_read_nisar.py` lists the dates that have a newer release; re-read them with
`python scripts/sugarcane/batch_read_nisar.py --run --upgrade`, then run `update_data.py`.

On 14 December 2026 the check found no jump between the two releases. At places that barely
change, the step from 21 October to 2 November was −0.15 dB on the ascending pass and +0.50 dB
on the descending pass; normal 12-day steps reached ±0.6 dB.

## Candidate sand pits (bare-ground patches)

Places anywhere in the radar window that lost their vegetation and have stayed bare (or flooded)
for at least three clear quarters, from Sentinel-2 since 2019. A harvested field regrows within a few
months, so it is not flagged; a sand pit, new building, fallow plot or pond is. Every patch needs a
look on high-resolution imagery or on the ground.

- `bare_ground_patches_gee.js`: paste into the [Earth Engine Code Editor](https://code.earthengine.google.com)
  and press Run. Shows the patches on a map, prints a table, and offers CSV and GeoJSON exports to
  Google Drive in the Tasks tab. The field outlines are inside the script; nothing to upload.
- `bare_ground_patches.py`: the same method from Python (needs `GEE_PROJECT_ID`); writes
  `dashboard/mahonda_bare_patches.geojson` and `.csv`. Not part of `update_data.py` yet.
- `radar_check_patches.py`: needs the radar tiles. It adds NISAR to those patches and gives each one a
  hint: building (bright HH), bare or pit (low HV), or still vegetated. It also finds ground outside the
  fields that radar says went bare since June, and checks each spot against the latest quarter of
  Sentinel-2.

## Alerts page and the monthly watch

`update_data.py` now ends with a threat watch (step 7; skip it with `--skip-alerts`). It runs the
two bare-ground scripts above, `scan_field_spots.py` (50 m cut patches inside fields) and
`field_edges.py` (fields whose edges got weaker than their middle, a low-confidence grazing hint).
`build_alerts.py` then merges everything into `dashboard/mahonda_alerts.csv`, comparing it with the
previous file, so each alert is marked new, growing or same and keeps the date it was first flagged.
The **Alerts** page (`pages/2_Alerts.py`, linked from the top of `app.py`) shows them on a map, with
a check list and a form for scouts. Scout findings go to `dashboard/alert_scout_logs.csv` on the
computer running the app; like the field log, they are not shared or committed.

`.github/workflows/monthly-watch.yml` runs `update_data.py` on the 2nd of every month and commits
the dashboard files. It needs the repository secrets `GEE_SERVICE_ACCOUNT_KEY` and
`EARTHDATA_NETRC`, and the variable `GEE_PROJECT_ID` (details at the top of the file).

## Fire scars, harvest tracker, crop health, gaps in the cane

- `fire_scars.py`: burned ground since 1 June, from Sentinel-2. It looks for a sharp fall in the burn
  ratio, with ground that is dark (charred) rather than bare soil, seen in at least two clear photos.
  It stays well clear of clouds and checks NASA FIRMS hot spots. Inside a field, a scar may be a
  planned pre-harvest burn. It takes about 8 minutes, most of it downloading photos.
- `harvest_and_health.py`: which fields were cut this season and when (greenness falls, confirmed by
  radar where possible), and crop health. It flags standing fields well below the other standing
  fields, and cut fields that are not regrowing while fields cut in the same month are. Grazing on
  the young cane is one cause. It needs no internet. The **Harvest tracker** page
  (`pages/3_Harvest_tracker.py`) shows the result.

- `regrowth_gaps.py`: gaps in the cane. From the last 40 days of clear Sentinel-2 photos (clouds
  masked with Cloud Score+), it finds bare patches inside fields that are otherwise green, in
  standing cane or at least 8 weeks after a cut. A field is listed when gaps cover 8% or more of it
  and at least 0.25 ha. The latest NISAR date is used as a cross-check: if the radar also sees less
  cane in the patch, the alert is high priority. Gaps smaller than about 20 m across can't be seen.
  It runs after `harvest_and_health.py` and is shown on the Harvest tracker page (yellow outlines).

All three feed `build_alerts.py` (kinds: Fire scar, Slow regrowth, Falling behind, Gaps in cane).

Not built yet, because the data can't support them reliably today: ageing ratoons (cut cycles here
run about 18 months, so 2019 to 2026 holds only two or three cycles per field, and estate-wide brown
spells such as early 2023 make cut dates uncertain; the estate's planting and ratoon records would
fix that), drought stress (needs rainfall and crop-age data to separate it from young or cut cane),
waterlogging (L-band radar under a full cane canopy is ambiguous and there is only one rainy season
of NISAR data so far) and encroachment onto estate land (needs the estate boundary; buildings and
tracks are mostly smaller than a 10 m pixel).

## Reports and email

`update_data.py --reports` adds step 8:
- `evidence_pack.py`: a PDF with one page per top sand-pit or clearing site. Each page has a
  true-colour image per year since 2019, the site's greenness each quarter, and radar since June.
  `--ids A001 A004` picks the sites.
- `monthly_report.py`: a one-page PDF for estate management, plus a short text summary.
- `send_report_email.py`: emails both PDFs if `SMTP_USER`, `SMTP_PASSWORD` and `REPORT_TO` are set
  (for Gmail, use an app password). Otherwise it sends nothing.
The PDFs go to `data/processed/reports/` and `evidence/`. They aren't committed, and the monthly
GitHub job keeps them with each run under Artifacts.

## Other scripts

- `false_alarm_test.py` and `scan_field_spots.py`: the spot tests behind the 7.6% and about 0.5%
  figures, run on the June to October data. They compare small spots with the rest of their own
  field, so they say nothing about the whole-field status. They read every scene on disk, so
  running them again now includes November and December.
- `archive/`: the earlier block-based analysis and one-off checks, kept for the record. Their
  paths are not maintained.
