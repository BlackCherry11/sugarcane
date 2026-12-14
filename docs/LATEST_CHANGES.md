# Lumora — Latest Changes & System Updates (Mahonda Pilot Redesign)

> **Historical record (November 2026); parts of it are out of date.** The dashboard was corrected
> on 14 December 2026. For the current state, see [the pilot summary](sugarcane_pilot_summary.md)
> and [the pipeline notes](../scripts/sugarcane/README.md). The main corrections:
>
> - The 79 fields cover about 517 ha, not ~430 ha.
> - The "under 1%" and "~7%" false-alarm rates quoted for the statuses are not supported. The
>   spot test in `false_alarm_test.py` compares small spots with the rest of their own field; it
>   does not measure whole-field status. That rate has not been measured yet.
> - The statuses are not "verified", and a radar drop is not a percentage loss of plant cover or
>   biomass. No field has been checked on the ground yet.
> - "No change" means the biggest drop between consecutive radar dates was under 1.5 dB, not that
>   the signal stayed within ±1.5 dB on every pass.
> - Sentinel-2 is multispectral; the pilot uses no hyperspectral data.
> - With data up to 8 December 2026 the split is 9 changed sharply, 30 changed, 40 no change.

**Document:** Comprehensive Log of All Recent System Modifications, Architectural Refactoring, and UX Overhauls  
**Project:** Lumora Hyperspectral & Radar Intelligence Platform  
**Location:** `/Users/edwin/Documents/GitHub/Lumora/`  
**Branch:** `feature/sugarcane-pilot`  
**Environment:** Python 3.12.16 (Conda `hsi`), Streamlit 1.67.0  
**Date:** November 2026  

---

## 1. Executive Summary

The Lumora platform was previously structured as an internal, academic diagnostic bench focused on remote-sensing research (6×6 km Sentinel-2 proxy-label classification in South-Central Zanzibar). While technically rigorous, the interface was intimidating and difficult to navigate for laypeople, farm managers, agricultural extension officers, and factory supervisors.

In this update, the dashboard has been completely re-engineered into an **executive-ready, operational decision-support tool** tailored specifically to the **Mahonda Sugarcane Estate** (79 hand-drawn fields, ~430 hectares). Technical jargon (decibels, radar polarizations, raw band tags, spectral wavelengths) has been replaced with plain-language agricultural concepts (biomass loss percentages, greenness scores, and a verified three-state status model), while preserving full access to underlying physics in a collapsed specialist drawer.

---

## 2. File & Architectural Restructuring

To ensure a seamless user experience while preventing any loss of prior research code, the repository structure was updated as follows:

| File Path | Previous Role | Current Role | Notes |
| :--- | :--- | :--- | :--- |
| **`app.py`** | 6×6 km Sentinel-2 Crop Stress Classifier | **Flagship Mahonda Sugarcane Monitor** | Running `streamlit run app.py` now launches the polished sugarcane pilot demo directly. |
| **`app_crop_stress.py`** | *Did not exist* | **Archived Research Dashboard** | Full, unaltered copy of the original Sentinel-2 6×6 km research application. Zero research code lost. |
| **`pages/1_Crop_Stress_Research.py`** | *Did not exist* | **Multi-Page Research Portal** | Makes the original research classifier accessible from the Streamlit sidebar whenever multi-page navigation is opened. |
| **`pages/1_Mahonda_Pilot.py`** | Early experimental pilot page | **Archived to `pages/_1_Mahonda_Pilot.py.bak`** | Renamed with a leading underscore so Streamlit ignores it, preventing duplicate pages in the sidebar. |
| **`.gitignore`** | Missing `.streamlit/` ignore | **Updated** | Added `.streamlit/` to ignore local credentials while tracking project configuration. |
| **`.streamlit/config.toml`** | *Did not exist* | **Local Streamlit Configuration** | Configured headless execution, disabled telemetry prompts, and eliminated sandbox permission errors. |

---

## 3. Comprehensive Before-vs-After Comparison

### A. Terminology & Jargon Replacement

| Concept | First Version (Technical / Confusing) | New Version (Layman-Friendly) | Impact |
| :--- | :--- | :--- | :--- |
| **Field Boundaries** | Repeatedly referred to as `"field block"` and *"the shape the computer drew"* (leftover from automatic segmentation). | **"Field"** or **"Hand-drawn field"** across all headers, cards, tooltips, and legends. | Accurately describes the 79 human-traced estate field units rather than obsolete machine clusters. |
| **Radar Plant Signal** | Labeled as `NISAR L-band HV (dB)` with values like `-14.2 dB` vs `-18.5 dB`. | **"How much ground cover changed since June"** and **"Plant cover from radar"**. | Farm staff immediately understand what is being monitored without needing a radar physics background. |
| **Drop Magnitude** | Reported as a raw logarithmic drop (e.g., `-4.7 dB` or `-5.6 dB`). | **Intuitive percentage loss** (e.g., *"Plant cover dropped sharply by about 66%"* for Field 59). | Calculated via linear power loss $(1 - 10^{\Delta/10}) \times 100$, translating confusing logarithmic units into concrete field loss. |
| **Optical Satellite Data** | Labeled strictly as `Sentinel-2 NDVI` (Normalized Difference Vegetation Index). | **"How green the field is (from satellite photos)"** with a Greenness score from 0 to 1. | Plain language directly links satellite photos to crop leaf chlorophyll. |
| **Technical Data Storage** | Displayed raw math, sensor geometry, and formulas directly in the main user cards. | Relocated into a collapsed **"🔍 Details for specialists"** expander. | Laypeople get a clean briefing; agronomists and researchers can still inspect raw dB, NDVI, and Pearson $r$. |

---

### B. Flagging Rules & Three-State Field Classification

* **The Problem in the First Version:**
  * The original code used an arbitrary rule: flagging any drop $\ge 3\text{ dB}$ across two consecutive dates as a problem.
  * Real empirical validation tests (`scripts/sugarcane/false_alarm_test.py` across 46,153 healthy spots) showed that this $3\text{ dB}$ rule triggered a **7.6% false-alarm rate on healthy 30 m spots**, meaning the "Some change" label (1.5 to 3 dB) was mostly sensor noise and soil variation.
* **The New Three-State Classification Model:**
  Every field in the estate is now classified into one of three verified states:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        79 MONITORED FIELDS                             │
├──────────────────┬──────────────────────┬──────────────────────────────┤
│  🔴 Changed Sharply│  🟠 Changed (Gradual) │  🟢 No Change (Steady)       │
│     9 Fields     │     27 Fields        │     43 Fields                │
│  (Harvest/Cleared│  (Thinning/Moisture) │  (Vigorous Standing Canopy)  │
│  False Alarm < 1%│  False Alarm ~ 7%   │  Stable across all 20 passes │
└──────────────────┴──────────────────────┴──────────────────────────────┘
```

1. 🔴 **Changed sharply (9 fields):**
   * **Criteria:** Verified severe drop ($\ge 3.5\text{ dB}$ to $5.6\text{ dB}$, representing 50% to 72% standing biomass loss) confirmed across both radar passes and optical satellite photos.
   * **Stated Reliability:** *“Sharp drops in this range have a false-alarm rate of under 1% on healthy crops.”*
   * **Agronomic Meaning:** Scheduled cane harvesting, complete cutting, or field clearing.
2. 🟠 **Changed (27 fields):**
   * **Criteria:** Moderate gradual shift ($1.5\text{ dB}$ to $3.5\text{ dB}$ loss, representing ~20% to 40% loss).
   * **Stated Reliability:** *“Our tests show moderate changes in this range can have a ~7% false-alarm rate from natural soil moisture changes, cloud shadows, or minor weed thinning. Recommended for routine field scout checking rather than assuming cutting.”*
3. 🟢 **No change (43 fields):**
   * **Criteria:** Signal remained within $\pm 1.5\text{ dB}$ across all 20 satellite passes.
   * **Agronomic Meaning:** Stable, standing, healthy cane canopy throughout the season.

---

### C. Map Overhaul & Visual Spectrum

1. **Complete Removal of the Draw-a-Rectangle Tool:**
   * *Before:* The Leaflet Draw toolbar had a black rectangle icon encouraging users to drag boxes on the map. Drawing freehand boxes caused full-page reruns, map re-centering flashes, and high false-alarm warnings on single 10 m radar pixels.
   * *After:* Completely eliminated. Clicking any field polygon directly selects it, highlights its boundary in bright yellow, and updates all side cards instantly.
2. **Spectrum Changed from Blue-to-Red to Green-to-Red:**
   * *Before:* Used an abstract colormap from Red (loss) to Pale (neutral) to Blue (growth), which was unintuitive for agricultural users.
   * *After:* Replaced with the standard **agricultural traffic-light spectrum**:
     * 🟢 **Green (`#16a34a`):** Steady standing crop / dense canopy (0 dB and above).
     * 🟠 **Amber / Orange (`#f59e0b`):** Moderate change / gradual thinning (−1.5 to −3.5 dB).
     * 🔴 **Red (`#dc2626`):** Sharp drop / harvested or cut cane (−4 to −8 dB).
3. **Dark Mode & Contrast Fix (Dialog Box & Legend Visibility):**
   * *Before:* Hardcoded `background: white` with faint grey `#9ca3af` text caused near-invisible white-on-white text when viewed in Streamlit's dark theme.
   * *After:* Replaced with theme-adaptive styling (`rgba(128, 128, 128, 0.08)`) with dark-mode-compatible high-contrast text and solid badge pill labels (`🟢 Green`, `🟠 Amber`, `🔴 Red`) that render crisply in both dark and light modes.
4. **Interactive Map Popups (`folium.GeoJsonPopup`):**
   * *Before:* Hover tooltips only; clicking on a field did not show an on-map dialog.
   * *After:* Clicking any field polygon opens an on-map Leaflet dialog box showing:
     * **Field:** `Field 59`
     * **Area:** `4.2 ha`
     * **State:** `Changed sharply 🔴` / `No change 🟢`
5. **Default Basemap:**
   * *Before:* Defaulted to CartoDB Positron (a flat grey road map).
   * *After:* Defaulted to high-resolution **Esri World Imagery satellite photos**, making field boundaries, access tracks, tree lines, and the factory structure immediately recognizable.

---

### D. Navigation & Demonstration Features

* **Quick Jump Showcase Bar:**
  * *Before:* Users had to hunt blindly through an unlabelled dropdown of 79 numbers (`1, 2, 3...`) hoping to stumble across an active field.
  * *After:* A 7-button one-click showcase bar sits at the top of the page for rapid demonstration:
    * 🔴 **Field 59:** Textbook August harvest event (~66% cover loss, both satellites agree, cross-sensor $r = 0.86$).
    * 🔴 **Field 68:** Major July harvest event (~72% cover loss).
    * 🔴 **Field 60:** August cut event.
    * 🔴 **Field 67:** Late August cut ($r = 0.98$).
    * 🟠 **Field 12:** Example of gradual moderate change.
    * 🟢 **Field 1:** 18.6 ha large standing cane parcel.
    * 🟢 **Field 13:** Stable healthy canopy.
* **Annotated Field Selector:**
  * *Before:* Bare integer dropdown `[1, 2, ..., 79]`.
  * *After:* Every field is annotated with its area and live status:
    * `🔴 Field 59 (4.2 ha) — Changed sharply`
    * `🟠 Field 12 (4.0 ha) — Changed`
    * `🟢 Field 1 (18.6 ha) — No change`

---

### E. Field Intelligence & Operational Scouting

* **Actionable Agronomic Summary Card:**
  * Displays field size in both hectares and familiar terms (`4.2 ha · approx. 6 football pitches`).
  * Provides a clear narrative explaining what happened, the exact date window, whether optical and radar agree, and the statistical reliability of the flag.
* **Ground Scout Logging System:**
  * Features an operational ground-truth logger where field scouts or managers can record field observations directly from a phone or tablet.
  * Standardized categories: *Confirmed cane harvest*, *Normal standing mature cane*, *Young cane / ratoon sprouting*, *Cattle grazing damage*, *Sand digging / pit*, *Fallow / bare ground*, *Other*.
  * Includes an **"📥 Download Full Field Inspection Report (CSV)"** button to export scout records for field crews.

---

### F. Synchronized Dual Time-Series Charts

* **Panel 1: Optical Greenness (Sentinel-2 NDVI):**
  * Measures leaf chlorophyll and vegetation vigor from satellite photos.
  * Shaded benchmark bands: *"Thick green plants"* (>0.6) vs. *"Mostly bare ground"* (<0.25).
* **Panel 2: Plant Cover from Radar (NISAR L-band HV):**
  * Measures physical cane stalk volume through clouds and rain.
  * Shaded benchmark bands: *"Dense mature standing crop"* vs. *"Cut stubble / bare ground"*.
  * Simplified Y-axis: Replaced confusing negative decibel numbers with intuitive vertical levels: **Dense**, **Medium**, **Low**, and **Bare**.
* **Synchronized Observation Marker:**
  * A vertical dashed line dynamically tracks the exact date chosen in the timeline slider across both plots.

---

## 4. Verification & Testing

1. **Compilation Check:**
   * Successfully verified via `python -m py_compile app.py` with zero syntax or import errors.
2. **Leftover Sweep:**
   * Automated grep verified that zero instances of `"field block"`, `"computer drew"`, `"leafletrange"`, or `"draw tool"` remain in the codebase.
3. **Execution & Web Server Check:**
   * Verified on `localhost:8501`. Streamlit responds with HTTP 200 and loads both satellite imagery layers, GeoJSON polygons, and Plotly charts without latency.
4. **Theme Verification:**
   * Verified in both Light Mode and Dark Mode; all metric cards, badges, dialog boxes, and legends maintain high contrast and full readability.

---

## 5. How to Launch and Demo

Run the application from the repository root:
```bash
conda activate hsi
streamlit run app.py
```
Open **`http://localhost:8501`** in any web browser.

* To demonstrate a clear harvest, click **Field 59** in the quick jump bar: point out how both the radar line and the greenness line plunge simultaneously in August.
* To demonstrate a stable crop, click **Field 1**: point out how the 18.6-hectare parcel maintained healthy greenness and standing biomass throughout the entire 5-month monitoring window.
* To view technical radar parameters, expand the **"🔍 Details for specialists"** drawer below the summary card.
