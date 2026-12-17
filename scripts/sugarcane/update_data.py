"""Bring the sugarcane dashboard data up to date in one go.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/update_data.py --dry   # list what is new; fetch nothing
    python scripts/sugarcane/update_data.py         # fetch new radar and photos, rebuild everything

Steps
  1. batch_read_nisar.py             new radar scenes from NASA (only the Mahonda window is read)
  2. fields_nisar_series.py          per-field radar series
  3. s2_field_ndvi.py                new Sentinel-2 photos from Earth Engine (per-field greenness)
  4. check_release_jump.py           stops here if the radar jumps where NASA's release changes
  5. compare_fields_ndvi_hv.py       biggest drops and field status
  6. build_fields_for_pilot_page.py  the files app.py reads
  7. threat watch (skip with --skip-alerts): bare_ground_patches.py (Sentinel-2 since 2019),
     radar_check_patches.py, scan_field_spots.py, field_edges.py, fire_scars.py,
     harvest_and_health.py, regrowth_gaps.py, then build_alerts.py, which compares the alerts with the previous
     run (new / growing / same) for the Alerts page
  8. reports (with --reports): pit_timeline.py (monthly growth of the biggest pits since 2019), evidence_pack.py and monthly_report.py write PDFs to
     data/processed/evidence/ and reports/, and send_report_email.py emails them if email is set up
It ends by listing the fields whose status changed. Nothing is committed or pushed: look at the
dashboard locally first (streamlit run app.py), then commit data/processed/dashboard/ and
data/processed/fields_ndvi_hv_comparison.csv (git add shows which dashboard files are tracked). Pushing feature/sugarcane-pilot updates the live app.
Needs the NASA Earthdata login in ~/.netrc and Earth Engine access for GEE_PROJECT_ID in config.py.
"""
import argparse
import os
import runpy
import warnings

import pandas as pd

import bare_ground_patches
import batch_read_nisar
import build_alerts
import build_fields_for_pilot_page
import check_release_jump
import compare_fields_ndvi_hv
import evidence_pack
import field_edges
import fields_nisar_series
import fire_scars
import harvest_and_health
import monthly_report
import pit_timeline
import send_report_email
import radar_check_patches
import regrowth_gaps
import s2_field_ndvi
from common import COMPARISON_CSV, ROOT
from sugarcane_rules import STATUSES, field_status


def status_table(path):
    if not path.exists():
        return None
    t = pd.read_csv(path)
    if "status" not in t:
        t["status"] = [field_status(d, r) for d, r in zip(t.hv_drop_db, t.real_drop)]
    return t.set_index("field_id")


def report_changes(before, after):
    counts = lambda t: t.status.value_counts().reindex(STATUSES, fill_value=0).to_dict()  # noqa: E731
    print("\nstatus now:", counts(after))
    if before is None:
        return
    print("status before:", counts(before))
    both = before.join(after, lsuffix="_before", how="inner")
    changed = both[both.status_before != both.status]
    if changed.empty:
        print("No field changed status.")
    for fid, r in changed.iterrows():
        print(f"  field {fid}: {r.status_before} -> {r.status} "
              f"(biggest radar drop {r.hv_drop_db:+.1f} dB, {r.hv_window})")
    moved = both[(both.status_before == both.status) & (both.hv_window_before != both.hv_window)]
    if len(moved):
        print(f"{len(moved)} other field(s) kept their status but their biggest drop moved:",
              ", ".join(str(i) for i in moved.index))


def threat_watch():
    print("\n== 7. threat watch")
    bare_ground_patches.main()
    radar_check_patches.main()
    here = os.getcwd()
    os.chdir(ROOT)                      # scan_field_spots.py uses paths relative to the repo root
    try:
        runpy.run_path(str(ROOT / "scripts/sugarcane/scan_field_spots.py"), run_name="__main__")
    finally:
        os.chdir(here)
    field_edges.main()
    fire_scars.main()
    harvest_and_health.main()
    regrowth_gaps.main()
    build_alerts.main()


def reports():
    print("\n== 8. reports")
    pit_timeline.main()
    evidence_pack.main()
    monthly_report.main()
    send_report_email.main()


def main(dry=False, ignore_jump=False, skip_alerts=False, with_reports=False):
    print("== 1. radar scenes")
    batch_read_nisar.main(run=not dry)
    if dry:
        print("\n== 3. photos")
        s2_field_ndvi.main(dry=True)
        return
    print("\n== 2. per-field radar series")
    fields_nisar_series.main()
    print("\n== 3. photos")
    s2_field_ndvi.main()
    print("\n== 4. release check")
    if check_release_jump.main() and not ignore_jump:
        raise SystemExit("Stopped before changing any field status: the radar may jump where NASA's "
                         "release changes. Look at the table above; re-run with --ignore-jump to go on anyway.")
    before = status_table(COMPARISON_CSV)
    print("\n== 5. comparison and status")
    compare_fields_ndvi_hv.main()
    print("\n== 6. dashboard files")
    build_fields_for_pilot_page.main()
    report_changes(before, status_table(COMPARISON_CSV))
    if not skip_alerts:
        threat_watch()
        if with_reports:
            reports()


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry", action="store_true", help="list what is new; fetch nothing")
    ap.add_argument("--ignore-jump", action="store_true", help="rebuild even if the release check flags a jump")
    ap.add_argument("--skip-alerts", action="store_true", help="leave out step 7 (the threat watch)")
    ap.add_argument("--reports", action="store_true", help="also make the PDFs and send the email (step 8)")
    a = ap.parse_args()
    main(a.dry, a.ignore_jump, a.skip_alerts, a.reports)
