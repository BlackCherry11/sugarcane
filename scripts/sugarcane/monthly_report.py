"""One-page monthly report for estate management, from the dashboard files.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/monthly_report.py

Reads data/processed/dashboard/ (alerts, harvest tracker, crop health, field outlines and radar
dates) and writes one A4 page: key numbers, the spots to check first, harvest progress, fields that
are not regrowing or have gaps, and a sketch map. It needs no internet. It also writes the short plain-text
summary that send_report_email.py puts in the email body.

Output: data/processed/reports/mahonda_report_<date>.pdf and mahonda_report_<date>.txt
"""
import json
import textwrap
from datetime import date

import numpy as np
import pandas as pd

from common import DASHBOARD_DIR, PROCESSED

OUT_DIR = PROCESSED / "reports"
KIND_COLOUR = {"Possible sand pit": "#dc2626", "New clearing since June": "#f97316", "Fire scar": "#7f1d1d",
               "Cut patch in field": "#a855f7", "Slow regrowth": "#0891b2", "Falling behind": "#65a30d", "Gaps in cane": "#ca8a04",
               "Field left bare": "#ca8a04", "Weak field edge": "#0ea5e9"}
SKIP = {"New building", "Radar-only clearing"}


def read(name):
    p = DASHBOARD_DIR / name
    return pd.read_csv(p) if p.exists() else None


def priority(alerts):
    a = alerts[~alerts.kind.isin(SKIP)].copy()
    a["o1"] = a.change.map({"new": 0, "growing": 0}).fillna(1)
    a["o2"] = a.confidence.map({"high": 0, "medium": 1, "low": 2, "info": 3})
    return a.sort_values(["o1", "o2", "area_ha"], ascending=[True, True, False])


def gappy(gaps):
    return gaps[gaps.check.fillna("") == "gappy"] if gaps is not None else pd.DataFrame()


def gaps_line(gaps):
    g = gappy(gaps)
    if not len(g):
        return "Gaps in the cane: none big enough to see this month."
    return ("Gaps in the cane: " + "; ".join(
        f"field {r.field_id} ({r.gap_ha:.1f} ha, {r.gap_share:.0%}"
        + (", radar agrees" if pd.notna(r.radar_gap_db) and r.radar_gap_db <= -2 else "") + ")"
        for r in g.itertuples()) + ". Dead stools, grazing, a wet or dry spot or a partial cut.")


def summary_text(alerts, tracker, health, gaps, made):
    a = alerts[~alerts.kind.isin(SKIP)]
    new = a[a.change == "new"]
    grow = a[a.change == "growing"]
    lines = [f"Mahonda estate satellite report, {made}", ""]
    if "first run" in set(a.change):
        lines.append(f"First run: {len(a)} spots on the list, {int((a.confidence == 'high').sum())} high priority.")
    else:
        lines.append(f"{len(new)} new spot(s) and {len(grow)} growing since last month "
                     f"({len(a)} on the list, {int((a.confidence == 'high').sum())} high priority).")
    for r in pd.concat([grow, new]).head(10).itertuples():
        lines.append(f"  - {r.alert_id} {r.kind} ({r.confidence}), {r.area_ha if pd.notna(r.area_ha) else '?'} ha, "
                     f"{r.lat:.5f}, {r.lon:.5f}" + (" - GROWING" if r.change == "growing" else " - NEW"))
    if tracker is not None:
        cut = tracker[tracker.status.str.startswith("Cut")]
        recent = cut[pd.to_datetime(cut.cut_to) >= pd.Timestamp(made) - pd.Timedelta(days=35)]
        lines += ["", f"Harvest: {len(cut)} fields cut this season ({cut.area_ha.sum():.0f} ha); "
                      f"{len(recent)} in the last 5 weeks" + (f" (fields {', '.join(map(str, recent.field_id))})"
                                                              if len(recent) else "") + "."]
    if health is not None:
        h = health[health.check.fillna("") != ""]
        if len(h):
            lines.append("Fields to look at: " + "; ".join(f"field {r.field_id} ({r.check})" for r in h.itertuples()) + ".")
    if gaps is not None:
        lines.append(gaps_line(gaps))
    lines += ["", "None of this has been checked on the ground. Open the dashboard's Alerts page for the map "
                  "and to log what scouts find."]
    return "\n".join(lines)


def draw(alerts, tracker, health, gaps, gj, made, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = priority(alerts)
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.96, "Mahonda estate: monthly satellite report", fontsize=18, weight="bold")
    fig.text(0.06, 0.94, f"Prepared {made} from Sentinel-2 photos and NISAR radar. Satellite estimates, "
             "not checked on the ground.", fontsize=8.5)

    # Key numbers
    cut = tracker[tracker.status.str.startswith("Cut")] if tracker is not None else pd.DataFrame()
    recent = cut[pd.to_datetime(cut.cut_to) >= pd.Timestamp(made) - pd.Timedelta(days=35)] if len(cut) else cut
    regrow = health[health.check == "slow regrowth"] if health is not None else pd.DataFrame()
    first = "first run" in set(a.change)
    tiles = [("High-priority spots", int((a.confidence == "high").sum())),
             ("New since last month", "first run" if first else int((a.change == "new").sum())),
             ("Growing", "–" if first else int((a.change == "growing").sum())),
             ("Fields cut this season", f"{len(cut)} ({cut.area_ha.sum():.0f} ha)" if len(cut) else "–"),
             ("Cut in last 5 weeks", len(recent)),
             ("Not regrowing / gappy", f"{len(regrow)} / {len(gappy(gaps))}")]
    for i, (k, v) in enumerate(tiles):
        x, y = 0.06 + (i % 3) * 0.3, 0.885 - (i // 3) * 0.055
        fig.text(x, y, str(v), fontsize=15, weight="bold")
        fig.text(x, y - 0.015, k, fontsize=8, color="#555")

    # Map sketch
    ax = fig.add_axes([0.06, 0.40, 0.46, 0.36])
    for f in gj["features"]:
        polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        for p in polys:
            xy = np.array(p[0])
            ax.fill(xy[:, 0], xy[:, 1], color="#dcfce7", ec="#16a34a", lw=0.4)
    top = a.head(12)
    for kind, g in a[a.confidence.isin(["high", "medium"])].groupby("kind"):
        ax.scatter(g.lon, g.lat, s=14, color=KIND_COLOUR.get(kind, "#666"), label=kind, zorder=3, ec="white", lw=0.3)
    for r in top.itertuples():
        ax.annotate(r.alert_id, (r.lon, r.lat), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    ax.set_aspect(1 / np.cos(np.radians(-6))), ax.set_xticks([]), ax.set_yticks([])
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set_title("Spots to check (high and medium priority); green: estate fields", fontsize=8.5)

    # Priority list
    lines = ["CHECK FIRST", f"{'Site':<4} {'Kind':<22} {'Sure':<6} {'Where':<17} {'Size':>8}  Change"]
    for r in top.itertuples():
        size = f"{r.area_ha:.2f} ha" if pd.notna(r.area_ha) else "   -   "
        where = f"field {int(r.field_id)}" if r.field_id else f"{r.lat:.4f},{r.lon:.4f}"
        lines.append(f"{r.alert_id} {r.kind[:22]:<22} {r.confidence:<6} {where:<17} {size:>8}  {r.change}")
    fig.text(0.06, 0.37, "\n".join(lines), family="monospace", fontsize=7, va="top")

    # Harvest and health
    txt = []
    if len(cut):
        per = cut.assign(m=pd.to_datetime(cut.cut_to).dt.strftime("%b")).groupby("m", sort=False).size()
        order = pd.to_datetime(cut.cut_to).dt.to_period("M").sort_values().dt.strftime("%b").unique()
        txt.append("Harvest this season (fields cut per month): " + ", ".join(f"{m} {per[m]}" for m in order) + ".")
    if len(regrow):
        txt.append("Not regrowing after the cut: " + "; ".join(
            f"field {r.field_id} (NDVI {r.ndvi_now:.2f} vs {r.estate_median_now:.2f})" for r in regrow.itertuples())
            + ". Possible grazing on the young cane, replanting or a failed ratoon.")
    behind = health[health.check == "falling behind"] if health is not None else pd.DataFrame()
    txt.append("Standing fields falling behind: " + (", ".join(f"field {f}" for f in behind.field_id) if len(behind)
                                                    else "none this month") + ".")
    if gaps is not None:
        txt.append(gaps_line(gaps))
    fig.text(0.06, 0.14, "\n".join(textwrap.fill(t, 120) for t in txt), fontsize=7.5, va="top")
    fig.text(0.06, 0.035, "Sources: Copernicus Sentinel-2 (ESA) via Google Earth Engine; NISAR L-band (NASA/ISRO) via "
             "the Alaska Satellite Facility. Each spot is a reason to look, not proof of wrongdoing.",
             fontsize=6.5, color="#555")
    fig.savefig(out)
    plt.close(fig)


def main(made=None):
    made = made or date.today().isoformat()
    alerts = read("mahonda_alerts.csv")
    if alerts is None:
        raise SystemExit("no alerts file: run build_alerts.py first")
    tracker, health = read("mahonda_harvest_tracker.csv"), read("mahonda_crop_health.csv")
    gaps = read("mahonda_regrowth_gaps.csv")
    gj = json.loads((DASHBOARD_DIR / "mahonda_blocks_fields.geojson").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / f"mahonda_report_{made}.pdf"
    draw(alerts, tracker, health, gaps, gj, made, pdf)
    txt = OUT_DIR / f"mahonda_report_{made}.txt"
    txt.write_text(summary_text(alerts, tracker, health, gaps, made))
    print("written", pdf, "and", txt.name)
    print(txt.read_text())
    return pdf, txt


if __name__ == "__main__":
    main()
