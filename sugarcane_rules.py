"""Field status rule for the Mahonda sugarcane pilot, shared by app.py and scripts/sugarcane/.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
The rule looks at each field's biggest drop in radar HV between two consecutive radar dates
over the season (field median inside a 20 m inner buffer; ascending and descending passes
averaged per date). Its false-alarm rate for whole fields has not been measured yet.
"""

SHARP_DB = -3.5     # radar drop (dB) that on its own means "Changed sharply"
CHANGED_DB = -1.5   # radar drop (dB) that means "Changed"
AGREE_DB = -3.0     # radar drop (dB) that also counts as sharp when greenness fell too
NDVI_FELL = -0.15   # NDVI drop between clear photos that counts as "greenness fell"

STATUSES = ("Changed sharply", "Changed", "No change")


def both_dropped(hv_drop_db, ndvi_drop):
    """Radar and greenness both fell: the cross-sensor 'real_drop'."""
    return hv_drop_db <= AGREE_DB and ndvi_drop <= NDVI_FELL


def field_status(hv_drop_db, real_drop):
    if real_drop or hv_drop_db <= SHARP_DB:
        return "Changed sharply"
    if hv_drop_db <= CHANGED_DB:
        return "Changed"
    return "No change"
