import geopandas as gpd

gdf = gpd.read_file("data/aoi/mahonda_fields_manual.gpkg").to_crs(32737)
gdf["field_id"] = gdf.field_id.astype(int)
gdf["area_ha"] = gdf.area / 1e4
ids = gdf.field_id

print(len(gdf), "fields | ids", int(ids.min()), "to", int(ids.max()))
print("area ha: min %.1f median %.1f max %.1f" % (gdf.area_ha.min(), gdf.area_ha.median(), gdf.area_ha.max()))
print("missing field_id:", int(ids.isna().sum()))
print("duplicate field_id:", sorted(ids[ids.duplicated()].dropna().astype(int)))
print("gaps in ids:", sorted(set(range(int(ids.min()), int(ids.max()) + 1)) - set(ids.dropna().astype(int))))
print("invalid shapes:", sorted(ids[~gdf.is_valid].dropna().astype(int)))
print("small (<1.5 ha):", sorted(gdf.field_id[gdf.area_ha < 1.5].astype(int)))
print("large (>15 ha):", sorted(gdf.field_id[gdf.area_ha > 15].astype(int)))

found = False
sidx = gdf.sindex
for i, g in enumerate(gdf.geometry):
    for j in sidx.query(g, predicate="intersects"):
        if j > i:
            a = g.intersection(gdf.geometry.iloc[j]).area
            if a > 25:
                found = True
                print(f"overlap: {ids.iloc[i]} and {ids.iloc[j]}, {a:.0f} m2")
if not found:
    print("no overlaps above 25 m2")