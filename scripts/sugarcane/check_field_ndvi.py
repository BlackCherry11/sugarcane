import pandas as pd

df = pd.read_csv("data/processed/s2_field_ndvi.csv", parse_dates=["date"])
print("rows:", len(df), "| dates:", df.date.nunique())
print("empty ndvi:", int(df.ndvi.isna().sum()), "| empty valid_frac:", int(df.valid_frac.isna().sum()))
print(df[["ndvi", "valid_frac"]].describe().round(2).to_string())

ok = df[df.valid_frac >= 0.8]
n = ok.groupby("field_id").size()
print("rows with valid_frac >= 0.8:", len(ok))
print("clear dates per field: min", n.min(), "median", int(n.median()), "max", n.max())
print("fields with < 5 clear dates:", sorted(set(df.field_id) - set(n[n >= 5].index)))