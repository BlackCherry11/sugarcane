import numpy as np, pandas as pd, matplotlib.pyplot as plt

df = pd.read_csv("data/processed/fields_nisar_series.csv", parse_dates=["date"])
fig, axes = plt.subplots(1, 2, figsize=(14, 14), sharey=True)

order = None
for ax, p in zip(axes, ["A", "D"]):
    t = df[df["pass"] == p].pivot(index="field_id", columns="date", values="hv_db")
    rel = t.sub(t.median(axis=1), axis=0)
    if order is None:
        order = rel.iloc[:, :3].mean(axis=1).sub(rel.iloc[:, -3:].mean(axis=1)).sort_values(ascending=False).index
    rel = rel.loc[order]
    im = ax.imshow(rel.values, cmap="RdBu", vmin=-5, vmax=5, aspect="auto")
    ax.set_xticks(range(rel.shape[1]))
    ax.set_xticklabels([d.strftime("%d %b") for d in rel.columns], rotation=90)
    ax.set_yticks(range(len(rel)))
    ax.set_yticklabels(rel.index, fontsize=6)
    ax.set_title("Ascending" if p == "A" else "Descending")
fig.colorbar(im, ax=axes, label="HV minus field's own median (dB)", shrink=0.4)
plt.savefig("data/processed/previews/fields_hv_heatmap.png", dpi=150, bbox_inches="tight")
print("saved; field order (top to bottom, early drop first):", list(order[:12]))