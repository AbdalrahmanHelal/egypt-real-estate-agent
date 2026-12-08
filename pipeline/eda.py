"""
Step 2 — Exploratory data analysis
==================================
Eight charts describing the market: prices by area, unit type and developer,
installment terms, size vs price, and correlations.

Input : data/features.csv
Output: outputs/eda/
Run   : python pipeline/eda.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

ROOT   = Path(__file__).resolve().parent.parent
INPUT  = ROOT / "data" / "features.csv"
OUTDIR = ROOT / "outputs" / "eda"
OUTDIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "figure.facecolor": "white"})

df = pd.read_csv(INPUT)
res = df[df["is_residential"].astype(bool) & ~df["price_outlier"].astype(bool)].copy()

def save(fig, name):
    fig.savefig(OUTDIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ saved {name}")

fmt_egp = mticker.FuncFormatter(lambda x, _: f"{x/1_000_000:.1f}M")
fmt_k   = mticker.FuncFormatter(lambda x, _: f"{x/1_000:.0f}K")

# ── 1. Price Distribution by Area ─────────────────────────────────────────────
print("1. Price distribution by area...")
top_areas = res["area"].value_counts().head(12).index
data1 = res[res["area"].isin(top_areas)]
order1 = data1.groupby("area")["full_price_egp"].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(data=data1, x="area", y="full_price_egp", order=order1, ax=ax,
            flierprops=dict(marker=".", markersize=3))
ax.set_title("Price Distribution by Area (Top 12 Areas)", fontsize=14, fontweight="bold")
ax.set_xlabel("Area")
ax.set_ylabel("Full Price (EGP)")
ax.yaxis.set_major_formatter(fmt_egp)
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
save(fig, "01_price_by_area.png")

# ── 2. Price/m² by Unit Type ──────────────────────────────────────────────────
print("2. Price/m2 by unit type...")
order2 = res.groupby("unit_type")["price_per_m2"].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(12, 5))
sns.barplot(data=res, x="unit_type", y="price_per_m2", order=order2,
            estimator=np.median, errorbar=None, ax=ax, palette="Blues_d")
ax.set_title("Median Price per m² by Unit Type", fontsize=14, fontweight="bold")
ax.set_xlabel("Unit Type")
ax.set_ylabel("Price / m² (EGP)")
ax.yaxis.set_major_formatter(fmt_k)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
            f"{bar.get_height()/1000:.0f}K", ha="center", va="bottom", fontsize=7)
save(fig, "02_price_m2_by_unit_type.png")

# ── 3. Developer Ranking by Avg Price/m² ──────────────────────────────────────
print("3. Developer ranking...")
dev = (res[res["developer"].map(res["developer"].value_counts()) >= 15]
       .groupby("developer")["price_per_m2"]
       .median()
       .sort_values(ascending=False)
       .head(20))

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(dev.index[::-1], dev.values[::-1], color=sns.color_palette("Blues_d", len(dev)))
ax.set_title("Top 20 Developers — Median Price per m²\n(min 15 listings)", fontsize=13, fontweight="bold")
ax.set_xlabel("Median Price / m² (EGP)")
ax.xaxis.set_major_formatter(fmt_k)
for bar, val in zip(bars, dev.values[::-1]):
    ax.text(val + 500, bar.get_y() + bar.get_height()/2,
            f"{val/1000:.0f}K", va="center", fontsize=8)
save(fig, "03_developer_ranking.png")

# ── 4. Installment Years Distribution ─────────────────────────────────────────
print("4. Installment years distribution...")
inst = df["installment_years"].dropna()

fig, ax = plt.subplots(figsize=(10, 5))
counts = inst.value_counts().sort_index()
ax.bar(counts.index.astype(int), counts.values,
       color=sns.color_palette("muted")[0], edgecolor="white")
ax.set_title("Installment Plan Duration Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Years")
ax.set_ylabel("Number of Units")
for x, y in zip(counts.index, counts.values):
    ax.text(x, y + 10, str(y), ha="center", fontsize=8)
save(fig, "04_installment_years.png")

# ── 5. Area m² vs Price Scatter ───────────────────────────────────────────────
print("5. Area vs price scatter...")
scatter_data = res[res["area_m2"] < 600].copy()
top5 = scatter_data["unit_type"].value_counts().head(5).index
scatter_data = scatter_data[scatter_data["unit_type"].isin(top5)]

fig, ax = plt.subplots(figsize=(12, 6))
palette = sns.color_palette("tab10", len(top5))
for i, utype in enumerate(top5):
    sub = scatter_data[scatter_data["unit_type"] == utype]
    ax.scatter(sub["area_m2"], sub["full_price_egp"], label=utype,
               alpha=0.45, s=18, color=palette[i])
ax.set_title("Unit Size (m²) vs Full Price — by Unit Type", fontsize=14, fontweight="bold")
ax.set_xlabel("Area (m²)")
ax.set_ylabel("Full Price (EGP)")
ax.yaxis.set_major_formatter(fmt_egp)
ax.legend(title="Unit Type", fontsize=8)
save(fig, "05_area_vs_price_scatter.png")

# ── 6. Beds vs Avg Price ──────────────────────────────────────────────────────
print("6. Beds vs avg price...")
beds_data = res[res["beds"].between(1, 6)]
beds_stats = beds_data.groupby("beds")["full_price_egp"].median().reset_index()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(beds_stats["beds"], beds_stats["full_price_egp"],
        marker="o", linewidth=2.5, markersize=8, color=sns.color_palette("muted")[2])
ax.fill_between(beds_stats["beds"], beds_stats["full_price_egp"], alpha=0.15,
                color=sns.color_palette("muted")[2])
ax.set_title("Median Price vs Number of Bedrooms", fontsize=14, fontweight="bold")
ax.set_xlabel("Bedrooms")
ax.set_ylabel("Median Full Price (EGP)")
ax.yaxis.set_major_formatter(fmt_egp)
ax.set_xticks(beds_stats["beds"])
for _, row in beds_stats.iterrows():
    ax.text(row["beds"], row["full_price_egp"] + 300_000,
            f"{row['full_price_egp']/1_000_000:.1f}M", ha="center", fontsize=9)
save(fig, "06_beds_vs_price.png")

# ── 7. Residential vs Commercial Split ────────────────────────────────────────
print("7. Residential vs commercial...")
type_counts = df["unit_type"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie
res_com = df["is_residential"].value_counts()
axes[0].pie(res_com.values, labels=["Residential", "Commercial"],
            autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"],
            startangle=90, textprops={"fontsize": 11})
axes[0].set_title("Residential vs Commercial Split", fontsize=13, fontweight="bold")

# Bar all unit types
colors = ["#4C72B0" if t in ["Apartment","Villa","Duplex","Townhouse","Twinhouse",
                              "Penthouse","Studio","Loft","Chalet","Cabin","Family House"]
          else "#DD8452" for t in type_counts.index]
axes[1].bar(type_counts.index, type_counts.values, color=colors)
axes[1].set_title("Unit Count by Type", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Unit Type")
axes[1].set_ylabel("Count")
axes[1].set_xticklabels(type_counts.index, rotation=40, ha="right", fontsize=8)
for i, (label, val) in enumerate(zip(type_counts.index, type_counts.values)):
    axes[1].text(i, val + 15, str(val), ha="center", fontsize=7)

save(fig, "07_residential_commercial_split.png")

# ── 8. Correlation Matrix ─────────────────────────────────────────────────────
print("8. Correlation matrix...")
num_cols = ["area_m2", "beds", "baths", "full_price_egp",
            "price_per_m2", "installment_years", "monthly_installment_egp"]
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, linewidths=0.5, annot_kws={"size": 9})
ax.set_title("Correlation Matrix — Numeric Features", fontsize=14, fontweight="bold")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
save(fig, "08_correlation_matrix.png")

# ── Summary Stats CSV ─────────────────────────────────────────────────────────
print("Saving summary stats...")
summary = res.groupby(["area", "unit_type"]).agg(
    count=("full_price_egp", "count"),
    median_price=("full_price_egp", "median"),
    median_price_m2=("price_per_m2", "median"),
    median_area_m2=("area_m2", "median"),
    median_monthly_installment=("monthly_installment_egp", "median"),
).round(0).reset_index()
summary.to_csv(OUTDIR / "summary_stats.csv", index=False)
print("  ✅ saved summary_stats.csv")

print(f"\n🎉 EDA complete! All files saved to {OUTDIR}")