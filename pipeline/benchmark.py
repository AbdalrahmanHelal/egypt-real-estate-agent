# -*- coding: utf-8 -*-
"""
Step 3 — Competitive benchmarking for one developer
===================================================
Compares a target developer against every competitor on:
  1. Price/m2 in the areas it is active in
  2. Unit-type mix
  3. Installment terms
  4. Market positioning (developer tier, competitive index, price segment)

Input  : data/features.csv
Output : outputs/benchmark/<developer-slug>/  (7 charts + benchmark_summary.csv)

Run    : python pipeline/benchmark.py                          # uses TARGET_DEVELOPER
         python pipeline/benchmark.py --developer "Obelisk Homes"
"""

import argparse
import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--developer", default=os.getenv("TARGET_DEVELOPER", "Rosetta Coast Group"))
ap.add_argument("--input", type=Path, default=ROOT / "data" / "features.csv")
args = ap.parse_args()

TARGET = args.developer
OUTDIR = ROOT / "outputs" / "benchmark" / re.sub(r"[^a-z0-9]+", "-", TARGET.lower()).strip("-")
OUTDIR.mkdir(parents=True, exist_ok=True)

TGT_COLOR  = "#E63946"   # vivid red  — target developer
MKT_COLOR  = "#457B9D"   # steel blue — market / competitors
ACCENT     = "#F4A261"   # amber      — accent bars / highlights

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8F9FA",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})

fmt_k   = mticker.FuncFormatter(lambda x, _: f"{x/1_000:.0f}K")
fmt_egp = mticker.FuncFormatter(lambda x, _: f"{x/1_000_000:.1f}M")

def save(fig, name):
    fig.savefig(OUTDIR / name, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK]  {name}")

# ── Load data ─────────────────────────────────────────────────────────────────
print(f"Loading {args.input} ...")
df = pd.read_csv(args.input, low_memory=False)
print(f"   {len(df):,} total rows | {df['developer'].nunique()} developers")

# Residential only, no extreme outliers
df = df[df["is_residential"].astype(bool) & ~df["price_outlier"].astype(bool)]

is_target = df["developer"].str.lower().str.contains(TARGET.lower(), na=False, regex=False)
if not is_target.any():
    raise SystemExit(f"No listings found for '{TARGET}'. Pick one of: {sorted(df['developer'].unique())}")
TARGET = df.loc[is_target, "developer"].mode()[0]   # canonical name for chart labels
df["is_target"] = is_target

tgt = df[df["is_target"]].copy()
cmp = df[~df["is_target"]].copy()

print(f"   {TARGET} : {len(tgt):,} units")
print(f"   Competitors : {len(cmp):,} units")
print()

# Areas where the target operates (min 3 units)
tgt_areas = tgt[tgt["area"].notna()]["area"].value_counts()
tgt_areas = tgt_areas[tgt_areas >= 3].index.tolist()
print(f"   {TARGET} areas (>=3 units): {tgt_areas}")

df_shared  = df[df["area"].isin(tgt_areas)].copy()
tgt_shared = df_shared[df_shared["is_target"]]
cmp_shared = df_shared[~df_shared["is_target"]]

# ── Helper: Top competitors by listing count in target areas ─────────────────────
top_competitors = (
    cmp_shared["developer"]
    .value_counts()
    .head(10)
    .index.tolist()
)

# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Price/m² in Shared Areas
# ══════════════════════════════════════════════════════════════════════════════
print("\n1. Price/m2 comparison in shared areas ...")

area_bench = []
for area in tgt_areas:
    sub = df_shared[df_shared["area"] == area]
    tgt_med  = sub[sub["is_target"]]["price_per_m2"].median()
    mkt_med = sub[~sub["is_target"]]["price_per_m2"].median()
    if pd.notna(tgt_med) and pd.notna(mkt_med):
        area_bench.append({
            "area": area,
            "TGT_price_m2":  tgt_med,
            "mkt_price_m2": mkt_med,
            "premium_pct":  round((tgt_med / mkt_med - 1) * 100, 1),
        })

bench_df = pd.DataFrame(area_bench).sort_values("premium_pct", ascending=False)

if len(bench_df) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"{TARGET} vs Market — Price / m² by Area", fontsize=15, fontweight="bold", y=1.01)

    # Left: grouped bar
    ax = axes[0]
    x = np.arange(len(bench_df))
    width = 0.35
    bars_mi  = ax.bar(x - width/2, bench_df["TGT_price_m2"],  width, label=TARGET, color=TGT_COLOR,  alpha=0.9)
    bars_mkt = ax.bar(x + width/2, bench_df["mkt_price_m2"], width, label="Market Median", color=MKT_COLOR, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("-", "\n") for a in bench_df["area"]], fontsize=8)
    ax.yaxis.set_major_formatter(fmt_k)
    ax.set_ylabel("Price / m² (EGP)")
    ax.set_title("Absolute Price / m²", fontweight="bold")
    ax.legend()
    for bar in bars_mi:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"{bar.get_height()/1000:.0f}K", ha="center", va="bottom", fontsize=7, color=TGT_COLOR, fontweight="bold")
    for bar in bars_mkt:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"{bar.get_height()/1000:.0f}K", ha="center", va="bottom", fontsize=7, color=MKT_COLOR)

    # Right: premium % lollipop
    ax2 = axes[1]
    colors_pct = [TGT_COLOR if v > 0 else MKT_COLOR for v in bench_df["premium_pct"]]
    ax2.hlines(bench_df["area"], 0, bench_df["premium_pct"], color="grey", linewidth=1.5, alpha=0.6)
    ax2.scatter(bench_df["premium_pct"], bench_df["area"], color=colors_pct, s=100, zorder=5)
    ax2.axvline(0, color="black", linewidth=1)
    for _, row in bench_df.iterrows():
        offset = 0.8 if row["premium_pct"] >= 0 else -0.8
        ax2.text(row["premium_pct"] + offset, row["area"],
                 f"{row['premium_pct']:+.1f}%", va="center", fontsize=8,
                 color=TGT_COLOR if row["premium_pct"] > 0 else MKT_COLOR, fontweight="bold")
    ax2.set_xlabel("Price Premium vs Market (%)")
    ax2.set_title(f"{TARGET} Premium / Discount vs Market", fontweight="bold")

    plt.tight_layout()
    save(fig, "01_price_m2_vs_market_by_area.png")
else:
    print("  [!] Not enough data for area price comparison, skipping.")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Unit-Type Mix
# ══════════════════════════════════════════════════════════════════════════════
print("2. Unit-type mix ...")

tgt_mix  = tgt["unit_type"].value_counts(normalize=True).mul(100).round(1)
mkt_mix = cmp["unit_type"].value_counts(normalize=True).mul(100).round(1)

all_types = sorted(set(tgt_mix.index) | set(mkt_mix.index))
tgt_vals   = [tgt_mix.get(t, 0)  for t in all_types]
mkt_vals  = [mkt_mix.get(t, 0) for t in all_types]

# Keep only types that matter (>0.5% in either)
mask = [(m + k) > 0.5 for m, k in zip(tgt_vals, mkt_vals)]
all_types = [t for t, m in zip(all_types, mask) if m]
tgt_vals   = [v for v, m in zip(tgt_vals, mask) if m]
mkt_vals  = [v for v, m in zip(mkt_vals, mask) if m]

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(all_types))
w = 0.38
b1 = ax.bar(x - w/2, tgt_vals,  w, label=TARGET, color=TGT_COLOR, alpha=0.88)
b2 = ax.bar(x + w/2, mkt_vals, w, label="Market",      color=MKT_COLOR, alpha=0.88)
ax.set_xticks(x)
ax.set_xticklabels(all_types, rotation=35, ha="right", fontsize=9)
ax.set_ylabel("Share of Listings (%)")
ax.set_title(f"Unit-Type Mix — {TARGET} vs Market", fontsize=14, fontweight="bold")
ax.legend()
for bar in b1:
    if bar.get_height() > 0.5:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}%", ha="center", fontsize=7, color=TGT_COLOR, fontweight="bold")
for bar in b2:
    if bar.get_height() > 0.5:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}%", ha="center", fontsize=7, color=MKT_COLOR)
save(fig, "02_unit_type_mix.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Installment Terms
# ══════════════════════════════════════════════════════════════════════════════
print("3. Installment terms ...")

tgt_inst  = tgt["installment_years"].dropna()
cmp_inst = cmp["installment_years"].dropna()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f"Installment Terms — {TARGET} vs Market", fontsize=14, fontweight="bold")

# 3a — Distribution of installment years (KDE)
ax = axes[0]
if len(tgt_inst) > 1:
    tgt_inst.plot.kde(ax=ax, color=TGT_COLOR, linewidth=2.5, label=TARGET)
if len(cmp_inst) > 1:
    cmp_inst.plot.kde(ax=ax, color=MKT_COLOR, linewidth=2.5, label="Market", linestyle="--")
ax.set_xlabel("Installment Years")
ax.set_title("Years Distribution (KDE)", fontweight="bold")
ax.legend()

# 3b — Median installment years grouped bar per unit type
ax = axes[1]
common_types = list(
    set(tgt[tgt["installment_years"].notna()]["unit_type"].unique()) &
    set(cmp[cmp["installment_years"].notna()]["unit_type"].unique())
)
# pick top-5 by target count
ct = tgt["unit_type"].value_counts()
common_types = [t for t in ct.index if t in common_types][:6]

if common_types:
    tgt_yr  = [tgt[tgt["unit_type"] == t]["installment_years"].median() for t in common_types]
    mkt_yr = [cmp[cmp["unit_type"] == t]["installment_years"].median() for t in common_types]
    x3 = np.arange(len(common_types))
    ax.bar(x3 - 0.2, tgt_yr,  0.38, label=TARGET, color=TGT_COLOR,  alpha=0.88)
    ax.bar(x3 + 0.2, mkt_yr, 0.38, label="Market",      color=MKT_COLOR, alpha=0.88)
    ax.set_xticks(x3)
    ax.set_xticklabels(common_types, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Median Years")
    ax.set_title("Median Installment Years by Unit Type", fontweight="bold")
    ax.legend(fontsize=8)

# 3c — Burden ratio comparison: target vs market
ax = axes[2]
if "installment_burden_ratio" in df.columns:
    tgt_burden  = tgt["installment_burden_ratio"].dropna()
    mkt_burden = cmp["installment_burden_ratio"].dropna()
    data_box = [tgt_burden.values, mkt_burden.values]
    bp = ax.boxplot(data_box, tick_labels=[TARGET, "Market"],
                    patch_artist=True, widths=0.45,
                    medianprops=dict(color="white", linewidth=2))
    bp["boxes"][0].set_facecolor(TGT_COLOR)
    bp["boxes"][1].set_facecolor(MKT_COLOR)
    for box in bp["boxes"]:
        box.set_alpha(0.85)
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--", label="Burden = 1.0 (no extra cost)")
    ax.set_ylabel("Installment Burden Ratio")
    ax.set_title("Installment Burden Ratio\n(>1 = extra cost / interest)", fontweight="bold")
    ax.legend(fontsize=8)
else:
    ax.text(0.5, 0.5, "No burden ratio data", ha="center", va="center", transform=ax.transAxes)

plt.tight_layout()
save(fig, "03_installment_terms.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Market Positioning: Price Segment Distribution
# ══════════════════════════════════════════════════════════════════════════════
print("4. Market positioning - price segment ...")

if "price_segment" in df.columns:
    seg_order = ["Budget", "Mid", "Premium", "Luxury"]
    seg_colors = {"Budget": "#2A9D8F", "Mid": "#457B9D", "Premium": ACCENT, "Luxury": TGT_COLOR}

    tgt_seg  = tgt["price_segment"].value_counts(normalize=True).mul(100).reindex(seg_order, fill_value=0)
    mkt_seg = cmp["price_segment"].value_counts(normalize=True).mul(100).reindex(seg_order, fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(seg_order))
    ax.bar(x - 0.2, tgt_seg.values,  0.38, label=TARGET, color=TGT_COLOR, alpha=0.88)
    ax.bar(x + 0.2, mkt_seg.values, 0.38, label="Market",      color=MKT_COLOR, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(seg_order, fontsize=11)
    ax.set_ylabel("Share of Units (%)")
    ax.set_title(f"Price Segment Distribution — {TARGET} vs Market",
                 fontsize=14, fontweight="bold")
    ax.legend()
    for i, (m, k) in enumerate(zip(tgt_seg.values, mkt_seg.values)):
        if m > 0.5:
            ax.text(i - 0.2, m + 0.5, f"{m:.1f}%", ha="center", fontsize=9, color=TGT_COLOR, fontweight="bold")
        if k > 0.5:
            ax.text(i + 0.2, k + 0.5, f"{k:.1f}%", ha="center", fontsize=9, color=MKT_COLOR)
    save(fig, "04_price_segment_positioning.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Competitive Index: target vs top competitors (shared areas)
# ══════════════════════════════════════════════════════════════════════════════
print("5. Competitive index per developer in shared areas ...")

if "competitive_index" in df_shared.columns and len(top_competitors) > 0:
    devs_to_show = [TARGET] + top_competitors[:8]

    ci_data = []
    for dev in devs_to_show:
        if dev == TARGET:
            sub = tgt_shared
        else:
            mask_dev = df_shared["developer"].str.lower() == dev.lower()
            sub = df_shared[mask_dev]
        if len(sub) >= 3:
            ci_data.append({
                "developer": dev,
                "median_ci": sub["competitive_index"].median(),
                "n": len(sub),
            })

    ci_df = pd.DataFrame(ci_data).sort_values("median_ci", ascending=True)

    if len(ci_df) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = [TGT_COLOR if d == TARGET else MKT_COLOR for d in ci_df["developer"]]
        bars = ax.barh(ci_df["developer"], ci_df["median_ci"], color=colors, alpha=0.88)
        ax.axvline(1.0, color="black", linewidth=1.5, linestyle="--", label="Market median (1.0)")
        ax.set_xlabel("Competitive Index (price/m² vs area+type median)")
        ax.set_title(f"Competitive Index — {TARGET} vs Competitors\n(>1.0 = above-market pricing)",
                     fontsize=13, fontweight="bold")
        ax.legend()
        for bar, row in zip(bars, ci_df.itertuples()):
            label = f"{row.median_ci:.2f}  (n={row.n})"
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    label, va="center", fontsize=8,
                    color=TGT_COLOR if row.developer == TARGET else "#333")
        save(fig, "05_competitive_index.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — Radar / Spider Chart: Holistic Positioning
# ══════════════════════════════════════════════════════════════════════════════
print("6. Radar chart - holistic positioning ...")

def radar_values(subset, full):
    """Compute 0-1 scaled radar metrics vs full dataset."""
    def pct_rank(val, series):
        """Percentile rank of val within series."""
        series = series.dropna()
        if len(series) == 0 or pd.isna(val): return 0.5
        return float((series <= val).mean())

    tgt_pm2  = subset["price_per_m2"].median()
    tgt_inst = subset["installment_years"].median()
    tgt_area = subset["area_m2"].median()
    tgt_ci   = subset["competitive_index"].median() if "competitive_index" in subset.columns else np.nan
    tgt_lux  = (subset["price_segment"] == "Luxury").mean() * 100 if "price_segment" in subset.columns else 0

    return {
        "Price/m²\n(high=expensive)":   pct_rank(tgt_pm2,  full["price_per_m2"]),
        "Installment\nYears":            pct_rank(tgt_inst, full["installment_years"]),
        "Unit Size\n(m²)":               pct_rank(tgt_area, full["area_m2"]),
        "Competitive\nIndex":            pct_rank(tgt_ci,   full["competitive_index"]) if "competitive_index" in full.columns else 0.5,
        "Luxury Mix\n(% luxury units)":  tgt_lux / 100,
    }

tgt_radar  = radar_values(tgt, df)
mkt_radar = radar_values(cmp, df)

labels = list(tgt_radar.keys())
N = len(labels)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

tgt_vals_r  = list(tgt_radar.values()) + [list(tgt_radar.values())[0]]
mkt_vals_r = list(mkt_radar.values()) + [list(mkt_radar.values())[0]]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.set_facecolor("#F8F9FA")

ax.plot(angles, tgt_vals_r,  color=TGT_COLOR,  linewidth=2.5, label=TARGET)
ax.fill(angles, tgt_vals_r,  color=TGT_COLOR,  alpha=0.18)
ax.plot(angles, mkt_vals_r, color=MKT_COLOR, linewidth=2.5, linestyle="--", label="Market Average")
ax.fill(angles, mkt_vals_r, color=MKT_COLOR, alpha=0.10)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=9)
ax.set_yticks([0.25, 0.5, 0.75])
ax.set_yticklabels(["25th", "50th", "75th"], fontsize=7, color="grey")
ax.set_title(f"{TARGET} — Holistic Market Positioning\n(vs full market percentiles)",
             fontsize=13, fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
save(fig, "06_radar_positioning.png")

# ══════════════════════════════════════════════════════════════════════════════
# CHART 7 — Price/m² by Unit Type: Target vs Market Side-by-Side
# ══════════════════════════════════════════════════════════════════════════════
print("7. Price/m2 by unit type ...")

common_ut = list(
    set(tgt["unit_type"].unique()) &
    set(cmp["unit_type"].unique())
)
# Sort by target median
ut_order = (tgt[tgt["unit_type"].isin(common_ut)]
            .groupby("unit_type")["price_per_m2"].median()
            .sort_values(ascending=False).index.tolist())

tgt_ut  = [tgt[tgt["unit_type"] == t]["price_per_m2"].median()  for t in ut_order]
mkt_ut = [cmp[cmp["unit_type"] == t]["price_per_m2"].median() for t in ut_order]

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(ut_order))
ax.bar(x - 0.2, tgt_ut,  0.38, label=TARGET, color=TGT_COLOR, alpha=0.88)
ax.bar(x + 0.2, mkt_ut, 0.38, label="Market",      color=MKT_COLOR, alpha=0.88)
ax.set_xticks(x)
ax.set_xticklabels(ut_order, rotation=30, ha="right", fontsize=9)
ax.yaxis.set_major_formatter(fmt_k)
ax.set_ylabel("Median Price / m² (EGP)")
ax.set_title(f"Price / m² by Unit Type — {TARGET} vs Market",
             fontsize=14, fontweight="bold")
ax.legend()
save(fig, "07_price_m2_by_unit_type.png")

# ══════════════════════════════════════════════════════════════════════════════
# TABLE — Benchmark Summary CSV
# ══════════════════════════════════════════════════════════════════════════════
print("8. Benchmark summary CSV ...")

rows = []
for area in tgt_areas:
    for utype in tgt[tgt["area"] == area]["unit_type"].unique():
        tgt_sub  = tgt[(tgt["area"] == area) & (tgt["unit_type"] == utype)]
        mkt_sub = cmp[(cmp["area"] == area) & (cmp["unit_type"] == utype)]
        if len(tgt_sub) == 0 or len(mkt_sub) == 0:
            continue
        rows.append({
            "area": area,
            "unit_type": utype,
            "TGT_count": len(tgt_sub),
            "TGT_median_price_m2": round(tgt_sub["price_per_m2"].median(), 0),
            "MKT_median_price_m2": round(mkt_sub["price_per_m2"].median(), 0),
            "premium_pct": round((tgt_sub["price_per_m2"].median() / mkt_sub["price_per_m2"].median() - 1) * 100, 1),
            "TGT_median_price": round(tgt_sub["full_price_egp"].median(), 0),
            "MKT_median_price": round(mkt_sub["full_price_egp"].median(), 0),
            "TGT_median_inst_years": round(tgt_sub["installment_years"].median(), 1) if tgt_sub["installment_years"].notna().any() else None,
            "MKT_median_inst_years": round(mkt_sub["installment_years"].median(), 1) if mkt_sub["installment_years"].notna().any() else None,
            "TGT_price_segment_mode": tgt_sub["price_segment"].mode()[0] if "price_segment" in tgt_sub.columns and len(tgt_sub) else None,
        })

summary = pd.DataFrame(rows).sort_values(["area", "premium_pct"], ascending=[True, False])
summary.to_csv(OUTDIR / "benchmark_summary.csv", index=False)
print(f"  [OK]  benchmark_summary.csv  ({len(summary)} rows)")

# ── Print console overview ────────────────────────────────────────────────────
print("\n" + "="*65)
print(f"  {TARGET.upper()} -- COMPETITIVE BENCHMARK SNAPSHOT")
print("="*65)
print(f"  Total target units     : {len(tgt):,}")
print(f"  Areas active           : {', '.join(tgt_areas)}")

tgt_pm2_overall  = tgt["price_per_m2"].median()
mkt_pm2_overall = cmp["price_per_m2"].median()
print(f"\n  Median Price/m2")
print(f"    {TARGET}  : EGP {tgt_pm2_overall:,.0f}")
print(f"    Market       : EGP {mkt_pm2_overall:,.0f}")
prem = (tgt_pm2_overall / mkt_pm2_overall - 1) * 100
print(f"    >> target is {prem:+.1f}% vs market median")

tgt_inst_med  = tgt["installment_years"].median()
mkt_inst_med = cmp["installment_years"].median()
print(f"\n  Median Installment Years")
print(f"    {TARGET}  : {tgt_inst_med:.1f} yrs")
print(f"    Market       : {mkt_inst_med:.1f} yrs")

if "price_segment" in tgt.columns:
    print(f"\n  Price Segment Mix ({TARGET})")
    for seg, pct in tgt["price_segment"].value_counts(normalize=True).mul(100).items():
        print(f"    {seg:<10}: {pct:.1f}%")

if "developer_tier" in tgt.columns:
    tier = tgt["developer_tier"].mode()[0] if len(tgt) else "N/A"
    print(f"\n  Developer Tier assigned : {tier}")

print("\n" + "="*65)
print(f"  [DONE] All outputs saved to {OUTDIR}/")
print("="*65 + "\n")
