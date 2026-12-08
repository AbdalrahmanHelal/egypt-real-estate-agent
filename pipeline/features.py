"""
Step 1 — Feature engineering
============================
Reads raw listings and adds the analytical features every other step uses.

Input : data/listings.csv   (from data/generate_synthetic.py, or your own data
                             with the same columns)
Output: data/features.csv

Added features
--------------
price_segment            Budget / Mid / Premium / Luxury  (quartiles within unit type)
price_m2_segment         Low / Average / High / Very High (quartiles within unit type)
total_installment_months installment_years * 12
installment_burden_ratio (monthly * months) / full price  (>1 means interest/fees)
location_score           1-10, from the area's median price/m2 rank
competitive_index        unit price/m2 / median of the same area + unit type
size_category            Small / Medium / Large (terciles within unit type)
developer_tier           Economy / Mid-Market / Premium (developer median price/m2)
beds_baths_ratio         balance indicator
is_coastal               coastal area flag

Run: python pipeline/features.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_DEFAULT = ROOT / "data" / "listings.csv"
OUT_DEFAULT = ROOT / "data" / "features.csv"

COASTAL_AREAS = {
    "ras-el-hekma", "ain-sokhna", "al-alamein", "sidi-abdel-rahman", "sidi-heneish",
    "north-coast", "hurghada", "el-gouna", "somabay", "makadi", "sahl-hasheesh",
    "ghazala-bay", "al-dabaa",
}


def _quartile_labels(s: pd.Series, labels: list[str]) -> pd.Series:
    q1, q2, q3 = s.quantile([0.25, 0.50, 0.75])
    return pd.Series(
        np.select([s <= q1, s <= q2, s <= q3], labels[:3], default=labels[3]),
        index=s.index,
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    by_type = df.groupby("unit_type", group_keys=False)

    # 1-2. price segments, computed within each unit type so villas and studios are comparable
    df["price_segment"] = by_type["full_price_egp"].transform(
        lambda s: _quartile_labels(s, ["Budget", "Mid", "Premium", "Luxury"]))
    df["price_m2_segment"] = by_type["price_per_m2"].transform(
        lambda s: _quartile_labels(s, ["Low", "Average", "High", "Very High"]))

    # 3. installment burden
    df["total_installment_months"] = df["installment_years"] * 12
    valid = df["monthly_installment_egp"].notna() & df["installment_years"].notna() & (df["full_price_egp"] > 0)
    df["installment_burden_ratio"] = np.where(
        valid,
        (df["monthly_installment_egp"] * df["total_installment_months"]) / df["full_price_egp"],
        np.nan,
    ).round(3)

    # 4. location score 1-10
    area_rank = df.groupby("area")["price_per_m2"].median().rank(pct=True)
    df["location_score"] = df["area"].map((area_rank * 9 + 1).round(1))

    # 5. competitive index vs same area + unit type
    market_median = df.groupby(["area", "unit_type"])["price_per_m2"].transform("median")
    df["competitive_index"] = (df["price_per_m2"] / market_median).round(3)

    # 6. size category
    def _terciles(s: pd.Series) -> pd.Series:
        a, b = s.quantile([0.33, 0.66])
        return pd.Series(np.select([s <= a, s <= b], ["Small", "Medium"], default="Large"), index=s.index)
    df["size_category"] = by_type["area_m2"].transform(_terciles)

    # 7. developer tier
    dev_median = df.groupby("developer")["price_per_m2"].median()
    t1, t2 = dev_median.quantile([0.33, 0.66])
    tiers = pd.Series(np.select([dev_median <= t1, dev_median <= t2], ["Economy", "Mid-Market"], default="Premium"),
                      index=dev_median.index)
    df["developer_tier"] = df["developer"].map(tiers).fillna("Unknown")

    # 8. beds/baths ratio
    df["beds_baths_ratio"] = np.where(
        df["baths"].notna() & df["beds"].notna() & (df["baths"] > 0),
        (df["beds"] / df["baths"]).round(2),
        np.nan,
    )

    # 9. coastal flag
    df["is_coastal"] = df["area"].isin(COASTAL_AREAS)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=IN_DEFAULT)
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    out = add_features(df)
    out.to_csv(args.output, index=False)
    print(f"Features written -> {args.output} ({len(out):,} rows x {len(out.columns)} columns)")
    print(f"  developer tiers: {out.groupby('developer_tier')['developer'].nunique().to_dict()}")


if __name__ == "__main__":
    main()
