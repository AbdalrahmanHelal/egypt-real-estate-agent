"""
Builds eval/eval_dataset.json: questions whose ground-truth answers are computed
directly from data/features.csv with pandas, so the expected answers always
match the data the agent is querying.

Run: python eval/build_eval_set.py
"""

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TARGET = os.getenv("TARGET_DEVELOPER", "Rosetta Coast Group")

df = pd.read_csv(ROOT / "data" / "features.csv")
res = df[df["is_residential"].astype(bool) & ~df["price_outlier"].astype(bool)]


def egp(x: float) -> str:
    return f"{x:,.0f} EGP"


items = []

nc = res[res["area"] == "new-cairo"]["price_per_m2"].median()
items.append({"question": "What is the median price per m² for residential units in New Cairo?",
              "ground_truth": f"{egp(nc)} per m²"})

by_type = res.groupby("unit_type")["price_per_m2"].median().sort_values(ascending=False)
items.append({"question": "Which unit type has the highest median price per m²?",
              "ground_truth": f"{by_type.index[0]} ({egp(by_type.iloc[0])}/m²), followed by "
                              f"{by_type.index[1]} ({egp(by_type.iloc[1])}/m²)"})

years = res["installment_years"].value_counts()
items.append({"question": "What is the most common installment plan duration?",
              "ground_truth": f"{years.index[0]:.0f} years ({years.iloc[0]:,} listings)"})

items.append({"question": "How many developers are in the dataset?",
              "ground_truth": f"{res['developer'].nunique()} developers"})

coastal = res[res["is_coastal"]]
items.append({"question": "How many coastal residential listings are there?",
              "ground_truth": f"{len(coastal):,} listings across {coastal['area'].nunique()} coastal areas"})

dev = res.groupby("developer")["price_per_m2"].agg(["median", "count"])
dev = dev[dev["count"] >= 15].sort_values("median", ascending=False)
items.append({"question": "Which developer has the highest median price per m² among those with at least 15 listings?",
              "ground_truth": f"{dev.index[0]} at {egp(dev['median'].iloc[0])}/m² ({int(dev['count'].iloc[0])} listings)"})

tgt = res[res["developer"] == TARGET]
cmp = res[res["developer"] != TARGET]
t_med, m_med = tgt["price_per_m2"].median(), cmp["price_per_m2"].median()
items.append({"question": f"How does {TARGET}'s price per m² compare to the rest of the market?",
              "ground_truth": f"{TARGET} median is {egp(t_med)}/m² vs market {egp(m_med)}/m², "
                              f"{(t_med / m_med - 1) * 100:+.1f}%"})
items.append({"question": f"In which areas is {TARGET} active, and how many listings does it have?",
              "ground_truth": f"{len(tgt):,} listings across {tgt['area'].nunique()} areas: "
                              f"{', '.join(sorted(tgt['area'].unique()))}"})

out = ROOT / "eval" / "eval_dataset.json"
out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(items)} questions -> {out}")
