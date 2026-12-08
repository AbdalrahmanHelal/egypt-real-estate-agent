"""
Synthetic listings generator
============================
Builds a realistic-looking but entirely made-up dataset of Egyptian
residential listings, so the whole pipeline runs without any real data.

- Area names are real, public place names (New Cairo, Ain Sokhna, ...).
- Every developer, project and price is invented.
- A fixed seed makes the output reproducible.

Run:  python data/generate_synthetic.py            # -> data/listings.csv
      python data/generate_synthetic.py --rows 2000 --seed 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DEFAULT = Path(__file__).resolve().parent / "listings.csv"

# area slug -> (base price/m2 in EGP, is_coastal, relative listing weight)
AREAS = {
    "new-cairo":           (95_000, False, 18),
    "sheikh-zayed":        (88_000, False, 12),
    "6th-of-october-city": (62_000, False, 10),
    "new-capital-city":    (58_000, False, 14),
    "mostakbal-city":      (55_000, False, 6),
    "new-zayed":           (80_000, False, 5),
    "ain-sokhna":          (92_000, True, 9),
    "ras-el-hekma":        (130_000, True, 7),
    "north-coast":         (110_000, True, 8),
    "el-gouna":            (150_000, True, 4),
    "al-alamein":          (100_000, True, 4),
    "hurghada":            (70_000, True, 3),
}

# Invented developers: name -> (price multiplier, typical installment years)
DEVELOPERS = {
    "Nile Crest Developments":  (1.05, 8),
    "Obelisk Homes":            (0.82, 10),
    "Lotus Ridge Developments": (1.25, 7),
    "Delta Crown Real Estate":  (0.95, 8),
    "Papyrus Estates":          (0.75, 12),
    "Sahel Sands Group":        (1.15, 8),
    "Red Sea Horizon":          (1.30, 6),
    "Cairo Gate Builders":      (0.88, 10),
    "Pharos Living":            (1.10, 8),
    "Golden Ibis Properties":   (1.40, 5),
    "Karnak Urban":             (0.70, 12),
    "Saqqara Heights":          (0.92, 9),
    "Blue Lagoon Developments": (1.20, 7),
    "Zamalek Square Partners":  (1.35, 6),
    "Oasis Line Homes":         (0.80, 10),
    "Sinai Breeze Resorts":     (1.05, 7),
    "Fayoum Valley Estates":    (0.68, 12),
    "Luxor Stone Developments": (0.98, 8),
    "Marina Arc Group":         (1.18, 8),
    "Cedar Point Egypt":        (1.00, 9),
    "Aswan Light Real Estate":  (0.85, 10),
    "Siwa Palm Developments":   (0.90, 9),
    "Corniche Line Partners":   (1.12, 7),
    "Mokattam Ridge Homes":     (0.78, 11),
    "Horus Bay Developments":   (1.22, 6),
    "Alabaster Homes":          (0.96, 8),
    "Edfu Garden Estates":      (0.83, 10),
    "Rosetta Coast Group":      (1.08, 8),
}

# unit type -> (price/m2 multiplier, size range m2, beds range, coastal-only?)
UNIT_TYPES = {
    "Apartment":  (1.00, (75, 220),  (1, 4), False),
    "Studio":     (1.08, (40, 75),   (0, 1), False),
    "Duplex":     (1.05, (160, 320), (3, 5), False),
    "Penthouse":  (1.15, (150, 350), (3, 5), False),
    "Townhouse":  (1.10, (180, 300), (3, 5), False),
    "Twinhouse":  (1.18, (220, 350), (3, 5), False),
    "Villa":      (1.35, (250, 650), (4, 7), False),
    "Loft":       (1.02, (90, 180),  (1, 3), False),
    "Chalet":     (1.12, (60, 160),  (1, 3), True),
    "Cabin":      (1.60, (35, 70),   (1, 2), True),
}
COMMERCIAL_TYPES = {"Office": 1.25, "Retail": 1.6, "Clinic": 1.3}

PROJECT_WORDS_A = ["Palm", "Crest", "Bay", "Gardens", "Heights", "Square", "Park",
                   "Village", "Residence", "Hills", "Shores", "Walk", "Terraces"]
PROJECT_WORDS_B = ["One", "Grand", "Vista", "Rise", "Isle", "Point", "View", "Court"]


def _project_names(rng: np.random.Generator, developer: str, n: int) -> list[str]:
    stem = developer.split()[0]
    names = set()
    while len(names) < n:
        names.add(f"{stem} {rng.choice(PROJECT_WORDS_A)} {rng.choice(PROJECT_WORDS_B)}")
    return sorted(names)


def generate(rows: int = 5_500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    area_names = list(AREAS)
    area_w = np.array([AREAS[a][2] for a in area_names], dtype=float)
    area_w /= area_w.sum()

    # Each developer is active in 2-6 areas, with a few projects per area.
    dev_areas: dict[str, list[str]] = {}
    projects: dict[tuple[str, str], list[str]] = {}
    for dev in DEVELOPERS:
        k = int(rng.integers(2, 7))
        chosen = list(rng.choice(area_names, size=k, replace=False, p=area_w))
        dev_areas[dev] = chosen
        for a in chosen:
            projects[(dev, a)] = _project_names(rng, f"{dev} {a}", int(rng.integers(1, 4)))

    dev_names = list(DEVELOPERS)
    dev_w = rng.uniform(0.5, 2.0, size=len(dev_names))
    dev_w /= dev_w.sum()

    records = []
    for i in range(rows):
        dev = dev_names[rng.choice(len(dev_names), p=dev_w)]
        dev_mult, dev_years = DEVELOPERS[dev]
        area = rng.choice(dev_areas[dev])
        base_pm2, coastal, _ = AREAS[area]
        project = rng.choice(projects[(dev, area)])

        commercial = rng.random() < 0.06
        if commercial:
            unit_type = rng.choice(list(COMMERCIAL_TYPES))
            type_mult = COMMERCIAL_TYPES[unit_type]
            size = float(rng.uniform(30, 250))
            beds = baths = 0.0
        else:
            pool = [u for u, v in UNIT_TYPES.items() if coastal or not v[3]]
            if coastal:
                pool += ["Chalet"] * 4  # coastal markets are chalet-heavy
            else:
                pool += ["Apartment"] * 4  # inland markets are apartment-heavy
            unit_type = rng.choice(pool)
            type_mult, (smin, smax), (bmin, bmax), _ = UNIT_TYPES[unit_type]
            size = float(rng.uniform(smin, smax))
            beds = float(rng.integers(bmin, bmax + 1))
            baths = float(max(1, beds - rng.integers(0, 2)))

        pm2 = base_pm2 * dev_mult * type_mult * rng.lognormal(0, 0.12)
        outlier = rng.random() < 0.01
        if outlier:
            pm2 *= rng.choice([0.25, 4.0])
        price = round(pm2 * size, -3)

        if rng.random() < 0.12:  # cash-only listing
            years = np.nan
            monthly = np.nan
            down_pct = 100.0
        else:
            years = float(np.clip(dev_years + rng.integers(-2, 3), 3, 12))
            down_pct = float(rng.choice([0, 5, 10, 15, 20]))
            financed = price * (1 - down_pct / 100)
            monthly = round(financed * rng.uniform(1.0, 1.15) / (years * 12), -2)

        records.append({
            "listing_id": f"L{i:05d}",
            "developer": dev,
            "project": project,
            "area": area,
            "unit_type": unit_type,
            "beds": beds,
            "baths": baths,
            "area_m2": round(size, 0),
            "full_price_egp": price,
            "price_per_m2": round(price / round(size, 0), 0),
            "down_payment_pct": down_pct,
            "installment_years": years,
            "monthly_installment_egp": monthly,
            "currency": "EGP",
            "is_residential": not commercial,
            "price_outlier": bool(outlier),
        })

    return pd.DataFrame.from_records(records)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=5_500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    df = generate(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} synthetic listings -> {args.out}")
    print(f"  {df['developer'].nunique()} developers | {df['area'].nunique()} areas | "
          f"{df['project'].nunique()} projects")


if __name__ == "__main__":
    main()
