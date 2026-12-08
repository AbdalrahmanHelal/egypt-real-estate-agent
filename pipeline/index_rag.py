"""
Step 4 — RAG index (ChromaDB)
=============================
Turns every residential listing into a short natural-language description and
stores it in a persistent ChromaDB collection, with structured metadata for
exact filtering (area, unit type, price, developer, ...).

Embeddings: ChromaDB's default all-MiniLM-L6-v2 (runs locally, no API key).

Input : data/features.csv
Output: chroma_db/
Run   : python pipeline/index_rag.py
"""

from pathlib import Path
from time import time

import chromadb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "features.csv"
DB_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "real_estate_egypt"
BATCH_SIZE = 1000


def build_doc_and_meta(row: pd.Series) -> tuple[str, dict]:
    """Convert one listing into (text, metadata) for ChromaDB."""
    location = f"in {row['area']}"
    if pd.notna(row.get("project")):
        location += f", inside the {row['project']} project"

    beds = f"{int(row['beds'])}-bedroom" if pd.notna(row.get("beds")) else "bedroom"
    baths = f"{int(row['baths'])}-bathroom" if pd.notna(row.get("baths")) else "bathroom"
    size = f"{int(row['area_m2'])} sqm" if pd.notna(row.get("area_m2")) else "unknown size"
    installment = (f"payment plans up to {int(row['installment_years'])} years"
                   if pd.notna(row.get("installment_years")) else "cash / no installment stated")
    tier = f"({row['developer_tier']} tier developer)" if pd.notna(row.get("developer_tier")) else ""
    segment = f"It is categorized as {row['price_segment']} pricing." if pd.notna(row.get("price_segment")) else ""

    text = (f"A {size} {beds}, {baths} {row['unit_type']} {location}. "
            f"Developer is {row['developer']} {tier}. "
            f"The price is {row['full_price_egp']:,.0f} EGP "
            f"(around {row['price_per_m2']:,.0f} EGP per square meter). "
            f"It offers {installment}. {segment}")

    meta = {
        "developer": str(row["developer"]),
        "area": str(row["area"]),
        "unit_type": str(row["unit_type"]),
        "full_price_egp": float(row["full_price_egp"]),
        "price_per_m2": float(row["price_per_m2"]),
        "is_coastal": bool(row.get("is_coastal", False)),
    }
    if pd.notna(row.get("beds")):
        meta["beds"] = int(row["beds"])
    if pd.notna(row.get("area_m2")):
        meta["area_m2"] = int(row["area_m2"])
    if pd.notna(row.get("price_segment")):
        meta["price_segment"] = str(row["price_segment"])
    if pd.notna(row.get("developer_tier")):
        meta["developer_tier"] = str(row["developer_tier"])
    return text, meta


def main() -> None:
    df = pd.read_csv(INPUT, low_memory=False)
    df = df[df["is_residential"].astype(bool) & ~df["price_outlier"].astype(bool)]
    df = df.dropna(subset=["area", "developer", "unit_type", "full_price_egp"])
    print(f"Listings to index: {len(df):,}")

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    docs, metas, ids = [], [], []
    for _, row in df.iterrows():
        text, meta = build_doc_and_meta(row)
        docs.append(text)
        metas.append(meta)
        ids.append(str(row.get("listing_id", len(ids))))
    print(f"Example document:\n  {docs[0]}\n")

    start = time()
    for i in range(0, len(ids), BATCH_SIZE):
        j = min(i + BATCH_SIZE, len(ids))
        print(f"  indexing {i:,}-{j:,} ...")
        collection.upsert(documents=docs[i:j], metadatas=metas[i:j], ids=ids[i:j])
    print(f"Indexed in {time() - start:.1f}s. Collection size: {collection.count():,}")

    query = "affordable chalets by the sea with a long payment plan"
    res = collection.query(query_texts=[query], n_results=3, where={"is_coastal": True})
    print(f"\nSmoke test: '{query}'")
    for rank, (doc, dist) in enumerate(zip(res["documents"][0], res["distances"][0]), 1):
        print(f"  {rank}. ({dist:.3f}) {doc[:110]}...")


if __name__ == "__main__":
    main()
