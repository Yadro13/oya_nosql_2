from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from pinecone_helpers import create_index_if_missing, get_index, total_vector_count


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PARQUET = PROJECT_ROOT / "data" / "arxiv_subset.parquet"
INPUT_EMBEDDINGS = PROJECT_ROOT / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200
METRIC = "cosine"


def truncate(value: object, max_chars: int) -> str:
    return str(value or "")[:max_chars]


def require_api_key() -> str:
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("Set PINECONE_API_KEY in .env before loading to Pinecone.")
    return api_key


def validate_inputs(df: pd.DataFrame, embeddings: np.ndarray) -> None:
    if len(df) != len(embeddings):
        raise ValueError(
            f"Row count mismatch: parquet has {len(df)} rows, embeddings has {len(embeddings)}"
        )
    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Expected embeddings shape (n, {VECTOR_DIM}), got {embeddings.shape}")


def build_vector(row: pd.Series, values: np.ndarray, number: int) -> dict:
    return {
        "id": f"paper_{number}",
        "values": values.astype(float).tolist(),
        "metadata": {
            "arxiv_id": str(row["id"]),
            "title": truncate(row["title"], 300),
            "abstract": truncate(row["abstract"], 500),
            "authors": truncate(row["authors"], 200),
            "year": int(row["year"]),
            "category": str(row["category"]),
        },
    }


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    if not INPUT_PARQUET.exists():
        raise FileNotFoundError(f"Run scripts/01_prepare_data.py first: {INPUT_PARQUET}")
    if not INPUT_EMBEDDINGS.exists():
        raise FileNotFoundError(f"Run scripts/02_embed.py first: {INPUT_EMBEDDINGS}")

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embeddings = np.load(INPUT_EMBEDDINGS)
    validate_inputs(df, embeddings)

    pc = Pinecone(api_key=require_api_key())
    create_index_if_missing(
        pc,
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric=METRIC,
        cloud=os.getenv("PINECONE_CLOUD", "aws"),
        region=os.getenv("PINECONE_REGION", "us-east-1"),
    )
    index = get_index(pc, INDEX_NAME)

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upserting vectors"):
        end = min(start + BATCH_SIZE, len(df))
        vectors = [
            build_vector(df.iloc[i], embeddings[i], i)
            for i in range(start, end)
        ]
        index.upsert(vectors=vectors)

    count = total_vector_count(index)
    if count is None:
        print("Finished upsert. Could not read total vector count from index stats.")
    else:
        print(f"Total vectors in index: {count}")


if __name__ == "__main__":
    main()
