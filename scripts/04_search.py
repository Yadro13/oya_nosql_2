from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from pinecone_helpers import get_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def require_api_key() -> str:
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("Set PINECONE_API_KEY in .env before searching Pinecone.")
    return api_key


def paper_number(pinecone_id: str) -> int | None:
    try:
        prefix, number = pinecone_id.split("_", 1)
        if prefix == "paper":
            return int(number)
    except ValueError:
        return None
    return None


def encode_query(model: SentenceTransformer, query: str) -> list[float]:
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return embedding.astype(float).tolist()


def print_pinecone_matches(title: str, matches: list, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if not matches:
        print("No matches returned.")
        return

    for rank, match in enumerate(matches, start=1):
        metadata = dict(getattr(match, "metadata", {}) or {})
        row_number = paper_number(getattr(match, "id", ""))
        full_abstract = metadata.get("abstract", "")
        if row_number is not None and 0 <= row_number < len(df):
            full_abstract = df.iloc[row_number]["abstract"]

        print(f"{rank}. {metadata.get('title', '(no title)')}")
        print(f"   score={getattr(match, 'score', 0):.4f}")
        print(f"   category={metadata.get('category')} year={metadata.get('year')}")
        print(f"   abstract={str(full_abstract)[:280]}...")


def pinecone_search(index, model, query: str, filter_expr: dict | None = None, top_k: int = TOP_K):
    response = index.query(
        vector=encode_query(model, query),
        top_k=top_k,
        include_metadata=True,
        filter=filter_expr,
    )
    return list(response.matches)


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    matrix_norms = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query)
    denom = np.maximum(matrix_norms * query_norm, 1e-12)
    return (matrix @ query) / denom


def print_local_results(title: str, order: np.ndarray, scores: np.ndarray, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    for rank, idx in enumerate(order[:TOP_K], start=1):
        row = df.iloc[int(idx)]
        print(f"{rank}. {row['title']}")
        print(f"   score={scores[int(idx)]:.4f} category={row['category']} year={row['year']}")
        print(f"   abstract={row['abstract'][:220]}...")


def compare_local_metrics(model: SentenceTransformer, query: str, df: pd.DataFrame) -> None:
    embeddings_path = PROJECT_ROOT / "embeddings" / "embeddings.npy"
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Run scripts/02_embed.py first: {embeddings_path}")

    embeddings = np.load(embeddings_path)
    query_embedding = np.asarray(encode_query(model, query), dtype=np.float32)

    cosine = cosine_scores(embeddings, query_embedding)
    dot = embeddings @ query_embedding
    l2_distance = np.linalg.norm(embeddings - query_embedding, axis=1)

    print_local_results("Local cosine similarity", np.argsort(-cosine), cosine, df)
    print_local_results("Local dot product", np.argsort(-dot), dot, df)
    print_local_results("Local L2 distance (lower is better)", np.argsort(l2_distance), l2_distance, df)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    df = pd.read_parquet(PROJECT_ROOT / "data" / "arxiv_subset.parquet").reset_index(drop=True)
    pc = Pinecone(api_key=require_api_key())
    index = get_index(pc, INDEX_NAME)
    print(f"Using device: {DEVICE}")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    query = "teaching machines to recognize objects in pictures"
    matches = pinecone_search(index, model, query)
    print_pinecone_matches("Pure semantic search", matches, df)

    recent_year = datetime.now().year - 5
    reinforcement_query = "reinforcement learning for sequential decision making"
    recent_filter = {
        "$and": [
            {"category": {"$eq": "cs.LG"}},
            {"year": {"$gte": recent_year}},
        ]
    }
    recent_matches = pinecone_search(index, model, reinforcement_query, recent_filter)
    print_pinecone_matches(
        f"Filtered search: cs.LG and year >= {recent_year}",
        recent_matches,
        df,
    )

    old_filter = {"year": {"$lt": 2015}}
    old_matches = pinecone_search(index, model, reinforcement_query, old_filter)
    print_pinecone_matches("Filtered search: year < 2015", old_matches, df)

    compare_local_metrics(model, query, df)


if __name__ == "__main__":
    main()
