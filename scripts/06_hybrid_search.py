from __future__ import annotations

import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from pinecone_helpers import get_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10
DISPLAY_K = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def require_api_key() -> str:
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("Set PINECONE_API_KEY in .env before hybrid search.")
    return api_key


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def paper_id(row_number: int) -> str:
    return f"paper_{row_number}"


def paper_number(doc_id: str) -> int | None:
    try:
        prefix, number = doc_id.split("_", 1)
        if prefix == "paper":
            return int(number)
    except ValueError:
        return None
    return None


def build_bm25(df: pd.DataFrame) -> BM25Okapi:
    corpus = (
        df["title"].fillna("").astype(str)
        + " "
        + df["abstract"].fillna("").astype(str)
        + " "
        + df["authors"].fillna("").astype(str)
    )
    return BM25Okapi([tokenize(text) for text in corpus])


def bm25_search(bm25: BM25Okapi, df: pd.DataFrame, query: str, top_k: int = TOP_K) -> list[dict]:
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores)[:top_k]
    return [
        {
            "id": paper_id(int(idx)),
            "score": float(scores[int(idx)]),
            "rank": rank,
        }
        for rank, idx in enumerate(order, start=1)
    ]


def vector_search(index, model: SentenceTransformer, query: str, top_k: int = TOP_K) -> list[dict]:
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    response = index.query(
        vector=embedding.astype(float).tolist(),
        top_k=top_k,
        include_metadata=True,
    )
    return [
        {
            "id": match.id,
            "score": float(match.score),
            "rank": rank,
        }
        for rank, match in enumerate(response.matches, start=1)
    ]


def reciprocal_rank_fusion(rankings: dict[str, list[dict]], k: int = 60) -> list[dict]:
    scores: dict[str, float] = defaultdict(float)
    source_ranks: dict[str, dict[str, int]] = defaultdict(dict)

    for source, results in rankings.items():
        for rank, item in enumerate(results, start=1):
            doc_id = item["id"]
            scores[doc_id] += 1.0 / (k + rank)
            source_ranks[doc_id][source] = rank

    fused = [
        {
            "id": doc_id,
            "score": score,
            "ranks": source_ranks[doc_id],
        }
        for doc_id, score in scores.items()
        if not math.isnan(score)
    ]
    return sorted(fused, key=lambda item: item["score"], reverse=True)


def print_results(title: str, results: list[dict], df: pd.DataFrame, rrf: bool = False) -> None:
    print(f"\n=== {title} ===")
    for rank, item in enumerate(results[:DISPLAY_K], start=1):
        row_number = paper_number(item["id"])
        if row_number is None or row_number >= len(df):
            print(f"{rank}. {item['id']} score={item['score']:.4f}")
            continue

        row = df.iloc[row_number]
        score_label = "rrf" if rrf else "score"
        print(f"{rank}. {row['title']}")
        print(
            f"   {score_label}={item['score']:.6f} "
            f"category={row['category']} year={row['year']}"
        )
        if rrf:
            print(f"   source ranks={item['ranks']}")
        print(f"   abstract={row['abstract'][:220]}...")


def run_query(query: str, bm25: BM25Okapi, index, model: SentenceTransformer, df: pd.DataFrame) -> None:
    print(f"\n\n######## Query: {query} ########")
    bm25_results = bm25_search(bm25, df, query)
    vector_results = vector_search(index, model, query)
    hybrid_results = reciprocal_rank_fusion(
        {"bm25": bm25_results, "vector": vector_results},
        k=60,
    )

    print_results("BM25 top-5", bm25_results, df)
    print_results("Vector top-5", vector_results, df)
    print_results("Hybrid RRF top-5", hybrid_results, df, rrf=True)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    df = pd.read_parquet(PROJECT_ROOT / "data" / "arxiv_subset.parquet").reset_index(drop=True)
    bm25 = build_bm25(df)

    pc = Pinecone(api_key=require_api_key())
    index = get_index(pc, INDEX_NAME)
    print(f"Using device: {DEVICE}")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]
    for query in queries:
        run_query(query, bm25, index, model, df)


if __name__ == "__main__":
    main()
