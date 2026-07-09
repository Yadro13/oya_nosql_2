from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from pinecone_helpers import create_index_if_missing, get_index, total_vector_count


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
METRIC = "cosine"
BATCH_SIZE = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FIXED_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"


def require_api_key() -> str:
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("Set PINECONE_API_KEY in .env before loading chunks.")
    return api_key


def words(text: str) -> list[str]:
    return re.findall(r"\S+", str(text))


def fixed_size_chunks(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    tokens = words(text)
    if not tokens:
        return []
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")

    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(tokens), step):
        chunk = " ".join(tokens[start : start + chunk_words])
        if chunk:
            chunks.append(chunk)
        if start + chunk_words >= len(tokens):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        return []
    return re.split(r"(?<=[.!?])\s+", cleaned)


def semantic_chunks(text: str, max_words: int = 150, overlap_sentences: int = 1) -> list[str]:
    sentences = [sentence.strip() for sentence in split_sentences(text) if sentence.strip()]
    chunks = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(words(sentence))
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(words(item)) for item in current)

        if sentence_words > max_words:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_words = 0
            chunks.extend(fixed_size_chunks(sentence, chunk_words=max_words, overlap=20))
            continue

        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def make_chunk_rows(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    longest = (
        df.assign(word_count=df["abstract"].map(lambda item: len(words(item))))
        .sort_values("word_count", ascending=False)
        .head(30)
        .reset_index()
    )

    rows = []
    for _, paper in longest.iterrows():
        chunks = (
            fixed_size_chunks(paper["abstract"])
            if strategy == "fixed"
            else semantic_chunks(paper["abstract"])
        )
        for chunk_number, chunk_text in enumerate(chunks):
            rows.append(
                {
                    "source_row": int(paper["index"]),
                    "arxiv_id": str(paper["id"]),
                    "title": str(paper["title"]),
                    "chunk_text": chunk_text,
                    "chunk_number": chunk_number,
                    "year": int(paper["year"]),
                    "category": str(paper["category"]),
                }
            )
    return pd.DataFrame(rows)


def create_embedding_texts(chunks_df: pd.DataFrame) -> list[str]:
    return (
        chunks_df["title"].fillna("").astype(str)
        + " [SEP] "
        + chunks_df["chunk_text"].fillna("").astype(str)
    ).tolist()


def upsert_chunks(index, chunks_df: pd.DataFrame, embeddings, prefix: str) -> None:
    for start in tqdm(range(0, len(chunks_df), BATCH_SIZE), desc=f"Upserting {prefix} chunks"):
        end = min(start + BATCH_SIZE, len(chunks_df))
        vectors = []
        for i in range(start, end):
            row = chunks_df.iloc[i]
            vectors.append(
                {
                    "id": f"{prefix}_{i}",
                    "values": embeddings[i].astype(float).tolist(),
                    "metadata": {
                        "arxiv_id": row["arxiv_id"],
                        "title": row["title"][:300],
                        "chunk_text": row["chunk_text"][:1000],
                        "chunk_number": int(row["chunk_number"]),
                        "year": int(row["year"]),
                        "category": row["category"],
                    },
                }
            )
        index.upsert(vectors=vectors)


def search_chunks(index, model: SentenceTransformer, query: str, label: str) -> None:
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    response = index.query(
        vector=embedding.astype(float).tolist(),
        top_k=5,
        include_metadata=True,
    )

    print(f"\n=== {label}: {query} ===")
    matches = sorted(response.matches, key=lambda item: item.score, reverse=True)
    for rank, match in enumerate(matches, start=1):
        metadata = dict(match.metadata or {})
        print(f"{rank}. {metadata.get('title', '(no title)')}")
        print(f"   score={match.score:.4f} chunk={metadata.get('chunk_number')}")
        print(f"   text={metadata.get('chunk_text', '')[:260]}...")


def process_strategy(
    pc: Pinecone,
    model: SentenceTransformer,
    df: pd.DataFrame,
    strategy: str,
    index_name: str,
) -> None:
    create_index_if_missing(
        pc,
        name=index_name,
        dimension=VECTOR_DIM,
        metric=METRIC,
        cloud=os.getenv("PINECONE_CLOUD", "aws"),
        region=os.getenv("PINECONE_REGION", "us-east-1"),
    )
    index = get_index(pc, index_name)

    chunks_df = make_chunk_rows(df, strategy)
    if chunks_df.empty:
        raise RuntimeError(f"No chunks produced for strategy '{strategy}'.")

    print(f"{strategy}: produced {len(chunks_df)} chunks from 30 papers")
    embeddings = model.encode(
        create_embedding_texts(chunks_df),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    upsert_chunks(index, chunks_df, embeddings, strategy)
    print(f"{strategy}: total vectors in index: {total_vector_count(index)}")


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    df = pd.read_parquet(PROJECT_ROOT / "data" / "arxiv_subset.parquet").reset_index(drop=True)
    pc = Pinecone(api_key=require_api_key())
    print(f"Using device: {DEVICE}")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    process_strategy(pc, model, df, "fixed", FIXED_INDEX_NAME)
    process_strategy(pc, model, df, "semantic", SEMANTIC_INDEX_NAME)

    fixed_index = get_index(pc, FIXED_INDEX_NAME)
    semantic_index = get_index(pc, SEMANTIC_INDEX_NAME)
    queries = [
        "neural networks for image classification",
        "quantum field theory and black holes",
        "probabilistic models for language",
    ]
    for query in queries:
        search_chunks(fixed_index, model, query, "Fixed-size chunks")
        search_chunks(semantic_index, model, query, "Semantic chunks")


if __name__ == "__main__":
    main()
