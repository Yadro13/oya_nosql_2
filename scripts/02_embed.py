from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PARQUET = PROJECT_ROOT / "data" / "arxiv_subset.parquet"
OUTPUT_EMBEDDINGS = PROJECT_ROOT / "embeddings" / "embeddings.npy"

MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    if not INPUT_PARQUET.exists():
        raise FileNotFoundError(f"Run scripts/01_prepare_data.py first: {INPUT_PARQUET}")

    df = pd.read_parquet(INPUT_PARQUET)
    texts = (
        df["title"].fillna("").astype(str).str.strip()
        + " [SEP] "
        + df["abstract"].fillna("").astype(str).str.strip()
    ).tolist()

    print(f"Using device: {DEVICE}")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    OUTPUT_EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_EMBEDDINGS, embeddings)

    first_norm = float(np.linalg.norm(embeddings[0]))
    print(f"Processed texts: {len(texts)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"First embedding norm: {first_norm:.6f}")
    print(f"Saved to {OUTPUT_EMBEDDINGS}")


if __name__ == "__main__":
    main()
