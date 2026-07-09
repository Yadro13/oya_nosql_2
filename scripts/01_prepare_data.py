from __future__ import annotations

import io
import json
import os
import random
import re
import zipfile
from contextlib import contextmanager
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterator, TextIO

import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "arxiv-metadata-oai-snapshot.json"
INPUT_ARCHIVE = PROJECT_ROOT / "archive.zip"
OUTPUT_FILE = PROJECT_ROOT / "data" / "arxiv_subset.parquet"

MAX_RECORDS = int(os.getenv("MAX_RECORDS", "10000"))
PREPARE_MODE = os.getenv("PREPARE_MODE", "reservoir").lower()
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def extract_year(paper: dict) -> int:
    versions = paper.get("versions") or []
    if versions:
        created = versions[0].get("created", "")
        try:
            return parsedate_to_datetime(created).year
        except (TypeError, ValueError, IndexError):
            try:
                return int(created.split()[3])
            except (IndexError, ValueError):
                pass

    update_date = paper.get("update_date", "2000-01-01")
    try:
        return datetime.fromisoformat(update_date).year
    except ValueError:
        return 2000


def format_authors(paper: dict) -> str:
    parsed = paper.get("authors_parsed") or []
    if parsed:
        authors = []
        for entry in parsed[:10]:
            last = clean_text(entry[0]) if len(entry) > 0 else ""
            first = clean_text(entry[1]) if len(entry) > 1 else ""
            if last:
                authors.append(f"{last} {first}".strip())
        return ", ".join(authors)
    return clean_text(paper.get("authors", ""))


def parse_paper(line: str) -> dict | None:
    if not line.strip():
        return None

    paper = json.loads(line)
    title = clean_text(paper.get("title", ""))
    abstract = clean_text(paper.get("abstract", ""))
    if not title or not abstract:
        return None

    categories_raw = paper.get("categories", "unknown")
    primary_category = categories_raw.split()[0] if categories_raw else "unknown"

    return {
        "id": paper["id"],
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category,
    }


@contextmanager
def open_dataset() -> Iterator[TextIO]:
    if INPUT_FILE.exists():
        with INPUT_FILE.open("r", encoding="utf-8") as handle:
            yield handle
        return

    if not INPUT_ARCHIVE.exists():
        raise FileNotFoundError(
            f"Expected {INPUT_FILE.name} or {INPUT_ARCHIVE.name} in {PROJECT_ROOT}"
        )

    with zipfile.ZipFile(INPUT_ARCHIVE) as archive:
        json_members = [
            name for name in archive.namelist() if name.lower().endswith(".json")
        ]
        if not json_members:
            raise FileNotFoundError(f"No JSON file found inside {INPUT_ARCHIVE}")

        with archive.open(json_members[0], "r") as raw:
            with io.TextIOWrapper(raw, encoding="utf-8") as handle:
                yield handle


def collect_first_records(handle: TextIO) -> list[dict]:
    records = []
    for line in tqdm(handle, desc="Reading arXiv records"):
        record = parse_paper(line)
        if record is None:
            continue
        records.append(record)
        if len(records) >= MAX_RECORDS:
            break
    return records


def collect_reservoir_sample(handle: TextIO) -> list[dict]:
    rng = random.Random(RANDOM_SEED)
    records: list[dict] = []
    valid_seen = 0

    for line in tqdm(handle, desc="Reservoir sampling arXiv records"):
        record = parse_paper(line)
        if record is None:
            continue

        valid_seen += 1
        if len(records) < MAX_RECORDS:
            records.append(record)
            continue

        replace_at = rng.randint(0, valid_seen - 1)
        if replace_at < MAX_RECORDS:
            records[replace_at] = record

    print(f"Valid source records scanned: {valid_seen}")
    return records


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open_dataset() as handle:
        if PREPARE_MODE == "first":
            records = collect_first_records(handle)
        elif PREPARE_MODE == "reservoir":
            records = collect_reservoir_sample(handle)
        else:
            raise ValueError("PREPARE_MODE must be either 'first' or 'reservoir'")

    if not records:
        raise RuntimeError("No valid arXiv records were collected.")

    df = pd.DataFrame(records).drop_duplicates(subset=["id"]).reset_index(drop=True)
    df = df.sort_values(["year", "id"]).reset_index(drop=True)

    print(f"\nPrepare mode: {PREPARE_MODE}")
    print(f"Loaded papers: {len(df)}")
    print("\nTop categories:")
    print(df["category"].value_counts().head(10))
    print("\nYears:")
    print(df["year"].value_counts().sort_index().tail(10))
    print("\nExample record:")
    print(df.iloc[0].to_dict())

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
