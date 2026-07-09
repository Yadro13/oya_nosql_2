from __future__ import annotations

import time
from typing import Any

from pinecone import ServerlessSpec


def list_index_names(pc: Any) -> list[str]:
    if hasattr(pc, "indexes"):
        indexes = pc.indexes.list()
        if hasattr(indexes, "names"):
            return list(indexes.names())
        return [getattr(item, "name", item.get("name")) for item in indexes]

    indexes = pc.list_indexes()
    if hasattr(indexes, "names"):
        return list(indexes.names())
    return [getattr(item, "name", item.get("name", item)) for item in indexes]


def describe_index(pc: Any, name: str) -> Any:
    if hasattr(pc, "indexes"):
        return pc.indexes.describe(name)
    return pc.describe_index(name)


def is_index_ready(description: Any) -> bool:
    status = getattr(description, "status", None)
    if status is None and isinstance(description, dict):
        status = description.get("status")
    if status is None:
        return True

    ready = getattr(status, "ready", None)
    if ready is None and isinstance(status, dict):
        ready = status.get("ready")
    return bool(ready)


def wait_until_ready(pc: Any, name: str, poll_seconds: int = 5) -> None:
    while not is_index_ready(describe_index(pc, name)):
        print(f"Waiting for Pinecone index '{name}' to become ready...")
        time.sleep(poll_seconds)


def create_index_if_missing(
    pc: Any,
    name: str,
    dimension: int,
    metric: str = "cosine",
    cloud: str = "aws",
    region: str = "us-east-1",
) -> None:
    if name in list_index_names(pc):
        print(f"Pinecone index '{name}' already exists.")
        wait_until_ready(pc, name)
        return

    print(f"Creating Pinecone index '{name}' ({dimension} dim, metric={metric})...")
    spec = ServerlessSpec(cloud=cloud, region=region)
    if hasattr(pc, "indexes"):
        pc.indexes.create(name=name, dimension=dimension, metric=metric, spec=spec)
    else:
        pc.create_index(name=name, dimension=dimension, metric=metric, spec=spec)
    wait_until_ready(pc, name)


def get_index(pc: Any, name: str) -> Any:
    if hasattr(pc, "index"):
        return pc.index(name)
    return pc.Index(name)


def total_vector_count(index: Any) -> int | None:
    stats = index.describe_index_stats()
    count = getattr(stats, "total_vector_count", None)
    if count is not None:
        return int(count)
    if isinstance(stats, dict) and "total_vector_count" in stats:
        return int(stats["total_vector_count"])
    return None
