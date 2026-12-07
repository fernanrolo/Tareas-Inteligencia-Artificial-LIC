"""ChromaDB persistente. Chroma recibe embeddings calculados por Google AI."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import chromadb

from app import config
from app.chunk import Chunk

_client = None


def reset_client() -> None:
    global _client
    _client = None


def collection():
    global _client
    if _client is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


@dataclass(frozen=True)
class Hit:
    id: str
    source: str
    title: str
    index: int
    text: str
    score: float
    urls: tuple[str, ...] = ()


def add_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    if not chunks:
        return
    if len(chunks) != len(vectors):
        raise ValueError("Cada fragmento debe tener exactamente un embedding.")
    collection().upsert(
        ids=[c.id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[
            {"source": c.source, "title": c.title, "index": c.index, "urls": " ".join(c.urls)}
            for c in chunks
        ],
    )


def prune_stale(active_sources: set[str], live_ids: set[str], sync_all: bool = False) -> int:
    """Elimina chunks viejos de archivos modificados y, si sync_all, archivos borrados."""
    col = collection()
    existing = col.get(include=["metadatas"])
    ids = existing.get("ids", [])
    metas = existing.get("metadatas", [])
    stale: list[str] = []
    for chunk_id, meta in zip(ids, metas):
        source = str(meta.get("source", ""))
        if sync_all and source not in active_sources:
            stale.append(chunk_id)
        elif source in active_sources and chunk_id not in live_ids:
            stale.append(chunk_id)
    if stale:
        col.delete(ids=stale)
    return len(stale)



def content_fingerprint() -> str:
    """Huella estable del contenido realmente indexado, incluidas cargas desde la UI."""
    data = collection().get(include=["documents", "metadatas"])
    digest = hashlib.sha256()
    rows = sorted(
        zip(data.get("ids", []), data.get("documents", []), data.get("metadatas", [])),
        key=lambda item: item[0],
    )
    for chunk_id, document, metadata in rows:
        digest.update(str(chunk_id).encode("utf-8"))
        digest.update(str(document).encode("utf-8"))
        digest.update(repr(sorted((metadata or {}).items())).encode("utf-8"))
    return digest.hexdigest()


def count() -> int:
    return collection().count()


def sources() -> list[str]:
    data = collection().get(include=["metadatas"])
    return sorted({m.get("source", "") for m in data.get("metadatas", []) if m.get("source")})


def query(vector: list[float], top_k: int) -> list[Hit]:
    col = collection()
    total = col.count()
    if total == 0:
        return []
    res = col.query(query_embeddings=[vector], n_results=min(max(1, top_k), total))
    hits: list[Hit] = []
    for id_, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(
            Hit(
                id=id_,
                source=meta.get("source", "documento_sin_nombre"),
                title=meta.get("title", ""),
                index=int(meta.get("index", 0)),
                text=doc,
                score=round(1.0 - float(dist), 4),
                urls=tuple((meta.get("urls") or "").split()),
            )
        )
    return hits
