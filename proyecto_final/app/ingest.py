"""Ingesta compartida por la API y el script local de indexación."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app import config, embed, store
from app.chunk import Chunk, chunk_text

ALLOWED = {".md", ".txt"}
GROUP = 64


def read_folder(folder: Path) -> list[tuple[str, str]]:
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    return [
        (p.name, p.read_text(encoding="utf-8", errors="replace"))
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in ALLOWED
    ]


def ingest_docs(
    docs: list[tuple[str, str]],
    progress: Callable[[int, int], None] | None = None,
    sync_all: bool = False,
) -> dict:
    """Indexa por lotes y purga fragmentos obsoletos solo tras completar los embeddings."""
    by_source: dict[str, list[Chunk]] = {}
    for name, text in docs:
        safe_name = Path(name).name
        if Path(safe_name).suffix.lower() not in ALLOWED:
            continue
        by_source[safe_name] = chunk_text(text, safe_name, config.CHUNK_WORDS, config.CHUNK_OVERLAP)

    chunks = [chunk for source_chunks in by_source.values() for chunk in source_chunks]
    if not chunks:
        deleted = store.prune_stale(set(by_source), set(), sync_all=sync_all) if (by_source or sync_all) else 0
        return {"documents": len(by_source), "chunks": 0, "updated": 0, "deleted": deleted, "total_chunks": store.count(), "synchronized": sync_all}

    processed = 0
    # Guardar por lotes permite progreso visible y limita la memoria de cada petición.
    # Los chunks viejos se eliminan al final, una vez que todas las peticiones de embeddings concluyen.
    for i in range(0, len(chunks), GROUP):
        part = chunks[i : i + GROUP]
        vectors = embed.embed_documents([c.text for c in part])
        store.add_chunks(part, vectors)
        processed += len(part)
        if progress:
            progress(processed, len(chunks))

    live_ids = {chunk.id for chunk in chunks}
    deleted = store.prune_stale(set(by_source), live_ids, sync_all=sync_all)
    return {
        "documents": len(by_source),
        "chunks": len(chunks),
        "updated": len(chunks),
        "deleted": deleted,
        "total_chunks": store.count(),
        "synchronized": sync_all,
    }
