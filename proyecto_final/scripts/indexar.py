"""Indexa y sincroniza todos los documentos locales en ChromaDB."""
from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar el archivo directamente: python scripts/indexar.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, ingest, store  # noqa: E402


def main() -> None:
    docs = ingest.read_folder(config.DOCS_DIR)
    if not docs:
        raise SystemExit(f"No se encontraron .md/.txt en {config.DOCS_DIR}")
    print(f"Indexando {len(docs)} documentos …")

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} chunks", flush=True)

    result = ingest.ingest_docs(docs, progress=progress, sync_all=True)
    print(
        f"Listo: {result['chunks']} chunks procesados; "
        f"{result['deleted']} fragmentos obsoletos eliminados; "
        f"total en el índice: {result['total_chunks']}"
    )


if __name__ == "__main__":
    main()
