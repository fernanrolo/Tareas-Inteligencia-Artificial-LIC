"""Embeddings con Google AI. El mismo modelo vectoriza documentos y preguntas."""
from __future__ import annotations

import time
from google.genai import types

from app import config
from app.google_errors import call_with_retries

BATCH = 32


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    if not texts:
        return []
    cli = config.client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i : i + BATCH]
        resp = call_with_retries(
            lambda: cli.models.embed_content(
                model=config.EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            ),
            operation="embeddings",
        )
        if not getattr(resp, "embeddings", None):
            raise RuntimeError("Google AI devolvió una respuesta de embeddings vacía.")
        vectors.extend([list(e.values) for e in resp.embeddings])
        if i + BATCH < len(texts):
            time.sleep(max(0.0, config.EMBED_PAUSE))
    if len(vectors) != len(texts):
        raise RuntimeError("El número de embeddings no coincide con el número de textos.")
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    return _embed([text], "RETRIEVAL_QUERY")[0]
