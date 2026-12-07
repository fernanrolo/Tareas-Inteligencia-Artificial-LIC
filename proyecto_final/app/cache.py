"""Caché persistente SQLite para evitar repetir consultas idénticas a Gemini."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from threading import RLock
from typing import Any

from app import config

_LOCK = RLock()


def _connect() -> sqlite3.Connection:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.CACHE_DB, timeout=10)
    con.execute(
        "CREATE TABLE IF NOT EXISTS responses ("
        "cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL)"
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_responses_expiry ON responses(expires_at)")
    return con


def _fingerprint(include_places: bool) -> str:
    digest = hashlib.sha256()
    if config.DOCS_DIR.exists():
        for path in sorted((*config.DOCS_DIR.glob("*.md"), *config.DOCS_DIR.glob("*.txt"))):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    if include_places and config.LUGARES_CSV.exists():
        digest.update(config.LUGARES_CSV.read_bytes())
    digest.update(config.GEN_MODEL.encode("utf-8"))
    digest.update(config.EMBED_MODEL.encode("utf-8"))
    digest.update(str(config.MIN_SCORE).encode("utf-8"))
    digest.update(str(config.TOP_K).encode("utf-8"))
    # También incluye el índice efectivo para invalidar caché tras subir archivos desde Streamlit.
    try:
        from app import store
        digest.update(store.content_fingerprint().encode("utf-8"))
    except Exception:
        # La huella de los archivos locales sigue siendo útil si Chroma aún no está disponible.
        digest.update(b"chroma-fingerprint-unavailable")
    return digest.hexdigest()


def make_key(kind: str, question: str, include_places: bool = False) -> str:
    normalized = re.sub(r"\s+", " ", question).strip().casefold()
    material = "|".join((kind, normalized, _fingerprint(include_places)))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def get(key: str) -> dict[str, Any] | None:
    now = time.time()
    with _LOCK, _connect() as con:
        row = con.execute(
            "SELECT payload, expires_at FROM responses WHERE cache_key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        payload, expires_at = row
        if expires_at <= now:
            con.execute("DELETE FROM responses WHERE cache_key = ?", (key,))
            return None
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            con.execute("DELETE FROM responses WHERE cache_key = ?", (key,))
            return None


def set_value(key: str, payload: dict[str, Any], ttl_seconds: int | None = None) -> None:
    ttl = config.CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    if ttl <= 0:
        return
    now = time.time()
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    with _LOCK, _connect() as con:
        con.execute(
            "INSERT INTO responses(cache_key, payload, created_at, expires_at) VALUES(?,?,?,?) "
            "ON CONFLICT(cache_key) DO UPDATE SET payload=excluded.payload, "
            "created_at=excluded.created_at, expires_at=excluded.expires_at",
            (key, encoded, now, now + ttl),
        )
        # Limpiar entradas antiguas para que el archivo no crezca indefinidamente.
        con.execute("DELETE FROM responses WHERE expires_at <= ?", (now,))


def ttl_for_question(question: str) -> int:
    """Las preguntas operativas caducan antes que las históricas/culturales."""
    dynamic = re.search(
        r"\b(hoy|mañana|ahora|actual|actualmente|abierto|abierta|abiertos|abiertas|"
        r"cerrado|cerrada|cerrados|cerradas|horario|horarios|precio|precios|cuesta|coste|"
        r"tarifa|tarifas|entrada|entradas|pagamos|pagar|presupuesto|disponible|reapertura|"
        r"puedo visitar|puedo ir|es posible visitar)\b",
        question.casefold(),
    )
    return config.CACHE_DYNAMIC_TTL_SECONDS if dynamic else config.CACHE_TTL_SECONDS


def count() -> int:
    try:
        with _LOCK, _connect() as con:
            return int(con.execute("SELECT COUNT(*) FROM responses WHERE expires_at > ?", (time.time(),)).fetchone()[0])
    except Exception:
        return 0


def clear() -> None:
    with _LOCK, _connect() as con:
        con.execute("DELETE FROM responses")
