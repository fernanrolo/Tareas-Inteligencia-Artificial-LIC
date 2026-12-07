"""Configuración central. Todo lo ajustable vive aquí (o en .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "chroma"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / "cache"))
CACHE_DB = CACHE_DIR / "responses.sqlite3"
DOCS_DIR = ROOT / "data" / "docs"
LUGARES_CSV = ROOT / "data" / "lugares.csv"
COLLECTION = "yucatan_guia"

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "250"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.6"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "6"))
EMBED_PAUSE = float(os.getenv("EMBED_PAUSE", "0.5"))
RETRY_ATTEMPTS = int(os.getenv("RETRY_ATTEMPTS", "3"))
RETRY_BASE_DELAY = float(os.getenv("RETRY_BASE_DELAY", "1.0"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "21600"))
CACHE_DYNAMIC_TTL_SECONDS = int(os.getenv("CACHE_DYNAMIC_TTL_SECONDS", "900"))


class MissingKey(RuntimeError):
    """No hay GOOGLE_API_KEY (ni GEMINI_API_KEY) configurada."""


def api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


_client = None
_client_key = None


def reset_client() -> None:
    global _client, _client_key
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    _client = None
    _client_key = None


def client():
    """Cliente de Google AI persistente y reutilizado durante la vida de la API."""
    global _client, _client_key
    key = api_key()
    if not key:
        raise MissingKey(
            "Falta GOOGLE_API_KEY. Copia .env.example a .env y pega tu clave de "
            "https://aistudio.google.com/apikey"
        )
    if _client is None or _client_key != key:
        from google import genai
        from google.genai import types
        reset_client()
        # El SDK tiene reintentos propios; se desactivan para que google_errors.py
        # aplique un límite único y no repita errores 429 de cuota diaria.
        http_options = types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        )
        _client = genai.Client(api_key=key, http_options=http_options)
        _client_key = key
    return _client
