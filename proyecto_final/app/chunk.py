"""Partir cada documento en chunks de palabras con solape.

Antes de partir:
- se separa el encabezado YAML (---) para que no entre al texto indexado;
- se quitan las secciones que NO son contenido para el turista (Fuentes, Preguntas para el
  asistente, Respuesta recomendada…); de «Fuentes» se rescatan las URLs para citarlas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Encabezados "## ..." (sin numeración) que no se indexan.
SKIP_SECTION = re.compile(
    r"^(fuentes|referencias|preguntas|respuesta recomendada|uso dentro de)", re.IGNORECASE
)
_URL = re.compile(r"https?://[^\s)>\]»”\"']+")
MAX_URLS = 8


@dataclass(frozen=True)
class Chunk:
    source: str  # nombre del archivo
    title: str
    index: int  # posición del chunk dentro del documento
    text: str
    urls: tuple[str, ...] = ()  # fuentes del documento (para citar)

    @property
    def id(self) -> str:
        return f"{self.source}::{self.index}"


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Devuelve (metadatos simples clave: valor, texto sin el encabezado YAML)."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].splitlines():
        m = re.match(r"^([A-Za-z_áéíóúñ]+):\s*(.*)$", line)
        if m:
            meta[m.group(1).strip().lower()] = m.group(2).strip()
    return meta, text[end + 4 :].lstrip("\n")


def _urls(text: str) -> list[str]:
    out: list[str] = []
    for u in _URL.findall(text):
        u = u.rstrip(".,;:")
        if u not in out:
            out.append(u)
    return out


def strip_non_content(body: str) -> tuple[str, list[str]]:
    """Quita secciones meta; devuelve (texto de contenido, URLs de la sección de fuentes)."""
    kept: list[str] = []
    urls: list[str] = []
    skipping = False
    is_sources = False
    for line in body.splitlines():
        if line.startswith("## ") or line.startswith("# "):
            heading = re.sub(r"^#+\s*\d*\.?\s*", "", line).strip()
            skipping = bool(SKIP_SECTION.match(heading)) and line.startswith("## ")
            is_sources = skipping and heading.lower().startswith(("fuentes", "referencias"))
        if skipping:
            if is_sources:
                urls += _urls(line)
            continue
        kept.append(line)
    return "\n".join(kept).strip(), urls


def title_of(text: str, source: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return source.rsplit(".", 1)[0].replace("-", " ").title()


def chunk_text(text: str, source: str, size: int, overlap: int) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size debe ser > 0 y 0 <= overlap < size")
    meta, body = split_front_matter(text)
    content, urls = strip_non_content(body)
    for u in _urls(" ".join(meta.values())):  # URLs listadas en el encabezado
        if u not in urls:
            urls.append(u)
    words = content.split()
    if not words:
        return []
    title = title_of(content, source) or meta.get("titulo", source)
    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while True:
        window = words[start : start + size]
        chunks.append(
            Chunk(source=source, title=title, index=len(chunks), text=" ".join(window), urls=tuple(urls[:MAX_URLS]))
        )
        if start + size >= len(words):
            break
        start += step
    return chunks
