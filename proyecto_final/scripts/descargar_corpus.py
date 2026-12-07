"""Descarga artículos de Wikipedia y Wikivoyage en español a data/docs/.

Uso (desde la carpeta del proyecto, con internet):
    python scripts/descargar_corpus.py                  # baja todo
    python scripts/descargar_corpus.py --solo wikivoyage
    python scripts/descargar_corpus.py --max-words 3000
    python scripts/descargar_corpus.py --dry-run         # solo muestra qué bajaría

Cada archivo conserva la atribución (fuente, URL y licencia CC BY-SA 4.0) en su cabecera.
Por seguridad, el descargador exige títulos exactos. Si un título no existe, detiene esa descarga;
una coincidencia aproximada solo se permite con --permitir-coincidencias-aproximadas y debe revisarse manualmente.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "docs"
load_dotenv(ROOT / ".env")

# Wikimedia pide un contacto real en el User-Agent. No se envía un correo ficticio.

SITES = {
    "wikipedia": ("https://es.wikipedia.org", "Wikipedia (es)"),
    "wikivoyage": ("https://es.wikivoyage.org", "Wikivoyage (es)"),
}

ARTICLES: list[tuple[str, str]] = [
    # Contexto general
    ("wikipedia", "Yucatán"),
    ("wikipedia", "Península de Yucatán"),
    ("wikipedia", "Henequén"),
    ("wikipedia", "Cráter de Chicxulub"),
    # Mérida
    ("wikipedia", "Mérida (Yucatán)"),
    ("wikipedia", "Paseo de Montejo"),
    ("wikipedia", "Catedral de Mérida (Yucatán)"),
    ("wikipedia", "Gran Museo del Mundo Maya"),
    # Zonas arqueológicas
    ("wikipedia", "Chichén Itzá"),
    ("wikipedia", "Uxmal"),
    ("wikipedia", "Ek Balam"),
    ("wikipedia", "Kabah"),
    ("wikipedia", "Labná"),
    ("wikipedia", "Dzibilchaltún"),
    ("wikipedia", "Mayapán"),
    ("wikipedia", "Estilo Puuc"),
    # Pueblos y costa
    ("wikipedia", "Izamal"),
    ("wikipedia", "Valladolid (Yucatán)"),
    ("wikipedia", "Celestún"),
    ("wikipedia", "Río Lagartos"),
    ("wikipedia", "Progreso (Yucatán)"),
    # Cenotes
    ("wikipedia", "Cenote"),
    ("wikipedia", "Cenote Zací"),
    ("wikipedia", "Cenote Ik Kil"),
    ("wikipedia", "Cuzamá"),
    ("wikipedia", "Homún"),
    # Comida
    ("wikipedia", "Gastronomía de Yucatán"),
    ("wikipedia", "Cochinita pibil"),
    ("wikipedia", "Panucho"),
    ("wikipedia", "Sopa de lima"),
    # Cultura y fiestas
    ("wikipedia", "Cultura maya"),
    ("wikipedia", "Idioma maya yucateco"),
    ("wikipedia", "Hanal Pixán"),
    ("wikipedia", "Calendario maya"),
    ("wikipedia", "Juego de pelota mesoamericano"),
    ("wikipedia", "Chaac"),
    ("wikipedia", "Kukulkán"),
    # Transporte
    ("wikipedia", "Tren Maya"),
    # Guías de viaje (prácticas: cómo llegar, seguridad, consejos)
    ("wikivoyage", "Yucatán"),
    ("wikivoyage", "Mérida (Yucatán)"),
    ("wikivoyage", "Valladolid (Yucatán)"),
    ("wikivoyage", "Chichén Itzá"),
    ("wikivoyage", "Uxmal"),
    ("wikivoyage", "Izamal"),
    ("wikivoyage", "Celestún"),
    ("wikivoyage", "Progreso"),
]

SKIP_SECTIONS = {
    "referencias", "notas", "notas y referencias", "enlaces externos", "véase también",
    "bibliografía", "referencias bibliográficas", "galería", "fuentes", "otros proyectos",
    "notas al pie", "lecturas adicionales", "vínculos externos",
}
_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def limpiar(extract: str, max_words: int) -> str:
    """Convierte los '== Título ==' de MediaWiki a '## Título', quita secciones sin contenido
    útil y corta en un límite de palabras, siempre al final de un párrafo."""
    out: list[str] = []
    words = 0
    skip_level: int | None = None
    for line in extract.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            level = len(m.group(1))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and m.group(2).strip().casefold() in SKIP_SECTIONS:
                skip_level = level
            if skip_level is None:
                out.append("#" * min(level, 6) + " " + m.group(2).strip())
            continue
        if skip_level is not None or not line.strip():
            if skip_level is None and out and out[-1] != "":
                out.append("")
            continue
        n = len(line.split())
        if words + n > max_words and words > 0:
            break
        words += n
        out.append(line.strip())
    while out and (out[-1] == "" or out[-1].startswith("#")):  # sin títulos huérfanos al final
        out.pop()
    text = "\n".join(out).strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def _get(client: httpx.Client, base: str, **params) -> dict:
    r = client.get(f"{base}/w/api.php", params={"format": "json", "formatversion": "2", **params})
    r.raise_for_status()
    return r.json()


def _extract(client: httpx.Client, base: str, title: str) -> tuple[str, str] | None:
    data = _get(client, base, action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing") or not pages[0].get("extract"):
        return None
    return pages[0]["title"], pages[0]["extract"]


def fetch_article(
    client: httpx.Client, base: str, query: str, allow_search_fallback: bool = False
) -> tuple[str, str, str | None]:
    """Devuelve (título real, texto, aviso). Por defecto exige coincidencia exacta."""
    found = _extract(client, base, query)
    warning = None
    if found is None and not allow_search_fallback:
        raise LookupError(
            f"No existe un artículo exacto para {query!r}. Corrige el título en ARTICLES; "
            "no se importó un resultado aproximado."
        )
    if found is None:
        hits = _get(client, base, action="query", list="search", srsearch=query, srlimit=1)
        results = hits.get("query", {}).get("search", [])
        if not results:
            raise LookupError(f"No encontré nada para {query!r}")
        found = _extract(client, base, results[0]["title"])
        if found is None:
            raise LookupError(f"El resultado de búsqueda para {query!r} no tiene texto")
        warning = (f"USÉ COINCIDENCIA APROXIMADA: {found[0]!r} para {query!r}. "
                   "Revisa que sea el artículo correcto antes de indexarlo.")
    title, text = found
    if re.search(r"puede referirse a|pueden referirse a", text[:400], re.IGNORECASE):
        raise LookupError(f"{title!r} es una página de desambiguación; ajusta el título en ARTICLES")
    return title, text, warning


def guardar(site: str, title: str, body: str, out_dir: Path) -> Path:
    base, label = SITES[site]
    url = f"{base}/wiki/{quote(title.replace(' ', '_'))}"
    header = (
        f"# {title}\n\n"
        f"Fuente: {label}, artículo «{title}» ({url}). Licencia CC BY-SA 4.0. "
        f"Texto descargado el {dt.date.today().isoformat()}.\n\n"
    )
    path = out_dir / f"{site}-{slugify(title)}.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(header + body + "\n", encoding="utf-8")
    return path


def run(
    articles, max_words: int, out_dir: Path, client: httpx.Client,
    pause: float = 0.5, allow_search_fallback: bool = False
) -> dict:
    ok, warnings, failed = [], [], []
    for site, query in articles:
        base, _ = SITES[site]
        try:
            title, extract, warn = fetch_article(client, base, query, allow_search_fallback=allow_search_fallback)
            body = limpiar(extract, max_words)
            if len(body.split()) < 80:
                raise LookupError("texto demasiado corto después de limpiar")
            path = guardar(site, title, body, out_dir)
            ok.append((path.name, len(body.split())))
            if warn:
                warnings.append(warn)
            print(f"  ✓ {path.name}  ({len(body.split())} palabras)")
        except (LookupError, httpx.HTTPError) as exc:
            failed.append((site, query, str(exc)))
            print(f"  ✗ {site}: {query} → {exc}")
        time.sleep(pause)
    return {"ok": ok, "warnings": warnings, "failed": failed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", choices=list(SITES), help="descargar solo de un sitio")
    ap.add_argument("--max-words", type=int, default=5000, help="límite de palabras por artículo (def. 5000)")
    ap.add_argument("--dry-run", action="store_true", help="solo listar")
    ap.add_argument("--permitir-coincidencias-aproximadas", action="store_true",
                    help="aceptar el primer resultado de búsqueda si no existe el título exacto; revisar todos los avisos")
    args = ap.parse_args()

    articles = [a for a in ARTICLES if not args.solo or a[0] == args.solo]
    if args.dry_run:
        for site, q in articles:
            print(f"{site}: {q}")
        return 0
    contact = (os.getenv("WIKIMEDIA_CONTACT") or "").strip()
    if not contact or "@" not in contact:
        print("Configura WIKIMEDIA_CONTACT con un correo de contacto real en .env antes de descargar.", file=sys.stderr)
        return 2
    user_agent = f"MiTierraYucatan/2.0 (proyecto escolar UADY; contacto: {contact})"
    print(f"Descargando {len(articles)} artículos a {OUT_DIR} …")
    with httpx.Client(headers={"User-Agent": user_agent}, timeout=30, follow_redirects=True) as client:
        res = run(articles, args.max_words, OUT_DIR, client,
                  allow_search_fallback=args.permitir_coincidencias_aproximadas)
    total = sum(w for _, w in res["ok"])
    print(f"\nListo: {len(res['ok'])} archivos, ≈ {total} palabras.")
    for w in res["warnings"]:
        print("  ⚠", w)
    for site, q, why in res["failed"]:
        print(f"  ✗ pendiente: {site}/{q}: {why}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
