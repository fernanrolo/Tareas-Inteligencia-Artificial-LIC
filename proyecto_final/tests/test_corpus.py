"""Pruebas del descargador de corpus con respuestas simuladas de la API de MediaWiki (sin red)."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import descargar_corpus as dc  # noqa: E402

TEXTO = (
    "Uxmal es una ciudad maya del estilo Puuc. " * 40 + "\n\n"
    "== Historia ==\n" + "Fue construida entre los siglos VII y X. " * 40 + "\n\n"
    "=== Descubrimiento ===\n" + "Fue descrita por viajeros del siglo XIX. " * 40 + "\n\n"
    "== Véase también ==\nOtro artículo\nOtro más\n\n"
    "== Referencias ==\n1. Algo\n2. Otra cosa\n\n"
    "== Edificios ==\n" + "La Pirámide del Adivino es el edificio principal. " * 40
)


def handler(request: httpx.Request) -> httpx.Response:
    q = dict(request.url.params)
    if q.get("list") == "search":
        return httpx.Response(200, json={"query": {"search": [{"title": "Uxmal"}]}})
    title = q.get("titles", "")
    if title == "Uxmal":
        return httpx.Response(200, json={"query": {"pages": [{"title": "Uxmal", "extract": TEXTO}]}})
    if title == "Yucatán":
        return httpx.Response(200, json={"query": {"pages": [{"title": "Yucatán", "extract": "Yucatán puede referirse a: " + "x " * 100}]}})
    return httpx.Response(200, json={"query": {"pages": [{"title": title, "missing": True}]}})


@pytest.fixture()
def client():
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        yield c


def test_slugify():
    assert dc.slugify("Mérida (Yucatán)") == "merida-yucatan"
    assert dc.slugify("Chichén Itzá") == "chichen-itza"


def test_limpiar_quita_secciones_y_convierte_titulos():
    out = dc.limpiar(TEXTO, max_words=10_000)
    assert "## Historia" in out and "### Descubrimiento" in out and "## Edificios" in out
    assert "Véase también" not in out and "Referencias" not in out and "Algo" not in out
    assert "Pirámide del Adivino" in out  # lo que va después de las secciones omitidas se conserva


def test_limpiar_respeta_limite_de_palabras():
    out = dc.limpiar(TEXTO, max_words=300)
    assert len(out.split()) <= 320  # 300 + encabezados
    assert not out.endswith("==")


def test_fetch_titulo_exacto(client):
    title, text, warn = dc.fetch_article(client, "https://es.wikipedia.org", "Uxmal")
    assert title == "Uxmal" and warn is None and "Puuc" in text


def test_fetch_no_usa_busqueda_aproximada_por_defecto(client):
    with pytest.raises(LookupError, match="no se importó un resultado aproximado"):
        dc.fetch_article(client, "https://es.wikipedia.org", "Uxmal zona arqueologica")


def test_fetch_con_busqueda_aproximada_exige_opt_in_y_avisa(client):
    title, _, warn = dc.fetch_article(
        client, "https://es.wikipedia.org", "Uxmal zona arqueologica", allow_search_fallback=True
    )
    assert title == "Uxmal" and warn and "COINCIDENCIA APROXIMADA" in warn


def test_desambiguacion_se_rechaza(client):
    with pytest.raises(LookupError):
        dc.fetch_article(client, "https://es.wikipedia.org", "Yucatán")


def test_run_guarda_archivos_con_atribucion(client, tmp_path):
    res = dc.run([("wikipedia", "Uxmal"), ("wikipedia", "Yucatán")], 5000, tmp_path, client, pause=0)
    assert len(res["ok"]) == 1 and len(res["failed"]) == 1
    f = tmp_path / "wikipedia-uxmal.md"
    txt = f.read_text(encoding="utf-8")
    assert txt.startswith("# Uxmal") and "CC BY-SA 4.0" in txt and "es.wikipedia.org/wiki/Uxmal" in txt


def test_lista_de_articulos_valida():
    assert len(dc.ARTICLES) >= 40
    assert all(site in dc.SITES for site, _ in dc.ARTICLES)
    assert len({a for a in dc.ARTICLES}) == len(dc.ARTICLES)  # sin duplicados
