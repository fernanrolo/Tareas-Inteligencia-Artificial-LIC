"""Integridad del corpus, fuentes y política de sitios operativos. Sin red."""
from __future__ import annotations

import re
from pathlib import Path

from app import config
from app.agent.tools import buscar_lugar, load_lugares
from app.chunk import chunk_text, split_front_matter, strip_non_content

DOCS = sorted(config.DOCS_DIR.glob("*.md"))


def test_front_matter_y_secciones_meta_no_se_indexan():
    text = (
        "---\ntitulo: Prueba\nfuentes_principales: https://a.example/x\n---\n\n# Prueba\n\n## 1. Contenido\n"
        + "palabra " * 100 + "\n\n## Preguntas para el asistente\n- ¿Algo?\n\n"
        "## Respuesta recomendada\nResponde así\n\n## Fuentes\n1. INAH. https://b.example/y.\n"
    )
    meta, body = split_front_matter(text)
    assert meta["titulo"] == "Prueba" and body.startswith("# Prueba")
    content, urls = strip_non_content(body)
    assert "Preguntas" not in content and "Responde así" not in content and "INAH." not in content
    chunks = chunk_text(text, "p.md", 250, 50)
    assert all("---" not in chunk.text and "fuentes_principales" not in chunk.text for chunk in chunks)
    assert chunks[0].urls == ("https://b.example/y", "https://a.example/x")


def test_corpus_tamano_y_estructura():
    assert len(DOCS) >= 18
    total = sum(len(path.read_text(encoding="utf-8").split()) for path in DOCS)
    assert total >= 14_000, total
    chunks = [chunk for path in DOCS for chunk in chunk_text(path.read_text(encoding="utf-8"), path.name, config.CHUNK_WORDS, config.CHUNK_OVERLAP)]
    assert len(chunks) >= 65
    for path in DOCS:
        text = path.read_text(encoding="utf-8")
        assert re.search(r"^# .+", text, re.M), f"{path.name} sin título"
        assert "## Fuentes" in text, f"{path.name} sin sección de fuentes"
        assert re.search(r"https?://\S+", text.split("## Fuentes", 1)[1]), f"{path.name} sin URL verificable"
        assert not re.search(r"images\.openai|oaicite|\bINAH \+1\b|Claude Slides", text)


def test_todos_los_documentos_tienen_fuentes_y_fecha():
    for path in DOCS:
        text = path.read_text(encoding="utf-8")
        assert any(marker in text for marker in ("fecha_actualizacion:", "ultima_verificacion_operativa:", "fecha_de_revision:")), path.name


def test_fechas_y_estados_de_sitios_cerrados_no_ofrecen_tarifas():
    rows = load_lugares()
    for name in ("Mayapán", "Grutas de Loltún", "Grutas de Balamcanché"):
        response = buscar_lugar(name, rows)
        assert "NO RECOMENDAR" in response
        assert "no proporcionar horario ni precio" in response
        assert "$" not in response


def test_lugares_sin_verificar_no_se_presentan_como_abiertos():
    rows = load_lugares()
    for name in ("Cenote Zací", "Cenote Ik Kil", "Cenotes de Cuzamá", "Gran Museo del Mundo Maya"):
        response = buscar_lugar(name, rows)
        assert "ESTADO NO CONFIRMADO" in response
        assert "NO RECOMENDAR" in response
        assert "$" not in response


def test_tarifas_oficiales_y_componentes_documentados():
    rows = {row["nombre"]: row for row in load_lugares()}
    # Chichén Itzá: Boleto Único INAH-AAFY vigente desde el 27-abr-2026 (INAH $105 + AAFY $205/$592)
    assert rows["Chichén Itzá"]["precio_nacional_mxn"] == "310"
    assert rows["Chichén Itzá"]["precio_extranjero_mxn"] == "697"
    assert rows["Chichén Itzá"]["precio_yucateco_mxn"] == "0"
    assert rows["Chichén Itzá"]["verificado"] == "si"
    assert "inah.gob.mx" in rows["Chichén Itzá"]["fuente"] and rows["Chichén Itzá"]["fecha_consulta"] == "2026-12-06"
    # Sitios cuya cuota estatal pudo actualizarse después de enero: referencia con alternativa documentada
    for name, nat, ext in (("Uxmal", "269", "586"), ("Ek Balam", "237", "691"), ("Kabah", "249", "636")):
        assert rows[name]["precio_nacional_mxn"] == nat and rows[name]["precio_extranjero_mxn"] == ext, name
        assert rows[name]["verificado"] == "referencia", name
        assert rows[name]["precio_alternativo"].strip(), f"{name} debe documentar la discrepancia"
    assert rows["Dzibilchaltún"]["precio_nacional_mxn"] == "105"
    assert rows["Dzibilchaltún"]["precio_extranjero_mxn"] == "105"
    for name in ("Zona arqueológica de Izamal", "Acanceh", "Dzibilchaltún"):
        assert rows[name]["fuente"].startswith("https://lugares.inah.gob.mx/")
        assert rows[name]["fecha_consulta"] == "2026-12-05"


def test_cada_documento_tiene_fuentes_en_metadata_o_section():
    for path in DOCS:
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text, path.name, config.CHUNK_WORDS, config.CHUNK_OVERLAP)
        assert chunks
        urls = chunks[0].urls
        assert urls, f"{path.name} no conserva URLs como metadatos de cita"


def test_mayapan_referencia_ficha_actual_y_conflicto_documentado():
    text = (config.DOCS_DIR / "mayapan.md").read_text(encoding="utf-8")
    assert "https://lugares.inah.gob.mx/es/node/5788" in text
    assert "no había fecha definida de reapertura" in text or "no había fecha definida" in text
    assert "no garantiza el ingreso" in text
    assert "contradicción entre el directorio institucional" in text
    assert "node/4439" not in text


def test_chichen_reapertura_por_catvi_y_fuente_de_serie_inicial_diferenciada():
    rows = {row["nombre"]: row for row in load_lugares()}
    chichen = rows["Chichén Itzá"]
    assert chichen["estado_operativo"] == "abierta_segun_inah"
    assert "id=11173" in chichen["fuente_estado"]
    assert "CATVI" in chichen["notas"]
    doc = (config.DOCS_DIR / "chichen-itza.md").read_text(encoding="utf-8")
    assert "1 de junio de 2026" in doc
    assert "Grupo Serie Inicial" in doc
