"""Pruebas sin red: se simulan Gemini y los embeddings, pero se usa la API real."""
from __future__ import annotations

import math
import re
import zlib

import pytest
from fastapi.testclient import TestClient

from app import config, embed, generate, store
from app.agent import parse as parse_mod
from app.agent.loop import Brain
from app.agent.runner import run_agent
from app.agent.tools import buscar_lugar, calculadora, load_lugares
from app.chunk import chunk_text
from app.google_errors import AIServiceError, call_with_retries, classify_google_error

DIM = 8192


def fake_vec(text: str) -> list[float]:
    """Bolsa de palabras hasheada y normalizada: palabras comunes elevan el coseno."""
    vector = [0.0] * DIM
    for word in re.findall(r"\w+", text.casefold()):
        if len(word) > 3:
            vector[zlib.crc32(word.encode()) % DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "CACHE_DB", config.CACHE_DIR / "responses.sqlite3")
    monkeypatch.setattr(config, "MIN_SCORE", 0.15)
    monkeypatch.setattr(embed, "embed_documents", lambda texts: [fake_vec(text) for text in texts])
    monkeypatch.setattr(embed, "embed_query", fake_vec)
    monkeypatch.setattr(
        generate,
        "answer",
        lambda question, hits, min_score=None: (
            ("No tengo evidencia suficiente en la guía para responder esa pregunta.", True)
            if not hits or hits[0].score < config.MIN_SCORE
            else (f"Respuesta basada en {hits[0].source} [1]", False)
        ),
    )
    store.reset_client()
    from app.main import app
    return TestClient(app)


class Scripted(Brain):
    def __init__(self, turns):
        self.turns = list(turns)

    def next_action(self, question, steps, prompt):
        if not self.turns:
            raise AssertionError("El agente solicitó más turnos de los preparados en la prueba")
        return self.turns.pop(0)


def test_chunking_overlap_y_ids():
    text = "# Título\n" + " ".join(f"p{i}" for i in range(600))
    chunks = chunk_text(text, "doc.md", size=250, overlap=50)
    assert chunks[0].title == "Título"
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].text.split()[-50:] == chunks[1].text.split()[:50]
    assert chunks[0].id == "doc.md::0"
    with pytest.raises(ValueError):
        chunk_text("a b c", "x.md", 10, 10)


def test_fuentes_del_chunk_se_conservan_desde_frontmatter_y_seccion():
    text = "---\ntitulo: Prueba\nfuente_principal: https://a.example/x\n---\n\n# Prueba\n\n" + "contenido " * 30
    text += "\n\n## Fuentes\n1. INAH: https://b.example/y\n"
    chunks = chunk_text(text, "test.md", 250, 50)
    assert chunks[0].urls == ("https://b.example/y", "https://a.example/x")


def test_calculadora_segura_y_limitada():
    assert calculadora("3 * (295 + 150)") == "1335"
    assert calculadora("10 / 4") == "2.5"
    assert calculadora("__import__('os')").startswith("Error")
    assert calculadora("2 ** 100") .startswith("Error")
    assert calculadora("1 / 0").startswith("Error")
    assert calculadora("1" * 120).startswith("Error")


def test_lugares_solo_entrega_datos_operativos_validos():
    rows = load_lugares()
    assert len(rows) >= 10
    chichen = buscar_lugar("chichen itza", rows)
    assert "Chichén Itzá" in chichen
    assert "extranjeros $697 MXN" in chichen
    assert "nacionales $310 MXN" in chichen
    assert "residentes de Yucatán gratis" in chichen
    assert "PRECIO DE REFERENCIA" not in chichen  # Chichén Itzá ya está verificado
    assert "consultado" in chichen or "consulta" in chichen

    uxmal = buscar_lugar("Uxmal", rows)
    assert "extranjeros $586 MXN" in uxmal and "nacionales $269 MXN" in uxmal
    assert "PRECIO DE REFERENCIA" in uxmal

    izamal = buscar_lugar("izamal", rows)
    assert "gratis" in izamal

    dzibil = buscar_lugar("Dzibilchaltún", rows)
    assert "nacionales $105 MXN" in dzibil
    assert "extranjeros $105 MXN" in dzibil
    assert "08:00-16:00" in dzibil

    cuza = buscar_lugar("Cuzamá", rows)
    assert "ESTADO NO CONFIRMADO" in cuza
    assert "no proporcionar horario ni precio" in cuza
    assert "$" not in cuza

    mayapan = buscar_lugar("Mayapán", rows)
    assert "NO RECOMENDAR" in mayapan
    assert "no hay reapertura confirmada" in mayapan
    assert "$" not in mayapan

    lotun = buscar_lugar("Loltún", rows)
    assert "temporalmente cerrada según el INAH" in lotun
    assert "$" not in lotun
    assert buscar_lugar("Tokio", rows).startswith("No hay datos")



def test_alias_cuzama_se_reconoce_como_dato_no_confirmado():
    rows = load_lugares()
    result = buscar_lugar("¿Cuánto cuesta entrar al cenote de Cuzamá?", rows)
    assert "Cenotes de Cuzamá" in result
    assert "ESTADO NO CONFIRMADO" in result
    assert "$" not in result
    assert calculadora("3 * 150") == "450"



def test_herramienta_no_calcula_con_cenote_generico_sin_tarifa():
    from app.agent.tools import AgentContext, build_tools, run_tool
    ctx = AgentContext()
    tools = build_tools(ctx)
    observation = run_tool(tools, "Lugares", "Quiero visitar Chichén Itzá y un cenote con tres amigos")
    assert "Chichén Itzá" in observation
    assert ctx.price_unverified is True
    calculation = run_tool(tools, "Calculadora", "3 * 310")
    assert "no confirmado" in calculation.casefold()


def test_clasificacion_de_errores_de_google():
    daily = classify_google_error(Exception("429 RESOURCE_EXHAUSTED: generate content requests per day limit exceeded"))
    assert daily.status_code == 429
    assert daily.code == "daily_quota_exceeded"
    assert daily.retryable is False

    overloaded = classify_google_error(Exception("503 UNAVAILABLE: model overloaded"))
    assert overloaded.status_code == 503
    assert overloaded.retryable is True
    assert classify_google_error(Exception("502 Bad Gateway")).retryable is True
    assert classify_google_error(Exception("504 Gateway Timeout")).retryable is True

    denied = classify_google_error(Exception("403 PERMISSION_DENIED"))
    assert denied.status_code == 403


def test_reintento_solo_para_503(monkeypatch):
    calls = {"count": 0}
    sleeps = []
    monkeypatch.setattr(config, "RETRY_ATTEMPTS", 3)
    monkeypatch.setattr(config, "RETRY_BASE_DELAY", 0.01)
    monkeypatch.setattr("app.google_errors.time.sleep", lambda seconds: sleeps.append(seconds))

    def flaky():
        calls["count"] += 1
        if calls["count"] == 1:
            raise Exception("503 SERVICE UNAVAILABLE")
        return "ok"

    assert call_with_retries(flaky) == "ok"
    assert calls["count"] == 2 and sleeps == [0.01]

    def quota():
        raise Exception("429 RESOURCE_EXHAUSTED per day")

    with pytest.raises(AIServiceError) as error:
        call_with_retries(quota)
    assert error.value.status_code == 429
    assert len(sleeps) == 1



def test_generacion_rag_exige_citas_validas(monkeypatch):
    from app.store import Hit

    class FakeResponse:
        def __init__(self, text):
            self.text = text

    class FakeModels:
        def __init__(self, text):
            self.text = text

        def generate_content(self, **kwargs):
            return FakeResponse(self.text)

    class FakeClient:
        def __init__(self, text):
            self.models = FakeModels(text)

    hit = Hit(id="doc::0", source="doc.md", title="Documento", index=0, text="Texto con evidencia", score=0.9, urls=("https://example.org/fuente",))
    monkeypatch.setattr(config, "client", lambda: FakeClient("La evidencia respalda esta afirmación [1]."))
    answer, abstained = generate.answer("pregunta", [hit])
    assert not abstained and "[1]" in answer

    monkeypatch.setattr(config, "client", lambda: FakeClient("Esta respuesta no incluye una cita."))
    answer, abstained = generate.answer("pregunta", [hit])
    assert abstained and "citas verificables" in answer

    monkeypatch.setattr(config, "client", lambda: FakeClient("Respuesta con una cita inexistente [2]."))
    answer, abstained = generate.answer("pregunta", [hit])
    assert abstained and "citas verificables" in answer

    monkeypatch.setattr(config, "client", lambda: FakeClient("SIN_EVIDENCIA"))
    answer, abstained = generate.answer("pregunta", [hit])
    assert abstained and answer == generate.ABSTAIN_MSG


def test_tarifa_dominical_no_se_calcula_con_cuota_estatal_ambigua():
    from app.agent.runner import _required_tools
    from app.agent.tools import AgentContext, build_tools, run_tool
    rows = load_lugares()
    assert _required_tools("¿Cuánto pagamos 3 nacionales el domingo en Chichén Itzá?", rows) == ["Lugares"]
    ctx = AgentContext()
    tools = build_tools(ctx, rows=rows)
    observation = run_tool(tools, "Lugares", "Chichén Itzá domingo para nacionales")
    assert "no confirma que también se elimine la cuota estatal" in observation
    assert ctx.price_unverified is True
    assert "no puedo calcular" in run_tool(tools, "Calculadora", "3 * 310").casefold()


def test_health_ingest_persistencia_y_sincronizacion(api, tmp_path, monkeypatch):
    assert api.get("/health").json()["chunks"] == 0
    response = api.post("/ingest", data={"path": "data/docs"})
    assert response.status_code == 200
    body = response.json()
    assert body["documents"] >= 15 and body["chunks"] >= body["documents"]
    assert body["total_chunks"] == body["chunks"]

    again = api.post("/ingest", data={"path": "data/docs"}).json()
    assert again["total_chunks"] == body["total_chunks"]

    # Reemplaza un archivo del índice por menos contenido y garantiza la poda de fragmentos viejos.
    long_doc = "# Documento de prueba\n" + "palabra " * 900
    from app import ingest as ingest_mod
    ingest_mod.ingest_docs([("prueba_sync.md", long_doc)])
    before = store.count()
    ingest_mod.ingest_docs([("prueba_sync.md", "# Documento de prueba\ntexto corto")])
    after = store.count()
    assert after < before

    store.reset_client()
    assert api.get("/health").json()["chunks"] == after


def test_ingest_validaciones(api):
    assert api.post("/ingest").status_code == 400
    assert api.post("/ingest", data={"path": "../.."}).status_code == 400
    response = api.post("/ingest", files=[("files", ("x.pdf", b"%PDF", "application/pdf"))])
    assert response.status_code == 400


def test_query_con_citas_abstencion_y_cache(api, monkeypatch):
    api.post("/ingest", data={"path": "data/docs"})
    calls = {"count": 0}
    original = generate.answer

    def counted(*args, **kwargs):
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(generate, "answer", counted)
    first = api.post("/query", json={"question": "cochinita pibil achiote hoja de platano"}).json()
    assert first["abstained"] is False and first["citations"]
    assert first["citations"][0]["source"] == "gastronomia.md"
    assert first["cache_hit"] is False

    second = api.post("/query", json={"question": "cochinita pibil achiote hoja de platano"}).json()
    assert second["cache_hit"] is True
    assert calls["count"] == 1

    refreshed = api.post("/query", json={"question": "cochinita pibil achiote hoja de platano", "force_refresh": True}).json()
    assert refreshed["cache_hit"] is False
    assert calls["count"] == 2

    outside = api.post("/query", json={"question": "zzzz qqqq xxxx wwww"}).json()
    assert outside["abstained"] is True
    assert api.post("/query", json={"question": "   "}).status_code == 400



def test_cache_fingerprint_cambia_si_se_modifica_el_indice(api):
    from app import cache as cache_mod, ingest as ingest_mod
    api.post("/ingest", data={"path": "data/docs"})
    key_before = cache_mod.make_key("rag", "pregunta sobre yucatan")
    ingest_mod.ingest_docs([("subido_desde_ui.md", "# Documento nuevo\n" + "contenido adicional " * 80)])
    key_after = cache_mod.make_key("rag", "pregunta sobre yucatan")
    assert key_before != key_after


def test_query_indice_vacio_no_da_500(api):
    response = api.post("/query", json={"question": "hola mundo"})
    assert response.status_code == 200 and response.json()["abstained"] is True


def test_parse_react():
    action = parse_mod.parse("Thought: busco\nAction: BuscarGuia\nAction Input: cenotes")
    assert action.action == "BuscarGuia" and action.action_input == "cenotes" and not action.done
    final = parse_mod.parse("Thought: listo\nFinal Answer: hola")
    assert final.done and final.final_answer == "hola"


def test_agente_usa_lugares_y_calculadora(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: consultaré la tarifa\nAction: Lugares\nAction Input: Chichén Itzá",
        "Thought: calcularé el total\nAction: Calculadora\nAction Input: 3 * 310",
        "Thought: ya tengo la respuesta\nFinal Answer: Para tres visitantes nacionales, el total calculado es $930 MXN, sujeto a confirmación de la tarifa."
    ])
    result = run_agent("¿Cuánto pagamos de entradas para 3 nacionales en Chichén Itzá?", brain=brain)
    assert [step.action for step in result.steps[:2]] == ["Lugares", "Calculadora"]
    assert result.steps[1].observation == "930"
    assert not result.abstained and "930" in result.answer




def test_calculo_de_grupo_sin_categoria_pide_aclaracion_y_no_asume_tarifa(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: consultare la tabla\nAction: Lugares\nAction Input: Chichén Itzá",
        "Thought: necesito la categoría del visitante\nFinal Answer: Chichén Itzá tiene diferentes precios.",
    ])
    result = run_agent("Somos 3 personas, ¿cuánto pagamos en Chichén Itzá?", brain=brain)
    assert result.steps[0].action == "Lugares"
    assert not result.abstained
    assert "nacionales mexicanos, extranjeros o residentes de Yucatán" in result.answer
    assert "$" not in result.answer


def test_gentilicio_yucateco_no_se_interpreta_como_residencia():
    from app.agent.runner import _visitor_category_key, _required_tools
    rows = load_lugares()
    assert _visitor_category_key("Somos tres yucatecos") is None
    assert _visitor_category_key("Somos 3 residentes de Yucatán") == "precio_yucateco_mxn"
    assert _visitor_category_key("Somos 3 mexicanos de México") == "precio_nacional_mxn"
    assert _required_tools("Somos 3 yucatecos, ¿cuánto pagamos en Chichén Itzá?", rows) == ["Lugares"]

def test_politica_de_herramientas_exige_lugar_antes_de_calcular_y_nacionalidad():
    from app.agent.runner import _required_tools
    rows = load_lugares()
    assert _required_tools("¿Cuánto pagamos para 3 nacionales en Chichén Itzá?", rows) == ["Lugares", "Calculadora"]
    assert _required_tools("¿Cuánto pagamos para 3 personas en Chichén Itzá?", rows) == ["Lugares"]
    assert _required_tools("¿Cuánto cuesta el cenote de Cuzamá?", rows) == ["Lugares"]
    assert _required_tools("¿Puedo visitar un cenote mañana?", rows) == ["Lugares", "BuscarGuia"]
    assert _required_tools("Somos 3 personas y queremos conocer Chichén Itzá", rows) == ["BuscarGuia"]
    assert _required_tools("Quiero visitar Chichén Itzá y un cenote con tres amigos, ¿qué debo considerar?", rows) == ["Lugares", "BuscarGuia"]



def test_agente_no_calcula_antes_de_consultar_lugares(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: calcularé primero\nAction: Calculadora\nAction Input: 3 * 310",
        "Thought: usaré el precio consultado\nAction: Calculadora\nAction Input: 3 * 310",
        "Thought: termino\nFinal Answer: Para tres visitantes nacionales, el total es $930 MXN según los componentes de la ficha consultada [1]."
    ])
    result = run_agent("¿Cuánto pagamos para 3 nacionales en Chichén Itzá?", brain=brain)
    assert result.steps[0].action == "Lugares"
    assert result.steps[1].action == "Calculadora"
    assert result.steps[1].observation == "930"


def test_agente_obliga_busqueda_operativa_para_mayapan(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: comprobaré el acceso\nAction: Lugares\nAction Input: Mayapán",
        "Thought: no hay confirmación de reapertura\nFinal Answer: No hay confirmación fiable de que Mayapán haya reabierto. No lo recomiendo como visita disponible; confirma con el Centro INAH Yucatán."
    ])
    result = run_agent("¿Puedo visitar Mayapán mañana?", brain=brain)
    assert result.steps[0].action == "Lugares"
    assert "NO RECOMENDAR" in result.steps[0].observation
    assert "no hay confirmación" in result.answer.casefold()



def test_agente_bloquea_afirmacion_de_apertura_no_confirmada(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: revisaré el estado\nAction: Lugares\nAction Input: Mayapán",
        "Thought: responderé\nFinal Answer: Mayapán está abierta y se puede visitar mañana."
    ])
    result = run_agent("¿Puedo visitar Mayapán mañana?", brain=brain)
    assert result.abstained is True
    assert "no puedo confirmar" in result.answer.casefold()
    assert "está abierta" not in result.answer.casefold()


def test_agente_se_abstiene_sin_evidencia(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: revisaré la tabla\nAction: Lugares\nAction Input: vuelo a Tokio",
        "Thought: buscaré evidencia en la guía\nAction: BuscarGuia\nAction Input: vuelos internacionales a Tokio precios",
        "Thought: no hay evidencia\nFinal Answer: Tokio está a varias horas de vuelo desde Mérida."
    ])
    result = run_agent("¿Cuánto cuesta un vuelo de Mérida a Tokio?", brain=brain)
    assert result.abstained is True and result.hits == []
    assert result.answer.startswith("No tengo evidencia suficiente")


def test_agente_forza_busqueda_y_estado_operativo_en_recomendaciones(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: consultaré la guía\nAction: BuscarGuia\nAction Input: destinos y atractivos de Yucatán para visitantes",
        "Thought: ya tengo opciones\nFinal Answer: Puedo recomendar varios destinos [1].",
        "Thought: revisaré cuáles tienen estado registrado\nFinal Answer: Se pueden conocer Mérida, Uxmal y Valladolid [1]."
    ])
    result = run_agent("Recomiéndame lugares para visitar", brain=brain)
    assert result.steps[0].action == "BuscarGuia"
    assert result.steps[1].action == "Lugares"
    assert result.steps[1].action_input == "todos"
    assert "no hay reapertura confirmada" in result.steps[1].observation
    assert result.hits and "Mérida" in result.answer


def test_agente_formato_invalido_no_revienta(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "esto no es ReAct",
        "Thought: buscaré la guía\nAction: BuscarGuia\nAction Input: destinos y atractivos de Yucatán para visitantes",
        "Thought: respondo\nFinal Answer: Puedo ayudarte con información turística de Yucatán [1]."
    ])
    result = run_agent("¿Qué lugares puedo visitar en Yucatán?", brain=brain)
    assert result.answer.startswith("Puedo ayudarte")
    assert result.steps[0].action == "Error de formato"


def test_agente_incompleto_no_se_presenta_como_respuesta(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted(["Thought: voy a consultar\nAction: BuscarGuia\nAction Input: rutas turísticas de Yucatán"])
    result = run_agent("¿Qué rutas turísticas hay?", max_steps=1, brain=brain)
    assert result.incomplete is True
    assert result.abstained is True


def test_endpoint_agent_sin_clave_da_503(api, monkeypatch):
    api.post("/ingest", data={"path": "data/docs"})
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = api.post("/agent", json={"question": "hola"})
    assert response.status_code == 503
    assert "GOOGLE_API_KEY" in response.json()["detail"]


def test_guardia_no_confunde_una_negacion_con_disponibilidad_positiva():
    from app.agent.runner import _claims_positive_availability
    assert not _claims_positive_availability("No se puede visitar Mayapán con el estado operativo actual.")
    assert _claims_positive_availability("Chichén Itzá está abierta según la ficha del INAH.")


def test_categoria_especial_no_usa_tarifa_general_ni_calculadora():
    from app.agent.runner import _required_tools
    from app.agent.tools import AgentContext, build_tools, run_tool

    rows = load_lugares()
    question = "¿Cuánto cuesta Uxmal para un estudiante mexicano?"
    assert _required_tools(question, rows) == ["Lugares"]
    ctx = AgentContext()
    tools = build_tools(ctx, rows=rows)
    observation = run_tool(tools, "Lugares", "Uxmal estudiante mexicano")
    assert "categoría especial" in observation.casefold()
    assert ctx.price_unverified is True
    result = run_tool(tools, "Calculadora", "1 * 269")
    assert "no confirmado" in result.casefold()


def test_tarifa_dominical_no_se_calcula_en_todos_los_sitios_con_beneficio():
    from app.agent.runner import _required_tools
    from app.agent.tools import AgentContext, build_tools, run_tool

    rows = load_lugares()
    for place in ("Chichén Itzá", "Ek Balam", "Kabah", "Dzibilchaltún"):
        question = f"¿Cuánto cuesta {place} para nacionales el domingo?"
        assert "Calculadora" not in _required_tools(question, rows)
        ctx = AgentContext()
        tools = build_tools(ctx, rows=rows)
        run_tool(tools, "Lugares", f"{place} domingo nacionales")
        assert ctx.price_unverified is True
        assert "no puedo calcular" in run_tool(tools, "Calculadora", "3 * 100").casefold()


def test_error_permanente_no_se_reintenta(monkeypatch):
    from app.google_errors import AIServiceError
    monkeypatch.setattr(config, "RETRY_ATTEMPTS", 3)
    calls = {"count": 0}

    def permanent():
        calls["count"] += 1
        raise Exception("400 INVALID_ARGUMENT: malformed request")

    with pytest.raises(AIServiceError) as error:
        call_with_retries(permanent)
    assert error.value.retryable is False
    assert calls["count"] == 1


def test_categoria_nino_no_asume_tarifa_general():
    from app.agent.tools import AgentContext, build_tools, run_tool
    ctx = AgentContext()
    tools = build_tools(ctx)
    result = run_tool(tools, "Lugares", "Chichén Itzá para un niño mexicano")
    assert "categoría especial" in result.casefold()
    assert ctx.price_unverified is True
    assert "no puedo calcular" in run_tool(tools, "Calculadora", "1 * 295").casefold()


def test_recomendaciones_recuperan_fuentes_diversas(monkeypatch):
    from app.agent.tools import AgentContext, buscar_guia
    from app.store import Hit

    captured = {}
    hits = [
        Hit(id="a1", source="merida.md", title="Mérida", index=0, text="Mérida", score=.9),
        Hit(id="a2", source="merida.md", title="Mérida", index=1, text="Santa Lucía", score=.89),
        Hit(id="b1", source="uxmal.md", title="Uxmal", index=0, text="Uxmal", score=.86),
        Hit(id="c1", source="valladolid.md", title="Valladolid", index=0, text="Valladolid", score=.82),
        Hit(id="d1", source="celestun.md", title="Celestún", index=0, text="Celestún", score=.80),
    ]

    monkeypatch.setattr("app.agent.tools.embed.embed_query", lambda query: captured.setdefault("query", query))
    def fake_query(vector, top_k):
        captured["top_k"] = top_k
        return hits
    monkeypatch.setattr("app.agent.tools.store.query", fake_query)
    monkeypatch.setattr(config, "TOP_K", 4)
    ctx = AgentContext()
    result = buscar_guia("Recomiéndame lugares para visitar", ctx)
    assert captured["top_k"] >= 12
    assert "Chichén Itzá" in captured["query"] and "Celestún" in captured["query"]
    assert len(ctx.hits) == 4
    assert len({hit.source for hit in ctx.hits}) == 4
    assert all(f"[{i}]" in result for i in range(1, 5))


def test_precios_y_estado_muestran_fuentes_separadas():
    rows = load_lugares()
    result = buscar_lugar("Chichén Itzá", rows)
    assert "Fuente del estado: https://www.yucatan.gob.mx/saladeprensa/ver_nota.php?id=11173" in result
    assert "Fuente de horario/tarifa: INAH, ficha oficial https://www.inah.gob.mx/zonas/146-zona-arqueologica-de-chichen-itza" in result


def test_totales_de_varios_sitios_solo_se_calculan_con_categoria_explicita():
    from app.agent.runner import _required_tools
    rows = load_lugares()
    assert _required_tools(
        "¿Cuánto pagamos 3 nacionales en Chichén Itzá y Uxmal?", rows
    ) == ["Lugares", "Calculadora"]
    assert _required_tools(
        "¿Cuánto pagamos 3 personas en Chichén Itzá y Uxmal?", rows
    ) == ["Lugares"]


def test_total_de_cenote_sin_precio_no_pide_nacionalidad_ni_calcula(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: revisaré el registro del lugar\nAction: Lugares\nAction Input: Cenotes de Cuzamá",
        "Thought: no hay tarifa confirmada\nFinal Answer: No hay precio confirmado para Cuzamá."
    ])
    result = run_agent(
        "Somos 3 personas, ¿cuánto cuesta visitar los cenotes de Cuzamá?", brain=brain
    )
    assert result.abstained is True
    assert "no puedo calcular un total confiable" in result.answer.casefold()
    assert "¿son visitantes nacionales" not in result.answer.casefold()


def test_categoria_yucateca_sin_importe_no_usa_tarifa_general():
    from app.agent.tools import AgentContext, build_tools, run_tool
    ctx = AgentContext()
    tools = build_tools(ctx)
    observation = run_tool(tools, "Lugares", "Acanceh para residentes de Yucatán")
    assert "residentes de Yucatán sin dato" in observation
    assert ctx.price_unverified is True
    assert "no puedo calcular" in run_tool(tools, "Calculadora", "3 * 80").casefold()


def test_agente_incompleto_no_se_guarda_en_cache(api, monkeypatch):
    from app import cache as cache_mod
    from app.agent import runner as runner_mod
    from app.agent.runner import AgentResult

    api.post("/ingest", data={"path": "data/docs"})
    monkeypatch.setattr(
        runner_mod,
        "run_agent",
        lambda question, max_steps=None: AgentResult(
            answer="No pude completar", steps=[], hits=[], abstained=True, incomplete=True
        ),
    )
    question = "¿Qué rutas puedo visitar en Yucatán?"
    response = api.post("/agent", json={"question": question})
    assert response.status_code == 200
    assert response.json()["incomplete"] is True
    key = cache_mod.make_key("agent", f"{question}|max_steps={config.MAX_STEPS}", include_places=True)
    assert cache_mod.get(key) is None
