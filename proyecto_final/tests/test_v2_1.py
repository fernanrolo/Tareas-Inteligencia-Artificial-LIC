"""Regresiones de la v2.1: comando de indexado, clasificación de errores y precios de referencia."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app.agent.runner import run_agent
from app.agent.tools import AgentContext, build_tools, buscar_lugar, load_lugares, run_tool
from app.google_errors import classify_google_error

from tests.test_offline import Scripted, api  # noqa: F401  (fixture de API y cerebro guionado)

ROOT = Path(__file__).resolve().parent.parent


# ---------- 1) el comando del README funciona ----------
def test_indexar_se_ejecuta_directamente_sin_pythonpath(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "GOOGLE_API_KEY", "GEMINI_API_KEY"}}
    env.update({"GOOGLE_API_KEY": "", "GEMINI_API_KEY": "", "CHROMA_DIR": str(tmp_path / "chroma"),
                "PYTHONDONTWRITEBYTECODE": "1"})
    out = subprocess.run([sys.executable, "scripts/indexar.py"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=120)
    text = out.stdout + out.stderr
    assert "ModuleNotFoundError" not in text, text   # antes fallaba con: No module named 'app'
    assert "GOOGLE_API_KEY" in text or "Falta" in text  # sin clave debe pedirla, no romperse por imports


def test_indexar_tambien_funciona_como_modulo(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH"}}
    env.update({"GOOGLE_API_KEY": "", "GEMINI_API_KEY": "", "CHROMA_DIR": str(tmp_path / "chroma")})
    out = subprocess.run([sys.executable, "-m", "scripts.indexar"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=120)
    assert "ModuleNotFoundError" not in out.stdout + out.stderr


# ---------- 2) los errores se clasifican por código, no por dígitos sueltos ----------
class _SdkError(Exception):
    def __init__(self, message, code=None, status=None):
        super().__init__(message)
        self.code, self.status = code, status


def test_503_con_429_dentro_de_un_id_sigue_siendo_503_reintentable():
    mapped = classify_google_error(Exception(
        "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'high demand. trace id 7142938'}}"))
    assert mapped.status_code == 503 and mapped.retryable


def test_500_con_404_dentro_de_un_id_no_es_modelo_no_encontrado():
    mapped = classify_google_error(Exception("500 INTERNAL. {'error': {'code': 500, 'message': 'id 140432'}}"))
    assert mapped.code == "google_ai_error"


def test_numero_429_dentro_de_otra_cifra_no_activa_la_cuota():
    mapped = classify_google_error(Exception(
        "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'high demand', 'details': 'retry 4290ms'}}"))
    assert mapped.status_code == 503


def test_se_usa_el_atributo_code_del_sdk_antes_que_el_texto():
    mapped = classify_google_error(_SdkError("mensaje con 429 y 404 y 401 dentro", code=503))
    assert mapped.status_code == 503 and mapped.retryable


def test_cuota_diaria_real_no_se_reintenta():
    mapped = classify_google_error(Exception(
        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Generate content requests per day limit "
        "exceeded on Free Tier.', 'status': 'RESOURCE_EXHAUSTED'}}"))
    assert mapped.status_code == 429 and mapped.code == "daily_quota_exceeded" and not mapped.retryable


def test_estado_sin_codigo_usa_el_texto_de_estado_del_sdk():
    mapped = classify_google_error(_SdkError("modelo saturado", status="UNAVAILABLE"))
    assert mapped.status_code == 503


# ---------- 3) precios: verificados vs. de referencia ----------
def _row(name):
    return next(r for r in load_lugares() if r["nombre"] == name)


def test_chichen_itza_esta_verificado_con_el_boleto_unico_2026():
    row = _row("Chichén Itzá")
    assert row["verificado"] == "si"
    assert (row["precio_extranjero_mxn"], row["precio_nacional_mxn"], row["precio_yucateco_mxn"]) == ("697", "310", "0")
    out = buscar_lugar("Chichén Itzá", load_lugares())
    assert "PRECIO DE REFERENCIA" not in out
    assert "$653" not in out.split("Nota:")[0] and "$295" not in out.split("Nota:")[0]  # cifras viejas fuera del importe vigente
    assert "ya NO aplican" in out  # la nota explica por qué no se usan $653/$295 ni $676/$303


def test_sitios_con_cuota_estatal_sin_confirmar_estan_como_referencia():
    for name in ("Uxmal", "Ek Balam", "Kabah"):
        row = _row(name)
        assert row["verificado"] == "referencia", name
        assert row["precio_alternativo"].strip(), f"{name} debe documentar la discrepancia"


def test_lugares_muestra_importe_con_aviso_y_alternativas():
    out = buscar_lugar("Uxmal", load_lugares())
    assert "PRECIO DE REFERENCIA" in out and "$269 MXN" in out and "$586 MXN" in out
    assert "$262" in out and "$566" in out  # valores de 2025 documentados como alternativa
    assert "pudo actualizarse" in out


def test_agente_calcula_con_referencia_y_agrega_aviso_determinista(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: consulto la tarifa\nAction: Lugares\nAction Input: Uxmal",
        "Thought: calculo\nAction: Calculadora\nAction Input: 2 * 269",
        "Thought: listo\nFinal Answer: Para dos visitantes nacionales el total es $538 MXN.",
    ])
    result = run_agent("¿Cuánto pagamos de entradas para 2 nacionales en Uxmal?", brain=brain)
    assert result.steps[1].observation == "538" and not result.abstained
    assert "538" in result.answer
    assert "de referencia" in result.answer and "taquilla" in result.answer  # aviso agregado por el código
    assert "$262" in result.answer                                          # y la discrepancia documentada


def test_precio_verificado_de_chichen_no_recibe_aviso_de_referencia(api):
    api.post("/ingest", data={"path": "data/docs"})
    brain = Scripted([
        "Thought: consulto\nAction: Lugares\nAction Input: Chichén Itzá",
        "Thought: calculo\nAction: Calculadora\nAction Input: 3 * 310",
        "Thought: listo\nFinal Answer: Para tres nacionales el total es $930 MXN.",
    ])
    result = run_agent("¿Cuánto pagamos de entradas para 3 nacionales en Chichén Itzá?", brain=brain)
    assert result.steps[1].observation == "930"
    assert "930" in result.answer and "de referencia" not in result.answer


def test_residentes_de_yucatan_en_chichen_entran_gratis_segun_la_fuente():
    out = buscar_lugar("Chichén Itzá", load_lugares())
    assert "residentes de Yucatán gratis" in out


def test_precio_sin_dato_bloquea_el_calculo():
    ctx = AgentContext()
    tools = build_tools(ctx, rows=load_lugares())
    out = run_tool(tools, "Lugares", "Acanceh para residentes de Yucatán")
    assert "residentes de Yucatán sin dato" in out and ctx.price_unverified
    assert "no puedo calcular" in run_tool(tools, "Calculadora", "3 * 80").casefold()


# ---------- 4) abstención del RAG directo: con o sin acento ----------
def test_abstencion_reconoce_guia_con_y_sin_acento(monkeypatch):
    from app import generate
    from app.store import Hit

    hit = Hit(id="a::0", source="a.md", title="A", index=0, text="texto", score=0.9, urls=())
    monkeypatch.setattr(generate.config, "client", lambda: object())
    for phrase in ("No se encuentra en la guía [1].", "No se encuentra en la guia [1].", "No aparece en la guía [1]."):
        class _Resp:
            text = phrase
        monkeypatch.setattr(generate, "call_with_retries", lambda fn, *a, **k: _Resp())
        answer, abstained = generate.answer("¿pregunta?", [hit], min_score=0.1)
        assert abstained is True and answer == generate.ABSTAIN_MSG, phrase  # mensaje de abstención, no el de "sin citas"


# ---------- 5) la UI distingue "API caída" de "consulta lenta" y no confunde errores ----------
def _ui_con_error(monkeypatch, exc):
    import httpx
    from streamlit.testing.v1 import AppTest

    def fake_request(method, url, **kw):
        if url.endswith("/health"):
            return httpx.Response(200, json={"status": "ok", "chunks": 81, "documents": 20, "cache_entries": 0, "api_key": True},
                                  request=httpx.Request(method, url))
        raise exc

    monkeypatch.setattr(httpx, "request", fake_request)
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    at.text_area[0].set_value("hola").run()
    [b for b in at.button if "Preguntar" in str(b.label)][0].click().run()
    return at


def test_ui_distingue_timeout_de_api_caida(monkeypatch):
    import httpx

    at = _ui_con_error(monkeypatch, httpx.ReadTimeout("timed out"))
    errors = " ".join(e.value for e in at.error)
    assert "sigue activa" in errors and "No pude conectar" not in errors
    assert not any("429" in c.value for c in at.caption)  # el aviso de cuota no aplica a un timeout


def test_ui_api_caida_dice_que_revise_uvicorn(monkeypatch):
    import httpx

    at = _ui_con_error(monkeypatch, httpx.ConnectError("refused"))
    assert "uvicorn" in " ".join(e.value for e in at.error)
