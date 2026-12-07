"""API FastAPI: /health, /ingest, /query (RAG directo) y /agent (agente ReAct + RAG)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import cache, config, embed, generate, ingest as ingest_mod, store
from app.config import MissingKey
from app.google_errors import AIServiceError, classify_google_error

app = FastAPI(
    title="Mi Tierra Yucatán",
    description="Asistente turístico de Yucatán con RAG, ChromaDB, Google AI y agente ReAct.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED = ingest_mod.ALLOWED
EMPTY_INDEX_MSG = "El índice está vacío. Indexa los documentos primero (POST /ingest)."


@app.exception_handler(AIServiceError)
async def _google_error(_: Request, exc: AIServiceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": exc.code, "retryable": exc.retryable},
    )


@app.exception_handler(MissingKey)
async def _missing_key(_: Request, exc: MissingKey):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# ---------- modelos ----------
class Citation(BaseModel):
    n: int
    id: str
    source: str
    title: str
    text: str
    score: float
    urls: list[str] = Field(default_factory=list)


class QueryIn(BaseModel):
    question: str = Field(min_length=1, examples=["¿Qué platillos típicos debo probar en Mérida?"])
    top_k: int | None = Field(default=None, ge=1, le=10)
    force_refresh: bool = False


class QueryOut(BaseModel):
    answer: str
    citations: list[Citation]
    abstained: bool
    cache_hit: bool = False


class AgentIn(BaseModel):
    question: str = Field(min_length=1)
    max_steps: int | None = Field(default=None, ge=1, le=10)
    force_refresh: bool = False


class StepOut(BaseModel):
    thought: str
    action: str | None = None
    action_input: str | None = None
    observation: str | None = None


class AgentOut(BaseModel):
    answer: str
    steps: list[StepOut]
    citations: list[Citation]
    abstained: bool
    cache_hit: bool = False
    incomplete: bool = False


def _citations(hits) -> list[Citation]:
    return [
        Citation(n=i, id=h.id, source=h.source, title=h.title, text=h.text, score=h.score, urls=list(h.urls))
        for i, h in enumerate(hits, 1)
    ]


# ---------- endpoints ----------
@app.get("/health")
def health():
    try:
        return {"status": "ok", "chroma": True, "chunks": store.count(), "documents": (len(list(config.DOCS_DIR.glob("*.md"))) + len(list(config.DOCS_DIR.glob("*.txt")))) if config.DOCS_DIR.exists() else 0, "cache_entries": cache.count(), "api_key": bool(config.api_key())}
    except Exception as exc:  # Chroma inaccesible
        return {"status": "degraded", "chroma": False, "error": str(exc), "api_key": bool(config.api_key())}


@app.post("/ingest")
async def ingest(
    files: list[UploadFile] = File(default=[]),
    path: str | None = Form(default=None, description="Carpeta dentro del proyecto, p. ej. data/docs"),
):
    """Recibe archivos (.md/.txt) y/o una carpeta del proyecto; los parte, incrusta e indexa."""
    docs: list[tuple[str, str]] = []
    skipped: list[str] = []
    uploaded_count = 0
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in ALLOWED:
            skipped.append(name)
            continue
        raw = await f.read()
        if len(raw) > 2_000_000:
            skipped.append(f"{name} (supera 2 MB)")
            continue
        docs.append((name, raw.decode("utf-8", errors="replace")))
        uploaded_count += 1
    if path:
        folder = (config.ROOT / path).resolve()
        if config.ROOT not in folder.parents and folder != config.ROOT:
            raise HTTPException(400, "La ruta debe estar dentro del proyecto.")
        if not folder.is_dir():
            raise HTTPException(400, f"No existe la carpeta {path!r}.")
        docs += ingest_mod.read_folder(folder)
    if not docs:
        raise HTTPException(400, "No hay documentos .md o .txt para indexar." + (f" Omitidos: {skipped}" if skipped else ""))

    if not any(text.strip() for _, text in docs):
        raise HTTPException(400, "Los documentos están vacíos.")
    try:
        # Una indexación exclusiva de data/docs sincroniza también los documentos eliminados.
        result = ingest_mod.ingest_docs(docs, sync_all=bool(path and uploaded_count == 0))
    except (MissingKey, AIServiceError):
        raise
    except Exception as exc:
        mapped = classify_google_error(exc)
        raise mapped from exc
    return {**result, "skipped": skipped}


@app.post("/query", response_model=QueryOut)
def query(body: QueryIn):
    """RAG directo: recupera top-k, genera con Gemini solo con esa evidencia o se abstiene."""
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "La pregunta está en blanco.")
    if store.count() == 0:
        return QueryOut(answer=EMPTY_INDEX_MSG, citations=[], abstained=True)
    key = cache.make_key("rag", f"{question}|top_k={body.top_k or config.TOP_K}", include_places=False)
    if not body.force_refresh:
        cached = cache.get(key)
        if cached is not None:
            cached["cache_hit"] = True
            return QueryOut(**cached)
    try:
        raw_hits = store.query(embed.embed_query(question), body.top_k or config.TOP_K)
        hits = generate.eligible_hits(raw_hits)
        text, abstained = generate.answer(question, hits)
    except (MissingKey, AIServiceError):
        raise
    except Exception as exc:
        raise classify_google_error(exc) from exc
    payload = QueryOut(answer=text, citations=_citations(hits), abstained=abstained).model_dump()
    cache.set_value(key, payload, cache.ttl_for_question(question))
    return QueryOut(**payload)


@app.post("/agent", response_model=AgentOut)
def agent(body: AgentIn):
    """Agente ReAct: decide si usar BuscarGuia (RAG), Lugares (CSV) o Calculadora."""
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "La pregunta está en blanco.")
    if store.count() == 0:
        return AgentOut(answer=EMPTY_INDEX_MSG, steps=[], citations=[], abstained=True)
    from app.agent.runner import run_agent

    key = cache.make_key("agent", f"{question}|max_steps={body.max_steps or config.MAX_STEPS}", include_places=True)
    if not body.force_refresh:
        cached = cache.get(key)
        if cached is not None:
            cached["cache_hit"] = True
            return AgentOut(**cached)
    try:
        result = run_agent(question, body.max_steps)
    except (MissingKey, AIServiceError):
        raise
    except Exception as exc:
        raise classify_google_error(exc) from exc
    payload = AgentOut(
        answer=result.answer,
        steps=[StepOut(thought=s.thought, action=s.action, action_input=s.action_input, observation=s.observation) for s in result.steps],
        citations=_citations(result.hits),
        abstained=result.abstained,
        incomplete=result.incomplete,
    ).model_dump()
    # No almacenar ejecuciones incompletas: al repetir la pregunta se debe poder reintentar.
    if not result.incomplete:
        cache.set_value(key, payload, cache.ttl_for_question(question))
    return AgentOut(**payload)
