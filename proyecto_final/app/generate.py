"""RAG directo: Gemini responde exclusivamente con fragmentos recuperados."""
from __future__ import annotations

from google.genai import types
import re

from app import config
from app.google_errors import call_with_retries
from app.store import Hit

NO_EVIDENCE = "SIN_EVIDENCIA"
ABSTAIN_MSG = "No tengo evidencia suficiente en la guía para responder esa pregunta."

PROMPT = """Eres Mi Tierra Yucatán, un asistente turístico de Yucatán, México.
Responde en español usando SOLO la evidencia numerada que aparece abajo.
Cita las afirmaciones importantes con [n]. No utilices conocimiento externo ni inventes
precios, horarios, cierres, fechas, rutas o servicios. Distingue hechos históricos de datos
operativos que pueden cambiar. Si la evidencia no responde la pregunta, responde exactamente:
{no_evidence}

Evidencia:
{evidence}

Pregunta: {question}
Respuesta:"""


def eligible_hits(hits: list[Hit], min_score: float | None = None) -> list[Hit]:
    threshold = config.MIN_SCORE if min_score is None else min_score
    return [hit for hit in hits if hit.score >= threshold]


def build_prompt(question: str, hits: list[Hit]) -> str:
    evidence = "\n".join(
        f"[{i}] ({h.source}; score={h.score:.3f}) {h.text}" for i, h in enumerate(hits, 1)
    )
    return PROMPT.format(no_evidence=NO_EVIDENCE, evidence=evidence, question=question)


def answer(question: str, hits: list[Hit], min_score: float | None = None) -> tuple[str, bool]:
    usable = eligible_hits(hits, min_score)
    if not usable:
        return ABSTAIN_MSG, True

    cli = config.client()
    resp = call_with_retries(
        lambda: cli.models.generate_content(
            model=config.GEN_MODEL,
            contents=build_prompt(question, usable),
            config=types.GenerateContentConfig(temperature=0.0),
        ),
        operation="generación RAG",
    )
    text = (getattr(resp, "text", None) or "").strip()
    if not text or text.upper().startswith(NO_EVIDENCE):
        return ABSTAIN_MSG, True
    if re.search(r"\b(no tengo evidencia suficiente|no hay evidencia suficiente|no se encuentra en la gu[ií]a|no aparece en la gu[ií]a)\b", text.casefold()):
        return ABSTAIN_MSG, True
    # Una respuesta RAG sin referencias numeradas no es auditable; no se presenta como respaldada.
    cited = {int(number) for number in re.findall(r"\[(\d+)\]", text)}
    valid = set(range(1, len(usable) + 1))
    if not cited or not cited.issubset(valid):
        return "No pude generar una respuesta con citas verificables de la guía. Reformula la pregunta o consulta otra fuente.", True
    return text, False
