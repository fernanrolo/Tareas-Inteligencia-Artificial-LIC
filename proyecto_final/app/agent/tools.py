"""Herramientas del agente: BuscarGuia (RAG), Lugares (CSV) y Calculadora."""

from __future__ import annotations

import ast
import csv
import math
import operator
import re
import unicodedata
from dataclasses import dataclass, field

from app import config, embed, store
from app.store import Hit

NO_EVIDENCE = "SIN_EVIDENCIA"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: object  # Callable[[str], str]


@dataclass
class AgentContext:
    """Estado de UNA pregunta: qué chunks se recuperaron y si hubo evidencia."""

    hits: list[Hit] = field(default_factory=list)  # el chunk [n] es hits[n-1]
    searched: bool = False
    evidence: bool = False  # algún chunk superó MIN_SCORE
    place_found: bool = False  # Lugares encontró un registro, aunque no haya precio confirmado
    price_unverified: bool = False
    availability_unverified: bool = False
    closed_sites: list[str] = field(default_factory=list)
    price_reference: bool = False  # algún precio usado es de referencia (fuentes en discrepancia)
    reference_notes: list[str] = field(default_factory=list)


# ---------- Calculadora segura ----------
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_EXPR_LEN = 100
_MAX_NODES = 30
_MAX_ABS_VALUE = 1_000_000_000_000
_MAX_EXPONENT = 12


def calculadora(expression: str) -> str:
    text = expression.strip().rstrip("=").strip().replace(",", "")
    if not text:
        return "Error de calculadora: expresión vacía."
    if len(text) > _MAX_EXPR_LEN:
        return "Error de calculadora: la expresión es demasiado larga."
    try:
        node = ast.parse(text, mode="eval").body
        if sum(1 for _ in ast.walk(node)) > _MAX_NODES:
            raise ValueError("demasiadas operaciones")
        value = _eval(node)
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"Error de calculadora: {exc}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "Error de calculadora: resultado no finito."
        value = int(value) if value.is_integer() else round(value, 2)
    return str(value)


def _bounded(value: int | float) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("solo se permiten números")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("resultado no finito")
    if abs(value) > _MAX_ABS_VALUE:
        raise ValueError("resultado excede el límite permitido")
    return value


def _eval(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _bounded(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval(node.left)
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"el exponente no puede superar {_MAX_EXPONENT}")
        return _bounded(_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _bounded(_UNARY[type(node.op)](_eval(node.operand)))
    raise ValueError("solo números y + - * / ** % ( )")


# ---------- Lugares (CSV) ----------
def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in text if unicodedata.category(c) != "Mn").strip()


def load_lugares(path=None) -> list[dict]:
    with open(path or config.LUGARES_CSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _money(value: str | None) -> str:
    value = (value or "").strip()
    if not value:
        return "sin dato"
    return "gratis" if value == "0" else f"${value} MXN"


_OK_STATES = {"abierta_verificada", "abierta_segun_inah"}
# verificado: "si" = fuente institucional respalda el importe; "referencia" = hay un importe pero las
# fuentes consultadas NO coinciden (se muestra con aviso y se puede calcular); otro valor = sin importe.
_PRICE_USABLE = {"si", "referencia"}
_STATE_TEXT = {
    "reapertura_no_confirmada": "no hay reapertura confirmada",
    "temporalmente_cerrada_inah": "temporalmente cerrada según el INAH",
    "cerrada": "cerrada",
    "estado_por_confirmar": "estado de apertura por confirmar",
    "sin_verificar": "estado de apertura sin verificar",
}


def _row_aliases(row: dict) -> list[str]:
    values = [str(row.get("nombre", ""))]
    values.extend(part.strip() for part in str(row.get("alias", "")).split(";") if part.strip())
    return [_norm(value) for value in values if value]


def buscar_lugar(query: str, rows: list[dict]) -> str:
    q = _norm(query)
    if q in {"", "todos", "lista", "listar", "*"}:
        lines = ["Resumen operativo del catálogo (sin precios ni horarios):"]
        for row in rows:
            state = (row.get("estado_operativo") or "estado_por_confirmar").strip().casefold()
            date = (row.get("fecha_estado") or row.get("fecha_consulta") or "sin fecha").strip()
            source = (row.get("fuente_estado") or row.get("fuente") or "Fuente no registrada").strip()
            if state in _OK_STATES:
                description = "abierta según ficha institucional consultada"
            else:
                description = _STATE_TEXT.get(state, state.replace("_", " "))
            lines.append(f"- {row['nombre']}: {description} ({date}). Fuente: {source}")
        lines.append("Este resumen no sustituye una confirmación del día de la visita. No incluye tarifas ni horarios.")
        return "\n".join(lines)
    found = [r for r in rows if any(q in alias or alias in q for alias in _row_aliases(r) if alias)]
    if not found:
        return f"No hay datos de {query!r}. Lugares registrados: " + ", ".join(r["nombre"] for r in rows)

    lines: list[str] = []
    for r in found:
        state = (r.get("estado_operativo") or "estado_por_confirmar").strip().casefold()
        head = f"{r['nombre']} ({r.get('tipo', 'lugar turístico')}, {r.get('municipio', 'Yucatán')})"
        status_source = (r.get("fuente_estado") or r.get("fuente") or "Fuente de estado no registrada").strip()
        price_source = (r.get("fuente") or r.get("fuente_estado") or "Fuente de tarifa no registrada").strip()
        status_date = (r.get("fecha_estado") or "sin fecha").strip()
        price_date = (r.get("fecha_consulta") or "sin fecha").strip()
        note = f" Nota: {r['notas']}" if (r.get("notas") or "").strip() else ""

        if state not in _OK_STATES:
            human = _STATE_TEXT.get(state, state.replace("_", " "))
            lines.append(
                f"{head}: NO RECOMENDAR COMO VISITA DISPONIBLE. ESTADO NO CONFIRMADO: {human} "
                f"(consulta registrada: {status_date}). No asumir que está abierto; no proporcionar horario ni precio. "
                f"Confirmar con la autoridad o administración correspondiente. Fuente del estado: {status_source}.{note}"
            )
            continue

        verified = (r.get("verificado") or "no").strip().casefold()
        horario = (r.get("horario") or "").strip() or "sin horario confirmado"
        duration = (r.get("duracion_visita_horas") or "").strip()
        duration_text = f" duración aproximada {duration} h (estimación del equipo)." if duration else ""
        if verified in _PRICE_USABLE:
            prices = (
                f"entrada por persona: extranjeros {_money(r.get('precio_extranjero_mxn'))}, "
                f"nacionales {_money(r.get('precio_nacional_mxn'))}, "
                f"residentes de Yucatán {_money(r.get('precio_yucateco_mxn'))}."
            )
            if verified == "referencia":
                alt = (r.get("precio_alternativo") or "").strip()
                prices = (
                    "PRECIO DE REFERENCIA (las fuentes consultadas no coinciden): " + prices
                    + (f" Otras fuentes reportan: {alt}." if alt else "")
                    + " Presenta el importe como referencia, menciona la discrepancia y recomienda confirmar en taquilla."
                )
        else:
            prices = "precio no confirmado; no se proporciona un importe."

        lines.append(
            f"{head}: estado: abierta según ficha institucional (consulta: {status_date}); "
            f"horario publicado: {horario}; {prices} {duration_text} "
            f"Fuente del estado: {status_source}. Fuente de horario/tarifa: {price_source}. "
            f"Fecha de consulta de precios: {price_date}."
            f"{note}"
        )
    return "\n".join(lines)


# ---------- RAG como herramienta ----------
def _is_broad_recommendation(query: str) -> bool:
    q = _norm(query)
    return bool(re.search(
        r"\b(recomiend|lugares para visitar|destinos para visitar|que visitar|que conocer|"
        r"primera visita|primer viaje|atractivos turisticos)\b", q
    ))


def _diversify_sources(hits: list[Hit], limit: int) -> list[Hit]:
    """Prioriza un fragmento por documento antes de repetir una fuente."""
    selected: list[Hit] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.source not in seen:
            selected.append(hit)
            seen.add(hit.source)
            if len(selected) >= limit:
                return selected
    for hit in hits:
        if hit not in selected:
            selected.append(hit)
            if len(selected) >= limit:
                break
    return selected


def buscar_guia(query: str, ctx: AgentContext) -> str:
    ctx.searched = True
    broad = _is_broad_recommendation(query)
    retrieval_query = query
    candidate_k = config.TOP_K
    if broad:
        # Amplía las consultas generales para recuperar destinos distintos, sin afirmar que
        # estén abiertos: la disponibilidad siempre se valida en la herramienta Lugares.
        retrieval_query = (
            f"{query}. Destinos, atractivos y experiencias de Yucatán: Mérida, Chichén Itzá, "
            "Uxmal, Izamal, Valladolid, Ek Balam, Dzibilchaltún, Maní, Celestún y Ría Lagartos. "
            "Patrimonio arqueológico, ciudades coloniales, gastronomía, naturaleza y cultura."
        )
        candidate_k = max(config.TOP_K * 5, 20)
    hits = store.query(embed.embed_query(retrieval_query), candidate_k)
    good = [h for h in hits if h.score >= config.MIN_SCORE]
    if broad:
        good = _diversify_sources(good, config.TOP_K)
    if not good:
        return f"{NO_EVIDENCE}: ningún fragmento de la guía se parece a esa consulta."
    ctx.evidence = True
    start = len(ctx.hits)
    ctx.hits.extend(good)
    return "\n".join(f"[{start + i}] ({h.source}) {h.text}" for i, h in enumerate(good, 1))


def _requested_price_column(query: str) -> str | None:
    q = _norm(query)
    if re.search(r"\bresidentes? de yucatan\b", q):
        return "precio_yucateco_mxn"
    if re.search(r"\b(extranjer[oa]s?|internacionales?)\b", q):
        return "precio_extranjero_mxn"
    if re.search(r"\b(nacionales?|mexican[oa]s?|de mexico)\b", q):
        return "precio_nacional_mxn"
    return None


def build_tools(ctx: AgentContext, rows: list[dict] | None = None) -> tuple[Tool, ...]:
    lugares = rows if rows is not None else load_lugares()

    def _lugares(q: str) -> str:
        result = buscar_lugar(q, lugares)
        normalized_query = _norm(q)
        all_statuses = normalized_query in {"", "todos", "lista", "listar", "*"}
        if all_statuses:
            # En una recomendación general se consulta el catálogo completo, pero no se
            # bloquea toda la respuesta por el hecho de que haya otros sitios desconocidos.
            # El agente debe filtrar los candidatos usando el estado de cada fila.
            ctx.place_found = bool(lugares)
            return result
        matched_rows = [
            row for row in lugares
            if any(alias and (alias in normalized_query or normalized_query in alias) for alias in _row_aliases(row))
        ]
        if matched_rows:
            ctx.place_found = True
            # Fallo seguro: un estado distinto de los explícitamente abiertos no puede
            # convertirse en disponibilidad positiva, aunque Gemini interprete mal la observación.
            states = {(row.get("estado_operativo") or "estado_por_confirmar").strip().casefold()
                      for row in matched_rows}
            for row in matched_rows:
                state = (row.get("estado_operativo") or "estado_por_confirmar").strip().casefold()
                if state in {"temporalmente_cerrada_inah", "cerrada"}:
                    name = row.get("nombre", "el sitio")
                    if name not in ctx.closed_sites:
                        ctx.closed_sites.append(name)
            if any(state in {"reapertura_no_confirmada", "estado_por_confirmar", "sin_verificar"}
                   for state in states):
                ctx.availability_unverified = True
            if any(state not in _OK_STATES for state in states):
                ctx.price_unverified = True
            # Una fila abierta puede tener precio vacío o no verificado. En ese caso tampoco
            # se permite que el modelo invente un total usando una cifra externa.
            if any((row.get("verificado") or "no").strip().casefold() not in _PRICE_USABLE
                   for row in matched_rows):
                ctx.price_unverified = True
            for row in matched_rows:
                if (row.get("verificado") or "").strip().casefold() == "referencia":
                    ctx.price_reference = True
                    alt = (row.get("precio_alternativo") or "").strip()
                    note = f"{row.get('nombre', 'el sitio')}: {alt}" if alt else str(row.get("nombre", "el sitio"))
                    if note not in ctx.reference_notes:
                        ctx.reference_notes.append(note)
            requested_column = _requested_price_column(normalized_query)
            if requested_column and any(not (row.get(requested_column) or "").strip()
                                        for row in matched_rows):
                ctx.price_unverified = True
        else:
            # Si el usuario pide un dato operativo de un lugar no registrado, no tratarlo como validado.
            ctx.price_unverified = True
            ctx.availability_unverified = True
        asks_generic_cenote = bool(re.search(r"\bcenotes?\b", normalized_query))
        has_specific_cenote = any((row.get("tipo") or "").casefold() == "cenote" for row in matched_rows)
        if "domingo" in normalized_query and any(
            "gratuidad dominical" in (row.get("notas") or "").casefold()
            or "domingos gratis" in (row.get("notas") or "").casefold()
            for row in matched_rows
        ):
            ctx.price_unverified = True
            result += ("\nLa ficha indica gratuidad dominical para la cuota federal o el componente INAH, "
                      "pero no confirma que también se elimine la cuota estatal/CULTUR. "
                      "No calcular un total dominical sin confirmación de taquilla.")
        # Algunas fichas publican beneficios para estudiantes, docentes, INAPAM o menores,
        # pero el CSV no desglosa el monto individual. Nunca calcularlos con la tarifa general.
        asks_special_category = bool(re.search(
            r"\b(estudiantes?|alumnos?|profesores?|docentes?|inapam|adultos? mayores?|"
            r"tercera edad|menores?(?: de 13 años)?|nin[oa]s?|infantes?)\b", normalized_query
        ))
        special_benefits_without_amount = any(
            re.search(r"\b(estudiantes?|profesores?|inapam|menores? de 13 años)\b",
                      (row.get("notas") or "").casefold())
            for row in matched_rows
        )
        if asks_special_category and special_benefits_without_amount:
            ctx.price_unverified = True
            result += ("\nLa ficha menciona beneficios o gratuidades para una categoría especial, "
                       "pero la tabla no contiene el importe exacto de esa categoría. No calcular "
                       "el total con la tarifa general; confirmar requisitos y monto en taquilla.")
        if asks_generic_cenote and not has_specific_cenote:
            ctx.price_unverified = True
            ctx.availability_unverified = True
            result += "\nNo se identificó un cenote específico en la tabla. No hay tarifa ni disponibilidad confirmada para un operador concreto; no calcular un total."
        if ("precio no confirmado" in result.casefold()
                or "no se proporciona un importe" in result.casefold()
                or "estado no confirmado" in result.casefold()
                or "no recomendar" in result.casefold()):
            ctx.price_unverified = True
        if ("estado no confirmado" in result.casefold() or "no recomendar" in result.casefold()) and not ctx.closed_sites:
            ctx.availability_unverified = True
        return result

    def _calculator(expression: str) -> str:
        if ctx.price_unverified:
            return "No puedo calcular un total con un precio o estado no confirmado. Confirma primero el dato operativo."
        return calculadora(expression)

    return (
        Tool(
            "BuscarGuia",
            "Busca en la guía turística (RAG): historia, qué visitar, gastronomía, cultura, "
            "clima y transporte de Yucatán. Action Input es la consulta en español. "
            "Devuelve fragmentos numerados [n]; cítalos. Si responde SIN_EVIDENCIA, no hay datos.",
            lambda q: buscar_guia(q, ctx),
        ),
        Tool(
            "Lugares",
            "Tabla de lugares con ESTADO de apertura, precio de entrada por persona (extranjeros, nacionales y residentes de Yucatán), horario y duración. "
            "Action Input es el nombre del lugar (o 'todos' para obtener el estado resumido del catálogo, sin precios ni horarios).",
            _lugares,
        ),
        Tool(
            "Calculadora",
            "Aritmética para presupuestos. Action Input es una expresión como 3 * (600 + 150).",
            _calculator,
        ),
    )


def run_tool(tools: tuple[Tool, ...], name: str, tool_input: str) -> str:
    wanted = name.strip().casefold()
    for tool in tools:
        if tool.name.casefold() == wanted:
            try:
                return str(tool.run(tool_input))
            except Exception as exc:  # una herramienta rota no debe tumbar al agente
                return f"Error en {tool.name}: {exc}"
    return f"Herramienta {name!r} desconocida. Disponibles: [{', '.join(t.name for t in tools)}]."
