"""Ejecuta ReAct, aplica la política de herramientas y arma el resultado de la API."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app import config
from app.agent.loop import Brain, Step, run_react
from app.agent.parse import parse
from app.agent.tools import AgentContext, build_tools, load_lugares, _row_aliases
from app.store import Hit

NO_FINAL = "No pude completar la respuesta dentro del límite de pasos. Reformula la pregunta o divídela en dos consultas."


@dataclass
class AgentResult:
    answer: str
    steps: list[Step]
    hits: list[Hit]
    abstained: bool
    incomplete: bool = False


class ToolPolicyBrain(Brain):
    """Obliga a consultar herramientas antes de emitir una respuesta factual."""
    def __init__(self, inner: Brain, question: str, rows: list[dict]):
        self.inner = inner
        self.question = question
        self.broad_recommendation = bool(re.search(
            r"\b(recomiend|lugares para visitar|destinos para visitar|que visitar|que conocer|"
            r"primera visita|primer viaje|atractivos turisticos)\b", _normalize(question)
        ))
        self.required = _required_tools(question, rows)

    def next_action(self, question: str, steps: list[Step], prompt: str) -> str:
        raw = self.inner.next_action(question, steps, prompt)
        try:
            decision = parse(raw)
        except ValueError:
            return raw
        if not decision.done:
            # Evita calcular un total de entrada antes de leer el precio vigente de Lugares.
            if decision.action == "Calculadora" and "Calculadora" in self.required:
                already_checked = any(step.action == "Lugares" for step in steps)
                if not already_checked:
                    return ("Thought: Primero comprobaré el precio y el estado del lugar.\n"
                            f"Action: Lugares\nAction Input: {self.question}")
            return raw
        used = {step.action for step in steps if step.action}
        missing = [name for name in self.required if name not in used]
        if not missing:
            return raw
        tool = missing[0]
        if tool == "BuscarGuia":
            why = "Consultaré la guía para respaldar la respuesta."
        elif tool == "Lugares":
            why = "Comprobaré el estado y los datos del lugar en la tabla."
        else:
            why = "Haré el cálculo con los datos ya consultados."
        tool_input = "todos" if tool == "Lugares" and self.broad_recommendation else self.question
        return f"Thought: {why}\nAction: {tool}\nAction Input: {tool_input}"


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFD", text.casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def _visitor_category_key(question: str) -> str | None:
    """Obtiene una categoría explícita; nunca infiere residencia por gentilicio."""
    q = _normalize(question)
    if re.search(r"\bresidentes? de yucatan\b", q):
        return "precio_yucateco_mxn"
    if re.search(r"\b(extranjer[oa]s?|internacionales?)\b", q):
        return "precio_extranjero_mxn"
    if re.search(r"\b(nacional(?:es)?|mexican[oa]s?|de mexico)\b", q):
        return "precio_nacional_mxn"
    return None


def _asks_group_total(question: str) -> bool:
    """Detecta una intención monetaria grupal, no solo que el usuario vaya acompañado."""
    q = _normalize(question)
    money_intent = bool(re.search(
        r"\b(precio|precios|cuanto cuesta|cuanto pag(?:o|amos|aria|ariamos)?|cuanto gast(?:o|amos|aria|ariamos)?|presupuesto|total|"
        r"costo|coste|tarifa|entrada|entradas|gastar|pagariamos)\b", q
    ))
    group = bool(re.search(
        r"\b(para [0-9]+ (?:personas|nacionales|mexicanos|visitantes)|[0-9]+ (?:personas|nacionales|mexicanos|visitantes)|"
        r"somos [0-9]+|con [0-9]+ amigos)\b", q
    ) or re.search(r"\b(uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez) (personas|visitantes|amigos|adultos)\b", q))
    return money_intent and group


def _required_tools(question: str, rows: list[dict]) -> list[str]:
    """Fuerza el uso de la fuente adecuada antes de cerrar una respuesta factual."""
    q = _normalize(question)
    known_place_mentioned = any(
        alias and (alias in q or q in alias)
        for row in rows for alias in _row_aliases(row)
    )

    asks_operational = bool(re.search(
        r"\b(precio|precios|cuanto cuesta|cuanto costaria|cuanto pag(?:o|amos|aria|ariamos)?|"
        r"presupuesto|gastar|gastariamos|entrada(?:s)?|tarifa(?:s)?|horario(?:s)?|"
        r"abiert[oa]s?|cerrad[oa]s?|reapertura|disponible|manana|hoy|"
        r"esta abierto|esta cerrad[oa]|costo|coste)\b", q
    ) or (
        bool(re.search(r"\b(puedo ir|puedo visitar|es posible visitar)\b", q))
        and (known_place_mentioned or bool(re.search(r"\b(hoy|manana|ahora|actualmente|esta semana|este domingo)\b", q)))
    ))
    asks_trip_details = bool(
        known_place_mentioned
        and re.search(r"\b(quiero ir|quiero visitar|planeo visitar|planear|itinerario|ruta)\b", q)
        and re.search(r"\b(cenote|varios lugares|dos lugares|otros destinos|otra zona)\b", q)
    )
    asks_operational = asks_operational or asks_trip_details
    broad_recommendation = bool(re.search(
        r"\b(recomiend|lugares para visitar|destinos para visitar|que visitar|que conocer|"
        r"primera visita|primer viaje|atractivos turisticos)\b", q
    ))
    asks_context_too = bool(re.search(
        r"\b(recomiend|que debo saber|que debo considerar|que puedo hacer|historia|explica|itinerario|que conocer|consejos|informacion|que visitar|lugares para visitar)\b", q
    ))
    asks_total = _asks_group_total(question)

    if broad_recommendation:
        # RAG aporta descripciones; Lugares filtra candidatos por estado operativo.
        return ["BuscarGuia", "Lugares"]

    required: list[str] = []
    if asks_operational:
        # También se consulta si el sitio no está en el CSV: la herramienta devolverá que no hay registro.
        required.append("Lugares")
        broad_trip = bool(re.search(
            r"\b(varios|varias|dos lugares|otros lugares|otro sitio|otra zona)\b|"
            r"\b(y un cenote|y cenotes|ademas.{0,30}cenote)\b", q
        ))
        if asks_total and known_place_mentioned and not broad_trip:
            matched = [
                row for row in rows
                if any(alias and alias in q for alias in _row_aliases(row))
            ]
            nationality_key = _visitor_category_key(question)
            sunday_component_ambiguous = "domingo" in q and any(
                "gratuidad dominical" in (row.get("notas") or "").casefold()
                or "domingos gratis" in (row.get("notas") or "").casefold()
                for row in matched
            )
            asks_special_category = bool(re.search(
                r"\b(estudiantes?|alumnos?|profesores?|docentes?|inapam|adultos? mayores?|"
                r"tercera edad|menores?(?: de 13 años)?|nin[oa]s?|infantes?)\b", q
            ))
            if (matched and nationality_key and not sunday_component_ambiguous
                    and not asks_special_category and all(
                (row.get("verificado") or "").strip().casefold() in {"si", "referencia"}
                and (row.get("estado_operativo") or "").strip().casefold() in {"abierta_verificada", "abierta_segun_inah"}
                and (row.get(nationality_key) or "").strip()
                for row in matched
            )):
                required.append("Calculadora")
        if asks_context_too or not known_place_mentioned:
            required.append("BuscarGuia")
        return required

    return ["BuscarGuia"]



_MONEY = re.compile(r"(?:\$\s?\d|\b\d[\d,.]*\s?(?:MXN|pesos?)\b)", re.IGNORECASE)


def _reference_disclosure(ctx: AgentContext) -> str:
    """Aviso determinista: no depende de que Gemini recuerde mencionar la discrepancia."""
    detail = " ".join(f"{note}." if not note.endswith(".") else note for note in ctx.reference_notes)
    return (
        "\n\nNota sobre los precios: los importes son de referencia porque las fuentes consultadas no coinciden. "
        + (detail + " " if detail else "")
        + "Confirma el precio vigente en la taquilla oficial o con el INAH antes de presupuestar."
    )


def _claims_positive_availability(answer: str) -> bool:
    text = _normalize(answer)
    positive = bool(re.search(
        r"\b(esta abierto|esta abierta|se puede visitar|puedes visitar|puede visitarse|"
        r"es visitable|esta disponible|se encuentra abierto|se encuentra abierta|"
        r"recibe visitantes|recibe turistas|puedes ingresar|se puede ingresar|"
        r"esta abierto al publico|esta habilitad[oa]|esta operando|se encuentra en operacion|"
        r"puedes ir|es posible acceder)\b", text
    ))
    negative = bool(re.search(
        r"\b(no hay confirmacion|no se puede confirmar|no esta confirmado|"
        r"no se puede visitar|no se puede ingresar|no lo recomiendo|no debe visitarse|"
        r"no se recomienda|temporalmente cerrad[oa]|no esta abierto|no esta abierta|"
        r"reapertura no confirmada|sin confirmar|acceso cerrado|permanece cerrad[oa])\b", text
    ))
    return positive and not negative


def run_agent(question: str, max_steps: int | None = None, brain: Brain | None = None) -> AgentResult:
    if brain is None:
        from app.agent.brain import GeminiBrain
        brain = GeminiBrain()
    ctx = AgentContext()
    rows = load_lugares()
    tools = build_tools(ctx, rows=rows)
    guarded = ToolPolicyBrain(brain, question, rows)
    trace = run_react(question, tools, guarded, max_steps or config.MAX_STEPS)
    incomplete = trace.answer is None
    answer = trace.answer or NO_FINAL
    no_supported_evidence = ctx.searched and not ctx.evidence and not ctx.place_found
    abstained = incomplete or no_supported_evidence
    normalized_question = _normalize(question)
    matched_for_total = [
        row for row in rows
        if any(alias and alias in normalized_question for alias in _row_aliases(row))
    ]
    is_combined_trip = bool(re.search(r"\b(y un cenote|y cenotes|ademas.{0,30}cenote|varios lugares)\b", normalized_question))
    asks_total_without_category = (
        _asks_group_total(question)
        and _visitor_category_key(question) is None
        and not is_combined_trip
        and bool(matched_for_total)
        and all(
            row.get("verificado", "no").strip().casefold() in {"si", "referencia"}
            and row.get("estado_operativo", "").strip().casefold() in {"abierta_verificada", "abierta_segun_inah"}
            for row in matched_for_total
        )
    )
    if asks_total_without_category and not incomplete:
        answer = (
            "Para calcular correctamente el total necesito saber qué tarifa corresponde al grupo: "
            "¿son visitantes nacionales mexicanos, extranjeros o residentes de Yucatán? "
            "No asumiré una categoría por ustedes. La tabla de lugares muestra tarifas distintas "
            "y algunas exenciones requieren acreditar la residencia."
        )
        abstained = False
    elif no_supported_evidence and not incomplete:
        answer = "No tengo evidencia suficiente en la guía ni en la tabla de lugares para responder esa pregunta."
    elif ctx.closed_sites and _claims_positive_availability(answer):
        closed_names = ", ".join(ctx.closed_sites)
        answer = (f"La tabla operativa registra {closed_names} como temporalmente cerrada. "
                  "No la consideres una visita disponible ni te traslades sin una nueva confirmación del INAH.")
        abstained = True
    elif ctx.availability_unverified and _claims_positive_availability(answer):
        answer = ("No puedo confirmar que el lugar esté abierto o disponible para visitas con la información operativa registrada. "
                  "No lo consideres una visita confirmada; consulta a la autoridad o administración antes de trasladarte.")
        abstained = True
    elif ctx.price_unverified and _asks_group_total(question):
        answer = ("No puedo calcular un total confiable porque falta confirmar el precio o el estado operativo de uno o más lugares. "
                  "No usaré tarifas aproximadas ni inventaré importes. Consulta a la administración del sitio antes de presupuestar.")
        abstained = True
    elif ctx.price_unverified and re.search(r"\b(precio|cuanto cuesta|cuanto vale|tarifa|entrada|entradas|costo|coste)\b", normalized_question):
        answer = ("No hay un precio vigente suficientemente confirmado en la tabla para ese lugar o categoría. "
                  "No proporcionaré un importe estimado como si fuera oficial; confirma directamente con la administración.")
        abstained = True
    elif ctx.price_unverified and re.search(r"(?:\$\s?\d|\b\d[\d,.]*\s?(?:MXN|pesos?)\b)", answer, re.IGNORECASE):
        answer = ("El estado o el precio del lugar no está confirmado en las fuentes disponibles. "
                  "No puedo proporcionar una disponibilidad u un importe confiable; confirma con la autoridad o administración.")
        abstained = True
    elif ctx.hits:
        cited = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}
        valid = set(range(1, len(ctx.hits) + 1))
        if not cited or not cited.issubset(valid):
            answer = "No pude producir una respuesta con citas verificables de la guía. Reformula la pregunta o consulta las fuentes institucionales."
            abstained = True
    if ctx.price_reference and not incomplete and not abstained and _MONEY.search(answer):
        answer += _reference_disclosure(ctx)
    return AgentResult(
        answer=answer,
        steps=trace.steps,
        hits=ctx.hits,
        abstained=abstained,
        incomplete=incomplete,
    )
