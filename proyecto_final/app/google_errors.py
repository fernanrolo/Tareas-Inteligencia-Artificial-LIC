"""Clasificación y reintentos prudentes para errores de Google AI."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from app import config

T = TypeVar("T")


@dataclass
class AIServiceError(RuntimeError):
    status_code: int
    code: str
    detail: str
    retryable: bool = False

    def __str__(self) -> str:
        return self.detail


def _numeric_code(exc: Exception) -> int | None:
    """Código HTTP del error. Prioriza atributos del SDK; el texto es solo plan B y exige el
    código al INICIO del mensaje o como campo 'code': NNN (nunca dentro de otro número)."""
    for holder in (exc, getattr(exc, "response", None)):
        for attr in ("code", "status_code"):
            value = getattr(holder, attr, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
    text = str(exc)
    match = re.match(r"\s*(\d{3})\b", text) or re.search(r"""['"]code['"]\s*:\s*(\d{3})\b""", text)
    return int(match.group(1)) if match else None


_STATUS_TO_CODE = {
    "resource_exhausted": 429,
    "unavailable": 503,
    "deadline_exceeded": 504,
    "unauthenticated": 401,
    "permission_denied": 403,
    "not_found": 404,
}


def classify_google_error(exc: Exception) -> AIServiceError:
    """Convierte errores poco amigables del SDK en mensajes accionables."""
    raw = str(exc)
    msg = raw.casefold()
    code = _numeric_code(exc)
    if code is None:
        status = str(getattr(exc, "status", "") or "").casefold()
        code = _STATUS_TO_CODE.get(status)
    if code is None:  # último recurso: palabras clave inequívocas, nunca dígitos sueltos
        if "resource_exhausted" in msg or "quota exceeded" in msg:
            code = 429
        elif any(t in msg for t in ("service unavailable", "overloaded", "high demand", "temporarily unavailable")):
            code = 503
        elif "bad gateway" in msg:
            code = 502
        elif "gateway timeout" in msg:
            code = 504
        elif "api key not valid" in msg or "unauthorized" in msg:
            code = 401
        elif "permission denied" in msg:
            code = 403
        elif "model not found" in msg:
            code = 404

    if code == 429:
        daily = any(token in msg for token in ("per day", "perday", "requestsperday", "daily quota"))
        if daily:
            return AIServiceError(
                429,
                "daily_quota_exceeded",
                "Se agotó la cuota diaria de solicitudes del modelo Gemini para este proyecto. "
                "Revisa https://aistudio.google.com/rate-limit y vuelve a intentarlo cuando se renueve la cuota. "
                "No se harán reintentos automáticos para no consumir más solicitudes.",
                False,
            )
        return AIServiceError(
            429,
            "rate_limit_exceeded",
            "Google AI alcanzó temporalmente el límite de solicitudes. Espera a que se renueve la cuota "
            "indicada en https://aistudio.google.com/rate-limit y vuelve a intentarlo.",
            False,
        )

    if code in (502, 503, 504):
        return AIServiceError(
            code,
            "google_temporarily_unavailable",
            "Google AI está temporalmente saturado o no disponible. Se aplicaron reintentos limitados; "
            "vuelve a intentarlo en unos momentos si el problema continúa.",
            True,
        )

    if code == 401 or "api key not valid" in msg:
        return AIServiceError(
            401,
            "invalid_api_key",
            "Google AI rechazó la API Key. Revisa GOOGLE_API_KEY en tu archivo .env.",
            False,
        )

    if code == 403:
        return AIServiceError(
            403,
            "permission_denied",
            "Google AI no autorizó esta operación. Revisa el proyecto, la API habilitada y los permisos de tu clave.",
            False,
        )

    if code == 404:
        return AIServiceError(
            400,
            "model_not_found",
            "No se encontró el modelo de Google AI configurado. Revisa GEMINI_MODEL o EMBED_MODEL en .env "
            "y confirma los modelos disponibles en Google AI Studio.",
            False,
        )

    return AIServiceError(
        502,
        "google_ai_error",
        "Google AI no pudo completar la operación. Revisa la conexión y vuelve a intentarlo. "
        f"Detalle técnico: {raw[:500]}",
        False,
    )


def call_with_retries(fn: Callable[[], T], operation: str = "Google AI") -> T:
    """Reintenta solo 502/503/504 temporales; nunca cuota diaria o rate limit 429."""
    attempts = max(1, int(config.RETRY_ATTEMPTS))
    for attempt in range(attempts):
        try:
            return fn()
        except AIServiceError:
            raise
        except Exception as exc:
            mapped = classify_google_error(exc)
            if not mapped.retryable or mapped.status_code not in {502, 503, 504} or attempt >= attempts - 1:
                raise mapped from exc
            delay = min(config.RETRY_BASE_DELAY * (2**attempt), 8.0)
            time.sleep(max(0.0, delay))
    raise RuntimeError(f"{operation} no pudo completarse.")
