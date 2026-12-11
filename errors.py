"""Traduce errores de red y de cuota a un error de dominio, sin filtrar el cuerpo de la API."""

from __future__ import annotations

import anthropic
import openai


class LLMClientError(Exception):
    """Error controlado. El programa puede seguir después de atraparlo."""

    def __init__(self, message: str, *, retryable: bool, kind: str) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.kind = kind


def _clases(modulo: object, nombres: tuple[str, ...]) -> tuple[type, ...]:
    encontradas: list[type] = []
    for nombre in nombres:
        clase = getattr(modulo, nombre, None)
        if isinstance(clase, type):
            encontradas.append(clase)
    return tuple(encontradas)


_LIMITE = _clases(openai, ("RateLimitError",)) + _clases(anthropic, ("RateLimitError",))
_RED = _clases(
    openai, ("APIConnectionError", "APITimeoutError")
) + _clases(anthropic, ("APIConnectionError", "APITimeoutError"))
_AUTH = _clases(openai, ("AuthenticationError",)) + _clases(
    anthropic, ("AuthenticationError",)
)
_ESTADO = _clases(openai, ("APIStatusError",)) + _clases(anthropic, ("APIStatusError",))
_API = _clases(openai, ("APIError",)) + _clases(anthropic, ("APIError",))

_REINTENTAR_POR_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def translate_provider_error(error: Exception) -> Exception:
    """Devuelve LLMClientError para fallos del proveedor. El resto se deja pasar."""
    if isinstance(error, LLMClientError):
        return error

    if _LIMITE and isinstance(error, _LIMITE):
        return LLMClientError(
            "Límite de tasa del proveedor. Se reintenta solo.",
            retryable=True,
            kind="rate_limit",
        )

    if _RED and isinstance(error, _RED):
        return LLMClientError(
            "No hubo conexión con el proveedor.",
            retryable=True,
            kind="network",
        )

    if _AUTH and isinstance(error, _AUTH):
        return LLMClientError(
            "La API key fue rechazada. Revisá el .env.",
            retryable=False,
            kind="auth",
        )

    status = getattr(error, "status_code", None)
    if _ESTADO and isinstance(error, _ESTADO) and isinstance(status, int):
        if status in _REINTENTAR_POR_STATUS:
            kind = "rate_limit" if status == 429 else "network"
            return LLMClientError(
                f"El proveedor respondió {status}. Se reintenta solo.",
                retryable=True,
                kind=kind,
            )
        return LLMClientError(
            f"El proveedor rechazó el pedido ({status}).",
            retryable=False,
            kind="provider",
        )

    if _API and isinstance(error, _API):
        return LLMClientError(
            "El proveedor rechazó el pedido.",
            retryable=False,
            kind="provider",
        )

    return error


def raise_translated(error: Exception) -> None:
    translated = translate_provider_error(error)
    if translated is error:
        raise error
    raise translated from error
