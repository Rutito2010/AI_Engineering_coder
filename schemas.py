"""Mensajes, configuración y respuesta, validados con Pydantic."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un turno de la conversación. role solo puede ser system, user o assistant."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Parámetros comunes a cualquier proveedor."""

    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=300, gt=0)


class LLMResponse(BaseModel):
    """Resultado de generate(). Si error tiene texto, no hubo respuesta usable."""

    provider: str
    content: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None
