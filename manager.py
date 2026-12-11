"""Elige OpenAI, Anthropic o el mock según LLM_PROVIDER."""

import os
from collections.abc import AsyncIterator, Sequence

from dotenv import load_dotenv

from anthropic_client import AnthropicClient
from base import BaseLLMClient
from mock_client import MockClient
from openai_client import OpenAIClient
from schemas import ChatMessage, LLMResponse, ModelConfig

_PROVEEDORES = ("openai", "anthropic", "mock")


def _obligatoria(nombre: str) -> str:
    valor = os.getenv(nombre, "").strip()
    if not valor:
        raise ValueError(f"Falta {nombre} en el .env para el proveedor elegido.")
    return valor


class AsyncLLMManager:
    """Punto de entrada. main.py habla con el manager, no con un SDK."""

    def __init__(self, client: BaseLLMClient) -> None:
        self.client = client

    @property
    def provider(self) -> str:
        return self.client.provider

    @classmethod
    def from_env(cls) -> "AsyncLLMManager":
        load_dotenv()
        proveedor = os.getenv("LLM_PROVIDER", "mock").strip().lower()

        if proveedor == "openai":
            cliente: BaseLLMClient = OpenAIClient(
                api_key=_obligatoria("OPENAI_API_KEY"),
                model=os.getenv("OPENAI_MODEL", "gpt-6-luna").strip() or "gpt-6-luna",
            )
        elif proveedor == "anthropic":
            cliente = AnthropicClient(
                api_key=_obligatoria("ANTHROPIC_API_KEY"),
                model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5").strip()
                or "claude-haiku-5-5",
            )
        elif proveedor == "mock":
            cliente = MockClient()
        else:
            opciones = ", ".join(_PROVEEDORES)
            raise ValueError(f"LLM_PROVIDER={proveedor!r} no es válido. Usá {opciones}.")

        return cls(cliente)

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig,
    ) -> LLMResponse:
        return await self.client.generate(messages, config)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        async for token in self.client.stream(messages, config):
            yield token
