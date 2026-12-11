"""Cliente local. Sirve para correr main.py sin API key ni red."""

import asyncio
from collections.abc import AsyncIterator

from base import BaseLLMClient
from schemas import ChatMessage, ModelConfig

RESPUESTA = (
    "La entropía mide el desorden de un sistema. "
    "En un proceso espontáneo, ese desorden tiende a aumentar."
)


class MockClient(BaseLLMClient):
    def __init__(self) -> None:
        super().__init__(provider="mock", model="mock")

    async def _complete(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        await asyncio.sleep(0)
        return RESPUESTA

    async def _stream_chunks(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        palabras = RESPUESTA.split(" ")
        for indice, palabra in enumerate(palabras):
            await asyncio.sleep(0)
            separador = "" if indice == len(palabras) - 1 else " "
            yield palabra + separador
