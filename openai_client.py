"""Adaptador de OpenAI. La política de errores vive en BaseLLMClient."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from base import BaseLLMClient
from errors import raise_translated
from schemas import ChatMessage, ModelConfig


def texto_openai(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    partes: list[str] = []
    for bloque in content:  # type: ignore[attr-defined]
        texto = getattr(bloque, "text", None)
        if isinstance(texto, str) and texto:
            partes.append(texto)
    return "".join(partes)


class OpenAIClient(BaseLLMClient):
    def __init__(self, *, api_key: str, model: str) -> None:
        super().__init__(provider="openai", model=model)
        self._sdk = AsyncOpenAI(api_key=api_key)

    async def _complete(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        try:
            respuesta = await self._sdk.chat.completions.create(
                model=self.model,
                messages=[mensaje.model_dump() for mensaje in messages],
                temperature=config.temperature,
                max_completion_tokens=config.max_tokens,
            )
        except Exception as error:
            raise_translated(error)
        if not respuesta.choices:
            return ""
        return texto_openai(respuesta.choices[0].message.content)

    async def _stream_chunks(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        try:
            stream = await self._sdk.chat.completions.create(
                model=self.model,
                messages=[mensaje.model_dump() for mensaje in messages],
                temperature=config.temperature,
                max_completion_tokens=config.max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                texto = chunk.choices[0].delta.content
                if texto:
                    yield texto
        except Exception as error:
            raise_translated(error)
