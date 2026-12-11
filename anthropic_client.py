"""Adaptador de Anthropic. El system va aparte y los turnos consecutivos se unen."""

from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

from base import BaseLLMClient
from errors import LLMClientError, raise_translated
from schemas import ChatMessage, ModelConfig


def split_for_anthropic(
    messages: list[ChatMessage],
) -> tuple[str | None, list[dict[str, str]]]:
    """Anthropic no acepta role=system dentro de messages."""
    system = "\n".join(mensaje.content for mensaje in messages if mensaje.role == "system")
    dialogo: list[dict[str, str]] = []
    for mensaje in messages:
        if mensaje.role == "system":
            continue
        if dialogo and dialogo[-1]["role"] == mensaje.role:
            dialogo[-1]["content"] += "\n" + mensaje.content
            continue
        dialogo.append({"role": mensaje.role, "content": mensaje.content})

    if not dialogo or dialogo[0]["role"] != "user":
        raise LLMClientError(
            "Anthropic necesita que la conversación empiece con un mensaje de usuario.",
            retryable=False,
            kind="validation",
        )
    return system or None, dialogo


def _pedido(
    *,
    model: str,
    system: str | None,
    messages: list[dict[str, str]],
    config: ModelConfig,
) -> dict:
    # El SDK 2.20 no tiene temperature: mandarla rompe la llamada.
    pedido: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": config.max_tokens,
    }
    if system is not None:
        pedido["system"] = system
    return pedido


def texto_anthropic(content: object) -> str:
    partes: list[str] = []
    for bloque in content:  # type: ignore[attr-defined]
        if getattr(bloque, "type", None) == "text":
            texto = getattr(bloque, "text", "")
            if isinstance(texto, str):
                partes.append(texto)
    return "".join(partes)


class AnthropicClient(BaseLLMClient):
    def __init__(self, *, api_key: str, model: str) -> None:
        super().__init__(provider="anthropic", model=model)
        self._sdk = AsyncAnthropic(api_key=api_key)

    async def _complete(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        system, dialogo = split_for_anthropic(messages)
        try:
            respuesta = await self._sdk.messages.create(
                **_pedido(
                    model=self.model,
                    system=system,
                    messages=dialogo,
                    config=config,
                )
            )
        except Exception as error:
            raise_translated(error)
        return texto_anthropic(respuesta.content)

    async def _stream_chunks(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        system, dialogo = split_for_anthropic(messages)
        try:
            async with self._sdk.messages.stream(
                **_pedido(
                    model=self.model,
                    system=system,
                    messages=dialogo,
                    config=config,
                )
            ) as stream:
                async for pedazo in stream.text_stream:
                    if pedazo:
                        yield pedazo
        except Exception as error:
            raise_translated(error)
