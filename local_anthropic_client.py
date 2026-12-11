"""Versión local del SDK de Anthropic. No es el cliente de la nube.

Ollama expone /v1/messages. El SDK agrega ese camino, así que la base no lleva /v1.
Comparte LOCAL_MODEL, LOCAL_BASE_URL y LOCAL_API_KEY con la versión OpenAI.
"""

from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

from anthropic_client import _pedido, split_for_anthropic
from base import BaseLLMClient
from errors import LLMClientError, raise_translated
from schemas import ChatMessage, ModelConfig

_SIN_RESPUESTA = (
    "El modelo usó los tokens en razonar y no llegó a escribir la respuesta. Subí max_tokens."
)

_BASE_POR_DEFECTO = "http://127.0.0.1:11434"
_KEY_POR_DEFECTO = "ollama"


def base_mensajes(url: str) -> str:
    """El SDK llama a {base}/v1/messages. Si la URL trae /v1, se lo saca."""
    limpia = url.strip().rstrip("/")
    if not limpia:
        return _BASE_POR_DEFECTO
    if limpia.endswith("/v1"):
        return limpia[: -len("/v1")]
    return limpia


def texto_local_anthropic(content: object) -> str:
    """Junta los bloques de texto. Si solo hubo pensamiento, el límite se quedó corto."""
    partes: list[str] = []
    hubo_pensamiento = False
    for bloque in content:  # type: ignore[attr-defined]
        tipo = getattr(bloque, "type", None)
        if tipo == "text":
            texto = getattr(bloque, "text", "")
            if isinstance(texto, str) and texto:
                partes.append(texto)
        elif tipo == "thinking":
            pensamiento = getattr(bloque, "thinking", "")
            if isinstance(pensamiento, str) and pensamiento.strip():
                hubo_pensamiento = True
    visible = "".join(partes)
    if visible.strip():
        return visible
    if hubo_pensamiento:
        raise LLMClientError(_SIN_RESPUESTA, retryable=False, kind="provider")
    return ""


class LocalAnthropicClient(BaseLLMClient):
    def __init__(
        self,
        *,
        model: str,
        base_url: str = _BASE_POR_DEFECTO,
        api_key: str = _KEY_POR_DEFECTO,
    ) -> None:
        super().__init__(provider="local-anthropic", model=model)
        self.base_url = base_mensajes(base_url)
        # La key no se valida. Ollama la ignora. Si queda vacía, el SDK tomaría ANTHROPIC_API_KEY.
        # max_retries=0: los reintentos los hace BaseLLMClient, no el SDK.
        self._sdk = AsyncAnthropic(
            api_key=api_key.strip() or _KEY_POR_DEFECTO,
            base_url=self.base_url,
            max_retries=0,
        )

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
        return texto_local_anthropic(respuesta.content)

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
                vio_respuesta = False
                async for pedazo in stream.text_stream:
                    if pedazo:
                        vio_respuesta = True
                        yield pedazo
                if not vio_respuesta:
                    final = await stream.get_final_message()
                    texto = texto_local_anthropic(final.content)
                    if texto:
                        yield texto
        except Exception as error:
            raise_translated(error)
