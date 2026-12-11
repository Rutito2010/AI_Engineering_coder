"""Versión local del SDK de OpenAI. No es el cliente de la nube.

Ollama, LM Studio y otros servidores compatibles reciben el mismo body.
Se manda max_tokens, que es el campo que esos servidores aceptan.
max_completion_tokens es el de la API nueva de OpenAI y varios locales lo rechazan.
Comparte LOCAL_MODEL, LOCAL_BASE_URL y LOCAL_API_KEY con la versión Anthropic.
"""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from base import BaseLLMClient
from errors import LLMClientError, raise_translated
from openai_client import texto_openai
from schemas import ChatMessage, ModelConfig

_SIN_RESPUESTA = (
    "El modelo usó los tokens en razonar y no llegó a escribir la respuesta. Subí max_tokens."
)

_BASE_POR_DEFECTO = "http://127.0.0.1:11434/v1"
_KEY_POR_DEFECTO = "local"


def texto_respuesta(mensaje: object) -> str:
    """Devuelve el texto visible. Si solo hubo razonamiento, el límite se quedó corto."""
    visible = texto_openai(getattr(mensaje, "content", None))
    if visible.strip():
        return visible
    razon = getattr(mensaje, "reasoning", None)
    if isinstance(razon, str) and razon.strip():
        raise LLMClientError(_SIN_RESPUESTA, retryable=False, kind="provider")
    return ""


def base_compatible(url: str) -> str:
    """El SDK llama a {base}/chat/completions. El base de estos servidores termina en /v1."""
    limpia = url.strip().rstrip("/")
    if not limpia:
        return _BASE_POR_DEFECTO
    if limpia.endswith("/v1"):
        return limpia
    return f"{limpia}/v1"


class LocalOpenAIClient(BaseLLMClient):
    def __init__(
        self,
        *,
        model: str,
        base_url: str = _BASE_POR_DEFECTO,
        api_key: str = _KEY_POR_DEFECTO,
    ) -> None:
        super().__init__(provider="local-openai", model=model)
        self.base_url = base_compatible(base_url)
        # La key no se valida. Ollama la ignora. Si queda vacía, el SDK tomaría OPENAI_API_KEY.
        # max_retries=0: los reintentos los hace BaseLLMClient, no el SDK.
        self._sdk = AsyncOpenAI(
            api_key=api_key.strip() or _KEY_POR_DEFECTO,
            base_url=self.base_url,
            max_retries=0,
        )

    async def _complete(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        try:
            respuesta = await self._sdk.chat.completions.create(
                model=self.model,
                messages=[mensaje.model_dump() for mensaje in messages],
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            )
        except Exception as error:
            raise_translated(error)
        if not respuesta.choices:
            return ""
        return texto_respuesta(respuesta.choices[0].message)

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
                max_tokens=config.max_tokens,
                stream=True,
            )
            vio_respuesta = False
            vio_razonamiento = False
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                texto = texto_openai(getattr(delta, "content", None))
                if texto:
                    vio_respuesta = True
                    yield texto
                    continue
                razon = getattr(delta, "reasoning", None)
                if isinstance(razon, str) and razon.strip():
                    vio_razonamiento = True
            if vio_razonamiento and not vio_respuesta:
                raise LLMClientError(_SIN_RESPUESTA, retryable=False, kind="provider")
        except Exception as error:
            raise_translated(error)
