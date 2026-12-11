"""Contrato común y la política de reintentos, compartida por todos los proveedores."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence

from pydantic import ValidationError

from errors import LLMClientError
from schemas import ChatMessage, LLMResponse, ModelConfig

_FIN = object()


async def _siguiente(iterator: AsyncIterator[str]) -> str | object:
    try:
        return await iterator.__anext__()
    except StopAsyncIteration:
        return _FIN


async def _cerrar(iterator: object) -> None:
    cerrar = getattr(iterator, "aclose", None)
    if cerrar is None:
        return
    try:
        await cerrar()
    except Exception:
        return


class BaseLLMClient(ABC):
    """generate() devuelve el texto completo. stream() entrega cada fragmento."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        max_attempts: int = 3,
        timeout: float = 30,
        retry_base_delay: float = 1,
    ) -> None:
        self.provider = provider
        self.model = model
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.retry_base_delay = retry_base_delay

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig,
    ) -> LLMResponse:
        try:
            messages, config = self._prepare(messages, config)
            text = await self._with_retry(lambda: self._complete(messages, config))
        except LLMClientError as error:
            return LLMResponse(provider=self.provider, content="", error=str(error))

        if not text.strip():
            return LLMResponse(
                provider=self.provider,
                content="",
                error="El modelo no devolvió texto.",
            )
        return LLMResponse(provider=self.provider, content=text)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        """Entrega tokens. Si falla, lanza LLMClientError con un mensaje ya traducido.

        Reintenta solo cuando todavía no se entregó ningún token. Reintentar a mitad
        de una respuesta duplicaría el texto que el usuario ya vio.
        El timeout es de inactividad: una respuesta larga que sigue llegando no se corta.
        """
        messages, config = self._prepare(messages, config)
        delay = self.retry_base_delay

        for attempt in range(1, self.max_attempts + 1):
            yielded = False
            iterator = self._stream_chunks(messages, config).__aiter__()
            try:
                while True:
                    try:
                        token = await asyncio.wait_for(
                            _siguiente(iterator),
                            self.timeout,
                        )
                    except TimeoutError as error:
                        raise LLMClientError(
                            "El proveedor no respondió a tiempo.",
                            retryable=True,
                            kind="network",
                        ) from error
                    if token is _FIN:
                        if not yielded:
                            raise LLMClientError(
                                "El modelo no devolvió texto.",
                                retryable=False,
                                kind="provider",
                            )
                        return
                    if isinstance(token, str) and token:
                        yielded = True
                        yield token
            except LLMClientError as error:
                failure = error
            finally:
                await _cerrar(iterator)

            if yielded or not failure.retryable or attempt == self.max_attempts:
                raise failure
            await asyncio.sleep(delay)
            delay *= 2

    @abstractmethod
    async def _complete(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> str:
        """Una llamada que devuelve el texto completo."""

    @abstractmethod
    async def _stream_chunks(
        self,
        messages: list[ChatMessage],
        config: ModelConfig,
    ) -> AsyncIterator[str]:
        """Fragmentos tal como los manda el SDK."""
        yield ""

    def _prepare(
        self,
        messages: Sequence[ChatMessage | dict],
        config: ModelConfig | dict,
    ) -> tuple[list[ChatMessage], ModelConfig]:
        try:
            parsed_config = (
                config if isinstance(config, ModelConfig) else ModelConfig.model_validate(config)
            )
            parsed_messages = [
                item if isinstance(item, ChatMessage) else ChatMessage.model_validate(item)
                for item in messages
            ]
        except ValidationError as error:
            detail = error.errors()[0]
            field = ".".join(str(part) for part in detail.get("loc", ()))
            where = f" ({field})" if field else ""
            raise LLMClientError(
                f"Dato inválido{where}: {detail.get('msg', 'revisá el valor')}.",
                retryable=False,
                kind="validation",
            ) from error

        if not parsed_messages:
            raise LLMClientError(
                "La conversación no tiene mensajes.",
                retryable=False,
                kind="validation",
            )
        return parsed_messages, parsed_config

    async def _with_retry(self, factory):
        delay = self.retry_base_delay
        for attempt in range(1, self.max_attempts + 1):
            try:
                async with asyncio.timeout(self.timeout):
                    return await factory()
            except TimeoutError as error:
                failure = LLMClientError(
                    "El proveedor no respondió a tiempo.",
                    retryable=True,
                    kind="network",
                )
                failure.__cause__ = error
            except LLMClientError as error:
                failure = error

            if not failure.retryable or attempt == self.max_attempts:
                raise failure
            await asyncio.sleep(delay)
            delay *= 2

        raise LLMClientError(
            "No hubo respuesta después de los reintentos.",
            retryable=False,
            kind="provider",
        )
