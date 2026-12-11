"""Pruebas sin red: validación, reintentos, stream y elección de proveedor."""

import asyncio
import os
import sys
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from pydantic import ValidationError

from base import BaseLLMClient
from errors import LLMClientError
from manager import AsyncLLMManager
from mock_client import RESPUESTA
from schemas import ChatMessage, ModelConfig

MENSAJES = [ChatMessage(role="user", content="¿Qué es la entropía?")]
CONFIG = ModelConfig(temperature=0.5, max_tokens=80)


class _Falso(BaseLLMClient):
    def __init__(self, *, fallos: int = 0, retryable: bool = True, corte_a_mitad: bool = False):
        super().__init__(
            provider="falso",
            model="falso",
            max_attempts=3,
            timeout=1,
            retry_base_delay=0,
        )
        self.fallos = fallos
        self.retryable = retryable
        self.corte_a_mitad = corte_a_mitad
        self.llamadas = 0

    async def _complete(self, messages, config) -> str:
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            raise LLMClientError("temporal", retryable=self.retryable, kind="network")
        return "ok"

    async def _stream_chunks(self, messages, config) -> AsyncIterator[str]:
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            raise LLMClientError("temporal", retryable=self.retryable, kind="network")
        yield "ho"
        if self.corte_a_mitad:
            raise LLMClientError("corte", retryable=True, kind="network")
        yield "la"


class _Lento(BaseLLMClient):
    def __init__(self) -> None:
        super().__init__(
            provider="lento",
            model="lento",
            max_attempts=1,
            timeout=0.05,
            retry_base_delay=0,
        )

    async def _complete(self, messages, config) -> str:
        await asyncio.sleep(1)
        return "tarde"

    async def _stream_chunks(self, messages, config) -> AsyncIterator[str]:
        await asyncio.sleep(1)
        yield "tarde"


class Esquemas(unittest.TestCase):
    def test_limites_de_config(self) -> None:
        ModelConfig(temperature=0, max_tokens=1)
        ModelConfig(temperature=2, max_tokens=1)
        with self.assertRaises(ValidationError):
            ModelConfig(temperature=2.1, max_tokens=10)
        with self.assertRaises(ValidationError):
            ModelConfig(temperature=0, max_tokens=0)

    def test_mensaje(self) -> None:
        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="")
        with self.assertRaises(ValidationError):
            ChatMessage(role="tool", content="hola")


class Politica(unittest.IsolatedAsyncioTestCase):
    async def test_reintenta_y_despues_responde(self) -> None:
        cliente = _Falso(fallos=2)
        respuesta = await cliente.generate(MENSAJES, CONFIG)
        self.assertTrue(respuesta.ok)
        self.assertEqual(respuesta.content, "ok")
        self.assertEqual(cliente.llamadas, 3)

    async def test_no_reintenta_un_error_definitivo(self) -> None:
        cliente = _Falso(fallos=5, retryable=False)
        respuesta = await cliente.generate(MENSAJES, CONFIG)
        self.assertFalse(respuesta.ok)
        self.assertEqual(cliente.llamadas, 1)
        self.assertIn("temporal", respuesta.error or "")

    async def test_timeout_devuelve_error(self) -> None:
        respuesta = await _Lento().generate(MENSAJES, CONFIG)
        self.assertIn("tiempo", respuesta.error or "")

    async def test_stream_reintenta_si_no_salio_nada(self) -> None:
        cliente = _Falso(fallos=1)
        partes = [token async for token in cliente.stream(MENSAJES, CONFIG)]
        self.assertEqual("".join(partes), "hola")
        self.assertEqual(cliente.llamadas, 2)

    async def test_stream_no_reintenta_a_mitad(self) -> None:
        cliente = _Falso(corte_a_mitad=True)
        vistos: list[str] = []
        with self.assertRaises(LLMClientError):
            async for token in cliente.stream(MENSAJES, CONFIG):
                vistos.append(token)
        self.assertEqual(vistos, ["ho"])
        self.assertEqual(cliente.llamadas, 1)

    async def test_stream_timeout(self) -> None:
        with self.assertRaises(LLMClientError) as ctx:
            async for _ in _Lento().stream(MENSAJES, CONFIG):
                pass
        self.assertEqual(ctx.exception.kind, "network")

    async def test_mock_normal_y_stream(self) -> None:
        from mock_client import MockClient

        manager = AsyncLLMManager(MockClient())
        respuesta = await manager.generate(MENSAJES, CONFIG)
        self.assertTrue(respuesta.ok)
        self.assertEqual(respuesta.content, RESPUESTA)
        partes = [token async for token in manager.stream(MENSAJES, CONFIG)]
        self.assertEqual("".join(partes), RESPUESTA)

    async def test_se_puede_cortar_el_stream(self) -> None:
        from mock_client import MockClient

        async for _ in AsyncLLMManager(MockClient()).stream(MENSAJES, CONFIG):
            break

    async def test_config_invalida_no_revienta(self) -> None:
        respuesta = await _Falso().generate(MENSAJES, {"temperature": 9, "max_tokens": 10})
        self.assertFalse(respuesta.ok)
        self.assertEqual(respuesta.error and "inválido" in respuesta.error, True)


class Manager(unittest.TestCase):
    def test_mock_por_defecto(self) -> None:
        entorno = {clave: valor for clave, valor in os.environ.items() if clave != "LLM_PROVIDER"}
        with patch.dict(os.environ, entorno, clear=True):
            manager = AsyncLLMManager.from_env()
        self.assertEqual(manager.provider, "mock")

    def test_openai_sin_key(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""}, clear=True):
            with self.assertRaises(ValueError):
                AsyncLLMManager.from_env()

    def test_proveedor_desconocido(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=True):
            with self.assertRaises(ValueError):
                AsyncLLMManager.from_env()


class AnthropicMensajes(unittest.TestCase):
    def test_separa_system_y_une_turnos(self) -> None:
        from anthropic_client import split_for_anthropic

        system, dialogo = split_for_anthropic(
            [
                ChatMessage(role="system", content="Sé breve."),
                ChatMessage(role="system", content="En español."),
                ChatMessage(role="user", content="Hola"),
                ChatMessage(role="user", content="¿Qué es la entropía?"),
            ]
        )
        self.assertEqual(system, "Sé breve.\nEn español.")
        self.assertEqual(
            dialogo,
            [{"role": "user", "content": "Hola\n¿Qué es la entropía?"}],
        )

    def test_rechaza_si_empieza_el_asistente(self) -> None:
        from anthropic_client import split_for_anthropic

        with self.assertRaises(LLMClientError):
            split_for_anthropic([ChatMessage(role="assistant", content="hola")])


if __name__ == "__main__":
    unittest.main()
