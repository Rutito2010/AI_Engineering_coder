"""Pregunta a un LLM en modo normal y en streaming.

Correr desde esta carpeta:
    python main.py
    python main.py Explicame qué es un embedding
Sin texto, pregunta "¿Qué es la entropía?".
El proveedor sale de LLM_PROVIDER en el .env
(openai, anthropic, local-openai, local-anthropic o mock).
local elige la versión local del SDK de OpenAI.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence

from dotenv import load_dotenv

from errors import LLMClientError
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

_PREGUNTA = "¿Qué es la entropía?"
_SISTEMA = "Respondé en español, en dos oraciones."


def armar_mensajes(argumentos: Sequence[str]) -> list[ChatMessage]:
    """El texto del comando es la pregunta. Sin texto, queda la pregunta fija."""
    parser = argparse.ArgumentParser(
        description="Pregunta a un LLM en modo normal y en streaming.",
    )
    parser.add_argument(
        "mensaje",
        nargs="*",
        help="Pregunta. Si no pasás ninguna, se usa la fija.",
    )
    args = parser.parse_args(list(argumentos))
    texto = " ".join(args.mensaje).strip() or _PREGUNTA
    return [
        ChatMessage(role="system", content=_SISTEMA),
        ChatMessage(role="user", content=texto),
    ]


async def main() -> None:
    load_dotenv()
    try:
        manager = AsyncLLMManager.from_env()
    except ValueError as error:
        print(error)
        return

    mensajes = armar_mensajes(sys.argv[1:])
    config = ModelConfig(temperature=0.5, max_tokens=2500)

    print(f"Proveedor: {manager.provider}")
    print(f"Pregunta: {mensajes[-1].content}")
    print("--- Modo normal ---")
    respuesta = await manager.generate(mensajes, config)
    if respuesta.error:
        print(respuesta.error)
    else:
        print(respuesta.content)

    print("\n--- Modo streaming ---")
    try:
        async for token in manager.stream(mensajes, config):
            print(token, end="", flush=True)
        print()
    except LLMClientError as error:
        print(f"\n{error}")


if __name__ == "__main__":
    asyncio.run(main())
