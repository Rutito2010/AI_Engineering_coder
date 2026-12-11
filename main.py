"""Pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr desde esta carpeta: python main.py
El proveedor sale de LLM_PROVIDER en el .env (openai, anthropic o mock).
"""

import asyncio

from dotenv import load_dotenv

from errors import LLMClientError
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def main() -> None:
    load_dotenv()
    try:
        manager = AsyncLLMManager.from_env()
    except ValueError as error:
        print(error)
        return

    mensajes = [
        ChatMessage(
            role="system",
            content="Respondé en español, en dos oraciones.",
        ),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(temperature=0.5, max_tokens=200)

    print(f"Proveedor: {manager.provider}")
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
