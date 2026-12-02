import argparse
import asyncio
import time

def log(name):
    print(f"{time.perf_counter():.3f} {name}")

async def gpt_4_call():
    try:
        async with asyncio.timeout(2.0):
            log("gpt_4_call")
            await asyncio.sleep(0.5)
            return {"data": "gpt_4"}
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

async def claude_3_call():
    try:
        async with asyncio.timeout(2.0):
            log("claude_3_call")
            await asyncio.sleep(1.0)
            return {"data": "claude_3"}
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

async def local_llama_call():
    try:
        async with asyncio.timeout(2.0):
            log("local_llama_call")
            await asyncio.sleep(3.0)
            return {"data": "local_llama"}
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

sem = asyncio.Semaphore(2)

async def limited(fn):
    async with sem:
        log(f"entra {fn.__name__}")
        result = await fn()
        log(f"sale {fn.__name__}")
        return result

async def main(n=10):
    try:
        async with asyncio.timeout(2.0):
            modelos = [gpt_4_call, claude_3_call, local_llama_call]
            tareas = [limited(modelos[i % 3]) for i in range(n)]
            results = await asyncio.gather(*tareas, return_exceptions=True)
            return results
    except TimeoutError:
        print("TimeoutError: el lote tardó más de 2s")
        return {"error": "TimeoutError"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="?", type=int, default=10, help="cuántas llamadas disparar")
    args = parser.parse_args()
    print(asyncio.run(main(args.n)))


