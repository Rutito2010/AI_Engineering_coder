import asyncio

async def gpt_4_call():
    try:
        async with asyncio.timeout(2.0):
            print("gpt_4_call")
            return {"data": "Sample data fetched from the server."}
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

async def claude_3_call():
    try:
        async with asyncio.timeout(2.0):
            print("claude_3_call")
            return {"data": "Sample data fetched from the server."}
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

async def local_llama_call():
    try:
        async with asyncio.timeout(2.0):
            print("local_llama_call")
            return {"data": "Sample data fetched from the server."}
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

sem = asyncio.Semaphore(2)

async def limited(fn):
    async with sem:
        return await fn()

async def main(n=10):
    try:
        async with asyncio.timeout(2.0):
            modelos = [gpt_4_call, claude_3_call, local_llama_call]
            tareas = [limited(modelos[i % 3]) for i in range(n)]
            results = await asyncio.gather(*tareas, return_exceptions=True)
            return results
    except asyncio.TimeoutError:
            return {"error": "The operation timed out."}

if __name__ == "__main__":
    print(asyncio.run(main()))


