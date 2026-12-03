# AI_Engineering_coder

Orquestador concurrente: 10 llamadas a 3 modelos simulados, `Semaphore(2)` y timeout de 2s sobre el lote.

Python **3.12+** (`asyncio.timeout`). El repo lo fija en `.python-version` y `pyproject.toml` (`requires-python = ">=3.12"`).

```bash
py --version
py orquestador.py 10
```

El número es cuántas llamadas arma `main` (default 10). `local_llama_call` duerme 3s, así que el lote de 2s dispara `TimeoutError` y el programa no se cae.

## Salida real (`py orquestador.py 10`)

Dos `entra` al mismo timestamp (tope 2). El tercero espera al primer `sale`. Al cortar el lote se imprime `TimeoutError` y un dict; no hay traceback.

```
14920.290 entra gpt_4_call
14920.290 gpt_4_call
14920.290 entra claude_3_call
14920.290 claude_3_call
14920.797 sale gpt_4_call
14920.798 entra local_llama_call
14920.798 local_llama_call
14921.299 sale claude_3_call
14921.299 entra gpt_4_call
14921.299 gpt_4_call
14921.802 sale gpt_4_call
14921.802 entra claude_3_call
14921.802 claude_3_call
TimeoutError: el lote tardó más de 2s
{'error': 'TimeoutError'}
```
