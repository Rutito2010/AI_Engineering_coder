# AI_Engineering_coder

Orquestador concurrente: 10 llamadas a 3 modelos simulados, `Semaphore(2)` y timeout de 2s sobre el lote.

Requiere Python 3.12+.

```bash
py start.py
py start.py 10
```

El número es opcional (default 10): cuántas llamadas arma `main`.

## Salida real

Los timestamps (`perf_counter`) muestran que las primeras dos tareas arrancan en el mismo instante (tope del semáforo = 2). El resto espera un lugar. A los ~2s el timeout del `gather` corta el lote y se imprime el error, sin traceback.

```
14422.540 gpt_4_call
14422.540 claude_3_call
14423.050 local_llama_call
14423.550 gpt_4_call
14424.072 claude_3_call
{'error': 'The operation timed out.'}
```
