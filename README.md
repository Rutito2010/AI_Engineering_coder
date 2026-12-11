# Cliente de LLM asíncrono

Una misma interfaz para OpenAI, Anthropic y un modelo local: la llamada no bloquea el programa, puede devolver el texto completo o ir entregando tokens, y un error de red o de cuota no tira abajo el script.

Python 3.12 o superior.

## Cómo correrlo

En PowerShell, desde esta carpeta:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python main.py
```

Si `py -3.12` no está instalado, `py -3` también sirve. El código pide 3.12 o superior.

`main.py` hace la pregunta una vez en modo normal y otra en streaming. Sin argumentos usa «¿Qué es la entropía?». Con texto, usa ese:

```powershell
python main.py
python main.py Explicame qué es un embedding
```

Si PowerShell no deja activar el entorno:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Sin API key, dejá `LLM_PROVIDER=mock` en el `.env`. El mock no usa red.

Para pegarle a un proveedor real, completá la key y cambiá el proveedor:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-6-luna
```

o:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-haiku-5-5
```

Para un modelo en esta máquina las dos versiones locales leen las mismas variables. Cambiá solo `LLM_PROVIDER`.

SDK de OpenAI (`local` es lo mismo que `local-openai`):

```env
LLM_PROVIDER=local-openai
LOCAL_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_MODEL=qwen3
```

SDK de Anthropic, mismo modelo y mismo servidor:

```env
LLM_PROVIDER=local-anthropic
LOCAL_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_MODEL=qwen3
```

`LOCAL_API_KEY` puede quedar vacía. Ollama no la mira. El modelo tiene que estar cargado en ese servidor: el nombre es el que muestra `ollama list`, no hace falta que sea Qwen. LM Studio suele escuchar en `http://127.0.0.1:1234/v1`. La versión OpenAI agrega `/v1` si falta. La versión Anthropic se lo saca, porque su SDK llama a `/v1/messages`. Estos dos clientes no usan las keys ni los modelos de la nube.

El `.env` no se sube a GitHub. El ejemplo vacío está en `.env.example`.

## Variables

| Variable | Para qué |
|---|---|
| `LLM_PROVIDER` | `openai`, `anthropic`, `local-openai`, `local-anthropic` o `mock`. `local` elige `local-openai` |
| `OPENAI_API_KEY` | Obligatoria si el proveedor es OpenAI |
| `OPENAI_MODEL` | Modelo de OpenAI. Por defecto `gpt-6-luna` |
| `ANTHROPIC_API_KEY` | Obligatoria si el proveedor es Anthropic |
| `ANTHROPIC_MODEL` | Modelo de Anthropic. Por defecto `claude-haiku-5-5` |
| `LOCAL_BASE_URL` | Servidor local, compartido por las dos versiones. Por defecto `http://127.0.0.1:11434/v1` |
| `LOCAL_MODEL` | Modelo local, compartido. Por defecto `qwen3` |
| `LOCAL_API_KEY` | Opcional y compartida. Si falta, OpenAI manda `local` y Anthropic manda `ollama` |

## Qué hay en el repo

| Archivo | Rol |
|---|---|
| `schemas.py` | `ChatMessage`, `ModelConfig` y `LLMResponse` (Pydantic) |
| `base.py` | `BaseLLMClient`: `generate()` y `stream()` |
| `openai_client.py` | `OpenAIClient` con `AsyncOpenAI` |
| `anthropic_client.py` | `AnthropicClient` con `AsyncAnthropic` |
| `local_openai_client.py` | `LocalOpenAIClient`: SDK de OpenAI contra un servidor en esta máquina |
| `local_anthropic_client.py` | `LocalAnthropicClient`: SDK de Anthropic contra el mismo servidor |
| `mock_client.py` | Respuesta fija, para probar sin key ni servidor |
| `manager.py` | `AsyncLLMManager` lee `LLM_PROVIDER` y devuelve el cliente |
| `errors.py` | Traduce red, timeout y límite de tasa |
| `main.py` | Pregunta de prueba, modo normal y streaming |
| `PROCESO.md` | Diagramas del flujo y qué hace cada parte del código |

`AsyncLLMManager.from_env()` es lo que usa `main.py`. El resto del programa no importa el SDK.

## Comportamiento

- `generate()` devuelve un `LLMResponse`. Si algo falla, `error` trae el mensaje y el programa sigue.
- `stream()` es un generador asíncrono: cada `yield` es un fragmento de texto.
- Ante límite de tasa, corte de red o timeout se reintenta hasta 3 veces, esperando 1 s y después 2 s.
- Una API key rechazada no se reintenta: el mensaje lo dice y el script termina esa llamada.
- El stream solo se reintenta si todavía no salió ningún token. Si ya se mostró texto, no se vuelve a pedir.
- El timeout del stream es de inactividad (30 s sin un token nuevo). Una respuesta larga que sigue llegando no se corta por llegar a los 30 s de reloj.
- El mensaje de error no incluye el cuerpo que devuelve el proveedor.
- Un modelo local que razona, como `qwen3-vl`, gasta tokens antes de escribir la respuesta. Si `max_tokens` se acaba en ese paso, `content` vuelve vacío. `main.py` pide 2500 para que alcance. El modelo igual corta cuando termina la respuesta.

Anthropic recibe el `system` aparte del resto de los mensajes. Si hay dos turnos seguidos del mismo rol, se unen en uno solo. `temperature` se manda a OpenAI y al servidor local. El SDK actual de Anthropic (`2.20`) no acepta ese parámetro: mandarlo haría fallar la llamada, así que el adaptador no lo envía. `max_tokens` va a Anthropic y al servidor local. OpenAI en la nube recibe el mismo tope como `max_completion_tokens`, porque su API nueva ya no usa `max_tokens`.

## Pruebas

No llaman a la API:

```powershell
python -m unittest discover -s tests -v
```
