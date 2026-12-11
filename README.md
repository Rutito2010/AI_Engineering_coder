# Cliente de LLM asíncrono

Una misma interfaz para OpenAI y Anthropic: la llamada no bloquea el programa, puede devolver el texto completo o ir entregando tokens, y un error de red o de cuota no tira abajo el script.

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

`main.py` pregunta «¿Qué es la entropía?» una vez en modo normal y otra en streaming.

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

El `.env` no se sube a GitHub. El ejemplo vacío está en `.env.example`.

## Variables

| Variable | Para qué |
|---|---|
| `LLM_PROVIDER` | `openai`, `anthropic` o `mock` |
| `OPENAI_API_KEY` | Obligatoria si el proveedor es OpenAI |
| `OPENAI_MODEL` | Modelo de OpenAI. Por defecto `gpt-6-luna` |
| `ANTHROPIC_API_KEY` | Obligatoria si el proveedor es Anthropic |
| `ANTHROPIC_MODEL` | Modelo de Anthropic. Por defecto `claude-haiku-5-5` |

## Qué hay en el repo

| Archivo | Rol |
|---|---|
| `schemas.py` | `ChatMessage`, `ModelConfig` y `LLMResponse` (Pydantic) |
| `base.py` | `BaseLLMClient`: `generate()` y `stream()` |
| `openai_client.py` | `OpenAIClient` con `AsyncOpenAI` |
| `anthropic_client.py` | `AnthropicClient` con `AsyncAnthropic` |
| `mock_client.py` | Respuesta local, para probar sin key |
| `manager.py` | `AsyncLLMManager` lee `LLM_PROVIDER` y devuelve el cliente |
| `errors.py` | Traduce red, timeout y límite de tasa |
| `main.py` | Pregunta de prueba, modo normal y streaming |

`AsyncLLMManager.from_env()` es lo que usa `main.py`. El resto del programa no importa el SDK.

## Comportamiento

- `generate()` devuelve un `LLMResponse`. Si algo falla, `error` trae el mensaje y el programa sigue.
- `stream()` es un generador asíncrono: cada `yield` es un fragmento de texto.
- Ante límite de tasa, corte de red o timeout se reintenta hasta 3 veces, esperando 1 s y después 2 s.
- Una API key rechazada no se reintenta: el mensaje lo dice y el script termina esa llamada.
- El stream solo se reintenta si todavía no salió ningún token. Si ya se mostró texto, no se vuelve a pedir.
- El timeout del stream es de inactividad (30 s sin un token nuevo). Una respuesta larga que sigue llegando no se corta por llegar a los 30 s de reloj.
- El mensaje de error no incluye el cuerpo que devuelve el proveedor.

Anthropic recibe el `system` aparte del resto de los mensajes. Si hay dos turnos seguidos del mismo rol, se unen en uno solo. `temperature` se manda a OpenAI. El SDK actual de Anthropic (`2.20`) no acepta ese parámetro: mandarlo haría fallar la llamada, así que el adaptador no lo envía. `max_tokens` sí va a los dos.

## Pruebas

No llaman a la API:

```powershell
python -m unittest discover -s tests -v
```
