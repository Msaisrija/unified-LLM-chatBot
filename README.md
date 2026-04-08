# Unified LLM Proxy

Provider-agnostic LLM API built on [LiteLLM](https://github.com/BerriAI/litellm): one REST surface for OpenAI, Anthropic, Gemini, Mistral, Groq, Azure, and others. Model name, API keys, temperature, top-p, max tokens, system prompt, stop sequences, and optional provider `api_base` are all supplied in the **request body** (or Swagger) — no server restart.

Includes **SSE streaming**, **per-request cost estimates** (via LiteLLM), **fallback model chain**, lightweight **request logging with latency**, a **Streamlit** UI (chat + benchmark), and **Docker Compose**.

## Quick start (local)

```bash
cd ChatBot
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

Terminal 1 — API:

```bash
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Terminal 2 — UI:

```bash
set API_BASE=http://127.0.0.1:8000
streamlit run frontend/app.py
```

Open `http://localhost:8501` for the UI, or `http://127.0.0.1:8000/docs` for OpenAPI.

## Docker

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501` (preconfigured to call `http://api:8000` inside the stack)

Copy `.env.example` to `.env` and set keys if you want **server-side defaults**; clients can still pass `api_key` per request.

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness |
| POST | `/v1/chat/completions` | JSON completion + usage + `estimated_cost_usd` + `latency_ms` |
| POST | `/v1/chat/completions/stream` | SSE: token deltas, then `{ done, usage?, estimated_cost_usd? }`, then `[DONE]` |

Example body (try in `/docs`):

```json
{
  "model": "gpt-4o-mini",
  "prompt": "Say hello in one sentence.",
  "api_key": "sk-...",
  "temperature": 0.7,
  "top_p": 1.0,
  "max_tokens": 256,
  "system_prompt": "You are concise.",
  "fallback_models": ["gemini/gemini-2.0-flash"]
}
```

Use `messages` instead of `prompt` for multi-turn. Extra provider fields go under `extra_params`.

## Project layout

```
backend/     FastAPI + LiteLLM
frontend/    Streamlit demo
docker/      Dockerfiles
```

## License

MIT (add a `LICENSE` file if you publish on GitHub).
