"""
Unified LLM Proxy — FastAPI entrypoint.
Run from repository root: python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend.models import ChatCompletionRequest, ErrorDetail, ErrorResponse
from backend.service import _normalize_exception, run_chat_completion, stream_with_fallback

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("unified_llm_proxy")

app = FastAPI(
    title="Unified LLM Proxy",
    description="Provider-agnostic chat completions via LiteLLM. "
    "Configure model, keys, and generation params in the request body.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_latency(request: Request, call_next):
    rid = str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    logger.info(
        "%s %s status=%s latency_ms=%.2f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        ms,
        rid,
    )
    return response


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(body: ChatCompletionRequest):
    """Non-streaming completion. Try `fallback_models` on failure."""
    try:
        result = await run_chat_completion(body)
        logger.info(
            "completion model=%s latency_ms=%s cost=%s",
            result.model,
            result.latency_ms,
            result.estimated_cost_usd,
        )
        return result.model_dump()
    except Exception as e:
        status, err_type, msg = _normalize_exception(e)
        logger.warning("completion_error type=%s msg=%s", err_type, msg)
        return JSONResponse(
            status_code=status,
            content=ErrorResponse(error=ErrorDetail(type=err_type, message=msg)).model_dump(),
        )


async def _sse_stream(body: ChatCompletionRequest) -> AsyncIterator[bytes]:
    try:
        async for line in stream_with_fallback(body):
            yield line.encode("utf-8")
    except Exception as e:
        status, err_type, msg = _normalize_exception(e)
        logger.warning("stream_fatal type=%s msg=%s", err_type, msg)
        err = ErrorResponse(error=ErrorDetail(type=err_type, message=msg))
        yield f"data: {err.model_dump_json()}\n\n".encode("utf-8")


@app.post("/v1/chat/completions/stream")
async def chat_completions_stream(body: ChatCompletionRequest):
    """Server-Sent Events stream. Chunks: `{delta}`, then `{done, usage?, estimated_cost_usd?}`, then `[DONE]`."""
    return StreamingResponse(
        _sse_stream(body),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

