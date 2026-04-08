"""LiteLLM calls, fallback chain, cost estimate, and error normalization."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Optional

import litellm
from litellm import completion_cost

from backend.models import ChatCompletionRequest, ChatCompletionResponse, TokenUsage

logger = logging.getLogger(__name__)

# Quieter LiteLLM in production-like runs; override with LOG_LEVEL=DEBUG
litellm.suppress_debug_info = True


def _usage_from_response(response: Any) -> Optional[TokenUsage]:
    u = getattr(response, "usage", None)
    if u is None:
        return None
    return TokenUsage(
        prompt_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(u, "completion_tokens", 0) or 0),
        total_tokens=int(getattr(u, "total_tokens", 0) or 0),
    )


def _estimate_cost(response: Any) -> Optional[float]:
    try:
        c = completion_cost(completion_response=response)
        if c is None:
            return None
        return round(float(c), 6)
    except Exception:
        return None


def _content_from_response(response: Any) -> str:
    choice0 = response.choices[0]
    msg = getattr(choice0, "message", None)
    if msg is not None and getattr(msg, "content", None) is not None:
        return msg.content or ""
    return getattr(choice0, "text", None) or ""


def _normalize_exception(exc: Exception) -> tuple[int, str, str]:
    """Map provider errors to (http_status, error_type, message)."""
    name = type(exc).__name__
    msg = str(exc) or name

    auth_types = ("AuthenticationError", "InvalidAuthenticationError")
    rate_types = ("RateLimitError",)
    timeout_types = ("Timeout", "ReadTimeout", "ConnectTimeout")
    bad_types = ("BadRequestError", "InvalidRequestError")

    if name in auth_types:
        return 401, "authentication_error", msg
    if name in rate_types:
        return 429, "rate_limit_error", msg
    if name in timeout_types:
        return 504, "timeout_error", msg
    if name in bad_types:
        return 400, "invalid_request_error", msg
    if "Connection" in name or "ConnectError" in name:
        return 502, "connection_error", msg
    if "ServiceUnavailable" in name or "InternalServer" in name:
        return 503, "service_unavailable", msg
    return 502, "provider_error", msg


def _sync_completion(model: str, body: ChatCompletionRequest) -> Any:
    kwargs = body.litellm_kwargs()
    return litellm.completion(
        model=model,
        messages=body.build_litellm_messages(),
        api_key=body.api_key,
        **kwargs,
    )


async def complete_with_fallback(body: ChatCompletionRequest) -> tuple[Any, str]:
    """Returns (litellm response object, model_used)."""
    chain = [body.model, *body.fallback_models]
    last_exc: Optional[Exception] = None
    for m in chain:
        try:
            resp = await asyncio.to_thread(_sync_completion, m, body)
            return resp, m
        except Exception as e:
            last_exc = e
            logger.warning("model_failed model=%s error=%s", m, e)
            continue
    assert last_exc is not None
    raise last_exc


def _stream_kwargs(body: ChatCompletionRequest, model: str) -> dict[str, Any]:
    kw = body.litellm_kwargs()
    if body.stream_include_usage:
        # OpenAI-compatible providers often honor this
        so = kw.get("stream_options") or {}
        if isinstance(so, dict):
            so = {**so, "include_usage": True}
        else:
            so = {"include_usage": True}
        kw["stream_options"] = so
    return kw


async def _stream_one_model(model: str, body: ChatCompletionRequest) -> AsyncIterator[str]:
    """Yield SSE lines (already formatted)."""
    kwargs = _stream_kwargs(body, model)
    response = await litellm.acompletion(
        model=model,
        messages=body.build_litellm_messages(),
        api_key=body.api_key,
        stream=True,
        **kwargs,
    )
    usage_data: Optional[dict[str, Any]] = None
    async for chunk in response:
        delta = ""
        if chunk.choices and len(chunk.choices) > 0:
            d = getattr(chunk.choices[0], "delta", None)
            if d is not None:
                delta = getattr(d, "content", None) or ""
            else:
                delta = getattr(chunk.choices[0], "text", None) or ""
        payload: dict[str, Any] = {"id": getattr(chunk, "id", None), "delta": delta}
        yield f"data: {json.dumps(payload)}\n\n"
        u = getattr(chunk, "usage", None)
        if u is not None:
            usage_data = {
                "prompt_tokens": getattr(u, "prompt_tokens", 0),
                "completion_tokens": getattr(u, "completion_tokens", 0),
                "total_tokens": getattr(u, "total_tokens", 0),
            }

    done: dict[str, Any] = {"done": True, "model": model}
    if usage_data:
        done["usage"] = usage_data
        try:
            from types import SimpleNamespace

            fake = SimpleNamespace(
                model=model,
                usage=SimpleNamespace(
                    prompt_tokens=usage_data.get("prompt_tokens", 0),
                    completion_tokens=usage_data.get("completion_tokens", 0),
                    total_tokens=usage_data.get("total_tokens", 0),
                ),
            )
            est = _estimate_cost(fake)
            if est is not None:
                done["estimated_cost_usd"] = est
        except Exception:
            pass
    yield f"data: {json.dumps(done)}\n\n"
    yield "data: [DONE]\n\n"


async def stream_with_fallback(body: ChatCompletionRequest) -> AsyncIterator[str]:
    chain = [body.model, *body.fallback_models]
    bid = str(uuid.uuid4())
    yield f"data: {json.dumps({'start': True, 'request_id': bid})}\n\n"
    last_exc: Optional[Exception] = None
    for m in chain:
        try:
            async for line in _stream_one_model(m, body):
                yield line
            logger.info("stream_ok model=%s request_id=%s", m, bid)
            return
        except Exception as e:
            last_exc = e
            logger.warning("stream_model_failed model=%s error=%s", m, e)
            err_line = json.dumps(
                {"error": {"model": m, "message": str(e)}}
            )
            yield f"data: {err_line}\n\n"
            continue
    assert last_exc is not None
    raise last_exc


async def run_chat_completion(body: ChatCompletionRequest) -> ChatCompletionResponse:
    t0 = time.perf_counter()
    response, used_model = await complete_with_fallback(body)
    latency_ms = (time.perf_counter() - t0) * 1000
    content = _content_from_response(response)
    usage = _usage_from_response(response)
    cost = _estimate_cost(response)
    cid = str(uuid.uuid4())
    fb = used_model if used_model != body.model else None
    return ChatCompletionResponse(
        id=cid,
        model=used_model,
        content=content,
        usage=usage,
        estimated_cost_usd=cost,
        latency_ms=round(latency_ms, 3),
        fallback_used=fb,
    )
