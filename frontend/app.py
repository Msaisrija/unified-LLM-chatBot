"""
Unified LLM Proxy — Streamlit demo UI.
Run: streamlit run frontend/app.py  (from repo root)
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Iterator

import requests
import streamlit as st

DEFAULT_API = os.environ.get("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="Unified LLM Proxy", layout="wide")
st.title("Unified LLM Proxy")
st.caption("All parameters below are sent to the FastAPI gateway — nothing is hardcoded.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Gateway")
    api_base = st.text_input("API base URL", value=DEFAULT_API).rstrip("/")
    st.header("Model & keys")
    model = st.text_input("Primary model", value="gpt-4o-mini")
    api_key = st.text_input("API key (optional if env is set on server)", type="password")
    api_base_provider = st.text_input("Provider api_base (optional)", value="")
    fb_raw = st.text_area(
        "Fallback models (one per line)",
        value="",
        help="Tried in order if the primary model errors.",
    )
    fallback_models = [x.strip() for x in fb_raw.splitlines() if x.strip()]
    st.header("Generation")
    temperature = st.slider("temperature", 0.0, 2.0, 0.7, 0.05)
    top_p = st.slider("top_p", 0.0, 1.0, 1.0, 0.05)
    max_tokens = st.number_input("max_tokens (0 = omit)", min_value=0, value=1024, step=64)
    system_prompt = st.text_area("system_prompt", value="You are a helpful assistant.")
    stop_raw = st.text_input("stop sequences (comma-separated, optional)", value="")
    stop_list = [s.strip() for s in stop_raw.split(",") if s.strip()]
    stream_toggle = st.toggle("Stream assistant reply (SSE)", value=True)
    st.header("Benchmark")
    bm_m1 = st.text_input("Benchmark model 1", value="gpt-4o-mini")
    bm_m2 = st.text_input("Benchmark model 2", value="gemini/gemini-2.0-flash")
    bm_m3 = st.text_input("Benchmark model 3", value="anthropic/claude-3-5-haiku-20241022")


def build_payload(user_text: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": user_text,
        "temperature": temperature,
        "top_p": top_p,
        "fallback_models": fallback_models,
        "system_prompt": system_prompt or None,
    }
    if api_key:
        payload["api_key"] = api_key
    if api_base_provider.strip():
        payload["api_base"] = api_base_provider.strip()
    if max_tokens > 0:
        payload["max_tokens"] = int(max_tokens)
    if stop_list:
        payload["stop"] = stop_list
    return payload


def parse_sse_lines(resp: requests.Response) -> Iterator[dict[str, Any]]:
    buf = ""
    for raw in resp.iter_lines(decode_unicode=True):
        if not raw:
            continue
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


tab_chat, tab_bench = st.tabs(["Chat", "Benchmark"])

with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if prompt := st.chat_input("Message"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        body = build_payload(prompt)
        assistant_placeholder = st.chat_message("assistant")
        full = ""

        try:
            if stream_toggle:
                with assistant_placeholder:
                    box = st.empty()
                    with requests.post(
                        f"{api_base}/v1/chat/completions/stream",
                        json=body,
                        stream=True,
                        timeout=300,
                    ) as r:
                        r.raise_for_status()
                        for ev in parse_sse_lines(r):
                            if "delta" in ev and ev["delta"]:
                                full += ev["delta"]
                                box.markdown(full + "▌")
                            if ev.get("done"):
                                if ev.get("usage"):
                                    st.caption(f"usage: {ev['usage']}")
                                if ev.get("estimated_cost_usd") is not None:
                                    st.caption(f"est. cost USD: {ev['estimated_cost_usd']}")
                        box.markdown(full)
            else:
                t0 = time.perf_counter()
                r = requests.post(
                    f"{api_base}/v1/chat/completions",
                    json=body,
                    timeout=300,
                )
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code >= 400:
                    full = r.text
                    assistant_placeholder.error(full)
                else:
                    data = r.json()
                    full = data.get("content", "")
                    assistant_placeholder.markdown(full)
                    assistant_placeholder.caption(
                        f"latency_ms: {data.get('latency_ms')} | "
                        f"cost: {data.get('estimated_cost_usd')} | "
                        f"fallback_used: {data.get('fallback_used')}"
                    )
        except requests.RequestException as e:
            full = f"**Request error:** {e}"
            assistant_placeholder.error(full)

        st.session_state.messages.append({"role": "assistant", "content": full})

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

with tab_bench:
    st.write("Same prompt, three models — compares latency, usage, and estimated cost.")
    bench_prompt = st.text_area("Benchmark prompt", value="Explain what an LLM gateway is in 3 bullet points.")
    bench_key = st.text_input("Shared API key for benchmark (if needed)", type="password")

    def bench_payload(mname: str) -> dict[str, Any]:
        p = build_payload(bench_prompt)
        p["model"] = mname
        if bench_key:
            p["api_key"] = bench_key
        elif api_key:
            p["api_key"] = api_key
        return p

    if st.button("Run benchmark"):
        rows = []
        for label, mname in [("A", bm_m1), ("B", bm_m2), ("C", bm_m3)]:
            if not mname.strip():
                continue
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"{api_base}/v1/chat/completions",
                    json=bench_payload(mname.strip()),
                    timeout=300,
                )
                wall_ms = (time.perf_counter() - t0) * 1000
                if r.status_code >= 400:
                    rows.append(
                        {
                            "run": label,
                            "model": mname,
                            "error": r.text[:500],
                            "wall_ms": round(wall_ms, 2),
                        }
                    )
                else:
                    d = r.json()
                    rows.append(
                        {
                            "run": label,
                            "model": d.get("model"),
                            "latency_ms": d.get("latency_ms"),
                            "wall_ms": round(wall_ms, 2),
                            "cost_usd": d.get("estimated_cost_usd"),
                            "usage": d.get("usage"),
                            "content": d.get("content") or "",
                        }
                    )
            except requests.RequestException as e:
                rows.append({"run": label, "model": mname, "error": str(e)})
        st.dataframe(
            [{k: v for k, v in row.items() if k != "content"} for row in rows],
            use_container_width=True,
        )
        for row in rows:
            if row.get("content"):
                with st.expander(f"Full response — {row.get('model')}"):
                    st.write(row["content"])
