# -*- coding: utf-8 -*-
"""
Universal Upstream Frontier & Local Model Adapters
==================================================
Routes ISOM-R2 compressed micro-window payloads to ANY frontier cloud API or
local model runtime using `provider/model` notation or automatic prefix detection:

  - `openai/<model>`      -> https://api.openai.com/v1
  - `anthropic/<model>`   -> https://api.anthropic.com/v1/messages
  - `gemini/<model>`      -> https://generativelanguage.googleapis.com/v1beta/openai
  - `groq/<model>`        -> https://api.groq.com/openai/v1
  - `deepseek/<model>`    -> https://api.deepseek.com/v1
  - `openrouter/<model>`  -> https://openrouter.ai/api/v1
  - `azure/<deployment>`  -> ${AZURE_OPENAI_ENDPOINT}
  - `vllm/<model>`        -> ${VLLM_BASE_URL} (default http://localhost:8001/v1)
  - `ollama/<model>`      -> ${OLLAMA_BASE_URL} (default http://localhost:11434/v1)
  - `mock/<model>`        -> Built-in offline synthesis responder for zero-key verification & CI
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx


def _parse_retry_wait_seconds(headers: httpx.Headers, attempt: int) -> float:
    """Extracts upstream Retry-After / x-ratelimit-reset-tokens delay (capped at 45s)."""
    ra = headers.get("retry-after", "").strip()
    if ra:
        try:
            return min(45.0, max(1.0, float(ra) + 0.5))
        except ValueError:
            pass
    rst = headers.get("x-ratelimit-reset-tokens", "") or headers.get("x-ratelimit-reset-requests", "")
    if rst:
        sec = 0.0
        m_min = re.search(r"(\d+(?:\.\d+)?)m(?!s)", rst)
        m_sec = re.search(r"(\d+(?:\.\d+)?)s", rst)
        m_ms = re.search(r"(\d+(?:\.\d+)?)ms", rst)
        if m_min:
            sec += float(m_min.group(1)) * 60.0
        if m_sec:
            sec += float(m_sec.group(1))
        if m_ms:
            sec += float(m_ms.group(1)) / 1000.0
        if sec > 0:
            return min(45.0, max(1.0, sec + 0.5))
    return min(40.0, 4.0 * (2 ** attempt))


async def _post_with_429_backoff(
    client: httpx.AsyncClient,
    url: str,
    json_payload: Dict[str, Any],
    headers: Dict[str, str],
    max_retries: int = 3,
) -> httpx.Response:
    for attempt in range(max_retries + 1):
        resp = await client.post(url, json=json_payload, headers=headers)
        if resp.status_code != 429 or attempt == max_retries:
            resp.raise_for_status()
            return resp
        wait_s = _parse_retry_wait_seconds(resp.headers, attempt)
        await asyncio.sleep(wait_s)
    raise RuntimeError("Unreachable retry state")


OPENAI_COMPAT_ENDPOINTS: Dict[str, Tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "vllm": ("http://localhost:8001/v1", "VLLM_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY"),
}


@dataclass
class ResolvedTarget:
    provider: str
    model: str
    base_url: str
    api_key: str


def resolve_upstream_target(
    requested_model: Optional[str],
    inbound_bearer: Optional[str] = None,
    inbound_anthropic_key: Optional[str] = None,
) -> ResolvedTarget:
    default_provider = os.environ.get("AEL_UPSTREAM_PROVIDER", "").strip().lower()
    default_model = os.environ.get("AEL_UPSTREAM_MODEL", "gpt-4.1-mini").strip()
    custom_base = os.environ.get("AEL_UPSTREAM_BASE_URL", "").strip()

    raw = (requested_model or default_model).strip()
    if "/" in raw and raw.split("/", 1)[0].lower() in (
        set(OPENAI_COMPAT_ENDPOINTS.keys()) | {"anthropic", "azure", "mock"}
    ):
        provider, model = raw.split("/", 1)
        provider = provider.lower()
    elif default_provider:
        provider, model = default_provider, raw
    elif raw.lower().startswith("claude-"):
        provider, model = "anthropic", raw
    elif raw.lower().startswith("gemini-"):
        provider, model = "gemini", raw
    elif raw.lower().startswith("deepseek-"):
        provider, model = "deepseek", raw
    elif inbound_anthropic_key and not inbound_bearer:
        provider, model = "anthropic", raw
    else:
        provider, model = "openai", raw

    if provider == "mock":
        return ResolvedTarget(provider="mock", model=model, base_url="mock://local", api_key="mock")

    if provider == "anthropic":
        base_url = custom_base or os.environ.get("ANTHROPIC_BASE_URL_UPSTREAM", "https://api.anthropic.com")
        key = inbound_anthropic_key or inbound_bearer or os.environ.get("ANTHROPIC_API_KEY", "")
        return ResolvedTarget(provider="anthropic", model=model, base_url=base_url.rstrip("/"), api_key=key)

    if provider == "azure":
        endpoint = (custom_base or os.environ.get("AZURE_OPENAI_ENDPOINT", "")).rstrip("/")
        key = inbound_bearer or os.environ.get("AZURE_OPENAI_API_KEY", "")
        return ResolvedTarget(provider="azure", model=model, base_url=endpoint, api_key=key)

    default_url, env_key_name = OPENAI_COMPAT_ENDPOINTS.get(provider, ("https://api.openai.com/v1", "OPENAI_API_KEY"))
    if provider == "vllm":
        default_url = os.environ.get("VLLM_BASE_URL", default_url)
    elif provider == "ollama":
        default_url = os.environ.get("OLLAMA_BASE_URL", default_url)

    base_url = (custom_base or default_url).rstrip("/")
    key = inbound_bearer or os.environ.get(env_key_name, "") or ("local" if provider in ("ollama", "vllm") else "")
    return ResolvedTarget(provider=provider, model=model, base_url=base_url, api_key=key)


async def dispatch_chat_completion(
    target: ResolvedTarget,
    messages: List[Dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 2048,
    top_p: Optional[float] = None,
) -> Dict[str, Any]:
    """Dispatches non-streaming chat completion to any resolved Frontier or Local provider."""
    if target.provider == "mock":
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        return {
            "id": f"chatcmpl-ael-{uuid.uuid4().hex[:10]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": f"mock/{target.model}",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"[Ael Mock Synthesis | Model={target.model} | PayloadChars={len(joined)}]",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": max(1, len(joined) // 4),
                "completion_tokens": 14,
                "total_tokens": max(1, len(joined) // 4) + 14,
            },
        }

    if target.provider == "anthropic":
        sys_parts = [str(m["content"]) for m in messages if m.get("role") == "system"]
        convo = [
            {"role": ("assistant" if m.get("role") == "assistant" else "user"), "content": m.get("content", "")}
            for m in messages
            if m.get("role") != "system"
        ]
        if not convo:
            convo = [{"role": "user", "content": "\n".join(sys_parts) or "Hello"}]
            sys_parts = []
        anth_payload: Dict[str, Any] = {
            "model": target.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": convo,
        }
        if sys_parts:
            anth_payload["system"] = "\n\n".join(sys_parts)
        headers = {
            "Content-Type": "application/json",
            "x-api-key": target.api_key,
            "anthropic-version": "2023-06-01",
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await _post_with_429_backoff(client, f"{target.base_url}/v1/messages", anth_payload, headers)
            data = resp.json()
        text_blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        return {
            "id": data.get("id", f"chatcmpl-{uuid.uuid4().hex[:10]}"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": target.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(text_blocks)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
            "_raw_anthropic": data,
        }

    # OpenAI-compatible & Azure Foundry OpenAI endpoints
    if target.provider == "azure":
        api_ver = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
        url = f"{target.base_url}/openai/deployments/{target.model}/chat/completions?api-version={api_ver}"
        headers = {"Content-Type": "application/json", "api-key": target.api_key}
    else:
        url = f"{target.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if target.api_key:
            headers["Authorization"] = f"Bearer {target.api_key}"

    payload: Dict[str, Any] = {
        "model": target.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if top_p is not None:
        payload["top_p"] = top_p

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await _post_with_429_backoff(client, url, payload, headers)
        return resp.json()


async def stream_chat_completion_sse(
    target: ResolvedTarget,
    messages: List[Dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> AsyncGenerator[str, None]:
    """Streams OpenAI-format SSE chunks from any upstream provider (including Anthropic translation)."""
    if target.provider == "mock":
        cmpl_id = f"chatcmpl-ael-{uuid.uuid4().hex[:10]}"
        created = int(time.time())
        tokens = ["[Ael ", "ISOM-R2 ", "Accelerated ", f"{target.model}]"]
        for tok in tokens:
            pkt = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": f"mock/{target.model}",
                "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(pkt)}\n\n"
        stop_pkt = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": f"mock/{target.model}",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(stop_pkt)}\n\n"
        yield "data: [DONE]\n\n"
        return

    if target.provider == "anthropic":
        sys_parts = [str(m["content"]) for m in messages if m.get("role") == "system"]
        convo = [
            {"role": ("assistant" if m.get("role") == "assistant" else "user"), "content": m.get("content", "")}
            for m in messages
            if m.get("role") != "system"
        ]
        anth_payload: Dict[str, Any] = {
            "model": target.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": convo,
            "stream": True,
        }
        if sys_parts:
            anth_payload["system"] = "\n\n".join(sys_parts)
        headers = {
            "Content-Type": "application/json",
            "x-api-key": target.api_key,
            "anthropic-version": "2023-06-01",
        }
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:10]}"
        created = int(time.time())
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{target.base_url}/v1/messages", json=anth_payload, headers=headers) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json:
                        continue
                    try:
                        evt = json.loads(raw_json)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("type") == "content_block_delta":
                        txt = evt.get("delta", {}).get("text", "")
                        if txt:
                            pkt = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": target.model,
                                "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(pkt)}\n\n"
        stop_pkt = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": target.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(stop_pkt)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # OpenAI-compatible SSE stream pass-through
    if target.provider == "azure":
        api_ver = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
        url = f"{target.base_url}/openai/deployments/{target.model}/chat/completions?api-version={api_ver}"
        headers = {"Content-Type": "application/json", "api-key": target.api_key}
    else:
        url = f"{target.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if target.api_key:
            headers["Authorization"] = f"Bearer {target.api_key}"

    payload = {
        "model": target.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=payload, headers=headers) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line:
                    yield f"{line}\n\n"
