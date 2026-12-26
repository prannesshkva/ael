# -*- coding: utf-8 -*-
"""
Ael Universal Hybrid Frontier API Accelerator Proxy (`ael serve`)
=================================================================
Drop-in local or Kubernetes microservice speaking:
  1. OpenAI API     : POST /v1/chat/completions, GET /v1/models
  2. Anthropic API  : POST /v1/messages (native Claude Code `ANTHROPIC_BASE_URL` support!)
  3. Ollama API     : POST /api/chat, GET /api/tags
  4. Ael Manifold   : POST /v1/ael/ingest, POST /v1/ael/ingest-dir, POST /v1/ael/retrieve, GET /v1/ael/stats
  5. K8s / Prom     : GET /v1/health/live, GET /v1/health/ready, GET /metrics

How Acceleration Works Automatically:
  - Mode 1 (Pre-Ingested Workspace): Run `ael ingest --dir ./monorepo` or `POST /v1/ael/ingest`.
    Every query retrieves only the top-k anchor-centered micro-windows (~2,048 tokens) from the
    2M-10M+ token manifold before calling ANY upstream Frontier or Local model.
  - Mode 2 (Zero-Config Inline Prompt Intercept): When an IDE, agent, or SDK sends an inline
    prompt exceeding `AEL_COMPRESS_THRESHOLD_TOKENS` (default 4,096 tokens), Ael automatically
    indexes the oversized context locally via ISOM-R2 + Radix Delta Cache and replaces it with
    the exact retrieved micro-windows, slashing upstream prompt tokens by up to 99.9%.
"""
import hmac
import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ael_engine import __version__
from ael_engine.manifold import DualTierISOMR2Manifold, ManifoldRetrievalResult, estimate_token_count
from ael_engine.mcp_server import McpSessionPool, handle_mcp_request
from ael_engine.sources import ingest_remote_source
from ael_engine.providers import (
    dispatch_chat_completion,
    resolve_upstream_target,
    stream_chat_completion_sse,
)

app = FastAPI(
    title="Ael — Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "Mcp-Session-Id",
        "x-ael-tokens-original",
        "x-ael-tokens-forwarded",
        "x-ael-tokens-saved",
        "x-ael-compression-ratio",
        "x-ael-retrieval-ms",
    ],
)


class EngineState:
    def __init__(self) -> None:
        self.boot_time = int(time.time())
        self.manifold = DualTierISOMR2Manifold(
            chunk_tokens=int(os.environ.get("AEL_CHUNK_TOKENS", "2048")),
            micro_window_tokens=int(os.environ.get("AEL_MICRO_WINDOW_TOKENS", "1536")),
            default_top_k=int(os.environ.get("AEL_TOP_K", "3")),
            persist_path=os.environ.get("AEL_PERSIST_PATH") or None,
        )
        self.inline_manifold = DualTierISOMR2Manifold(
            chunk_tokens=int(os.environ.get("AEL_CHUNK_TOKENS", "2048")),
            micro_window_tokens=int(os.environ.get("AEL_MICRO_WINDOW_TOKENS", "1536")),
            default_top_k=int(os.environ.get("AEL_TOP_K", "3")),
        )
        # Share the O(1) SHA-256 Radix Delta Cache across workspace & inline turns!
        self.inline_manifold.radix_cache = self.manifold.radix_cache
        self.compress_threshold_tokens = int(os.environ.get("AEL_COMPRESS_THRESHOLD_TOKENS", "4096"))
        # Default reference price ($3.00 / 1M input tokens — standard frontier mid/flagship baseline)
        self.ref_price_per_million_usd = float(os.environ.get("AEL_REF_PRICE_PER_1M_USD", "3.00"))
        self.mcp_sessions = McpSessionPool(
            max_sessions=int(os.environ.get("AEL_MCP_MAX_SESSIONS", "128")),
            ttl_seconds=int(os.environ.get("AEL_MCP_SESSION_TTL_SEC", "3600")),
            shared_radix_cache=self.manifold.radix_cache,
            persist_dir=os.environ.get("AEL_PERSIST_DIR") or None,
        )
        self.allowed_workspace_root = os.environ.get("AEL_ALLOWED_WORKSPACE_ROOT", "/workspace")
        self.gateway_api_key = (os.environ.get("AEL_GATEWAY_API_KEY") or "").strip()

        self.requests_total: int = 0
        self.accelerated_requests_total: int = 0
        self.tokens_original_total: int = 0
        self.tokens_forwarded_total: int = 0
        self.tokens_saved_total: int = 0


STATE = EngineState()


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class IngestTextRequest(BaseModel):
    context: str
    source_label: Optional[str] = "api_stream"
    reset: Optional[bool] = True


class IngestDirRequest(BaseModel):
    directory: str
    reset: Optional[bool] = True


class RememberRequest(BaseModel):
    content: str
    topic: Optional[str] = "general"
    kind: Optional[str] = "decision"


class IngestSourceRequest(BaseModel):
    source: str
    ref: Optional[str] = None
    reset: Optional[bool] = False


class ReadSpanRequest(BaseModel):
    source_contains: Optional[str] = None
    symbol_or_query: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    context_lines: int = 25


class RetrieveRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    micro_window_tokens: Optional[int] = None


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    stream: Optional[bool] = False
    temperature: Optional[float] = 0.2
    top_p: Optional[float] = None
    max_tokens: Optional[int] = 2048
    ael_accelerate: Optional[bool] = True
    ael_top_k: Optional[int] = None


class AnthropicMessagesRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    max_tokens: int = 2048
    temperature: Optional[float] = 0.2
    stream: Optional[bool] = False


# ---------------------------------------------------------------------------
# Core Message Compression / Acceleration Pipeline
# ---------------------------------------------------------------------------
def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def accelerate_messages(
    messages: List[Dict[str, Any]],
    enable_acceleration: bool = True,
    top_k: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Optional[ManifoldRetrievalResult]]:
    """
    Transparently compresses oversized inline message payloads OR injects salient
    micro-windows from a pre-ingested 2M+ workspace manifold.
    """
    if not enable_acceleration or not messages:
        return messages, None

    normalized = [{"role": m.get("role", "user"), "content": _flatten_content(m.get("content", ""))} for m in messages]
    total_inline_tokens = sum(estimate_token_count(m["content"]) for m in normalized)

    # Extract the user's active question from the final user turn (last ~1,500 chars if huge dump)
    last_user_idx = max(
        (i for i, m in enumerate(normalized) if m["role"] == "user"),
        default=len(normalized) - 1,
    )
    last_user_text = normalized[last_user_idx]["content"]

    # Case A: Huge inline context sent inside the API request (> threshold tokens)
    if total_inline_tokens >= STATE.compress_threshold_tokens:
        # Separate trailing question from massive inline corpus
        if len(last_user_text) > 2400:
            # Look for explicit Question:/Query:/Task: marker near the tail, else take last 1,600 chars as query
            tail_window = last_user_text[-4000:]
            q_pos = -1
            for marker in ("Question:", "QUESTION:", "Task:", "TASK:", "Query:", "User Request:"):
                idx = tail_window.rfind(marker)
                if idx != -1:
                    q_pos = len(last_user_text) - len(tail_window) + idx
                    break
            if q_pos != -1:
                inline_corpus_tail = last_user_text[:q_pos]
                active_query = last_user_text[q_pos:].strip()
            else:
                inline_corpus_tail = last_user_text[:-1600]
                active_query = last_user_text[-1600:].strip()
        else:
            inline_corpus_tail = ""
            active_query = last_user_text

        docs_to_index: List[Tuple[str, str]] = []
        preserved_system: List[str] = []
        for idx, msg in enumerate(normalized):
            tok_cnt = estimate_token_count(msg["content"])
            if idx == last_user_idx:
                if inline_corpus_tail.strip():
                    docs_to_index.append((f"turn_{idx}_context", inline_corpus_tail))
            elif msg["role"] == "system" and tok_cnt < 1024:
                preserved_system.append(msg["content"])
            elif tok_cnt >= 512:
                docs_to_index.append((f"turn_{idx}_{msg['role']}", msg["content"]))

        if docs_to_index:
            req_manifold = DualTierISOMR2Manifold(
                chunk_tokens=STATE.manifold.chunk_tokens,
                micro_window_tokens=STATE.manifold.micro_window_tokens,
                default_top_k=STATE.manifold.default_top_k,
            )
            req_manifold.radix_cache = STATE.manifold.radix_cache
            req_manifold.ingest_documents(docs_to_index, reset=True)
            retrieval = req_manifold.retrieve(active_query, top_k=top_k)

            rebuilt: List[Dict[str, Any]] = []
            if preserved_system:
                rebuilt.append({"role": "system", "content": "\n\n".join(preserved_system)})
            rebuilt.append(
                {
                    "role": "user",
                    "content": (
                        f"Relevant Salient Excerpts (Retrieved via Ael ISOM-R2 from "
                        f"{retrieval.original_tokens:,} tokens -> {retrieval.compressed_tokens:,} tokens):\n\n"
                        f"{retrieval.assembled_context}\n\n"
                        f"{active_query}"
                    ),
                }
            )
            return rebuilt, retrieval

    # Case B: Short user question querying a pre-ingested 2M+ workspace manifold
    if STATE.manifold.total_tokens_indexed > 0 and len( STATE.manifold.chunks ) > 0:
        retrieval = STATE.manifold.retrieve(last_user_text, top_k=top_k)
        rebuilt = list(normalized)
        rebuilt[last_user_idx] = {
            "role": "user",
            "content": (
                f"Workspace Context (Retrieved via Ael ISOM-R2 from "
                f"{retrieval.original_tokens:,} indexed tokens -> {retrieval.compressed_tokens:,} salient tokens):\n\n"
                f"{retrieval.assembled_context}\n\n"
                f"User Request:\n{last_user_text}"
            ),
        }
        return rebuilt, retrieval

    return normalized, None


def _extract_auth_headers(request: Request) -> Tuple[Optional[str], Optional[str]]:
    auth = request.headers.get("authorization", "")
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else None
    anth_key = request.headers.get("x-api-key")
    return bearer, anth_key


def _record_telemetry(messages_in: List[Dict[str, Any]], retrieval: Optional[ManifoldRetrievalResult]) -> None:
    STATE.requests_total += 1
    if retrieval is not None and retrieval.tokens_saved > 0:
        STATE.accelerated_requests_total += 1
        STATE.tokens_original_total += retrieval.original_tokens
        STATE.tokens_forwarded_total += retrieval.compressed_tokens
        STATE.tokens_saved_total += retrieval.tokens_saved
    else:
        raw_toks = sum(estimate_token_count(_flatten_content(m.get("content", ""))) for m in messages_in)
        STATE.tokens_original_total += raw_toks
        STATE.tokens_forwarded_total += raw_toks


# ---------------------------------------------------------------------------
# Health, Telemetry & Prometheus Metrics Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
async def root_banner():
    return {
        "service": "ael",
        "version": __version__,
        "role": "Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)",
        "tier": STATE.manifold.active_tier,
        "workspace_tokens_indexed": STATE.manifold.total_tokens_indexed,
        "tokens_saved_total": STATE.tokens_saved_total,
    }


@app.get("/v1/health/live")
async def health_live():
    return {"status": "live", "uptime_seconds": int(time.time()) - STATE.boot_time}


@app.get("/v1/health/ready")
async def health_ready():
    return {
        "status": "ready",
        "version": __version__,
        "isom_r2_tier": STATE.manifold.active_tier,
        "workspace_chunks": len(STATE.manifold.chunks),
        "radix_cache_entries": STATE.manifold.radix_cache.size,
    }


@app.get("/v1/ael/stats")
async def ael_stats():
    usd_saved = (STATE.tokens_saved_total / 1_000_000.0) * STATE.ref_price_per_million_usd
    ratio = (
        round(STATE.tokens_original_total / float(max(1, STATE.tokens_forwarded_total)), 2)
        if STATE.tokens_original_total > 0
        else 1.0
    )
    return {
        "version": __version__,
        "tier": STATE.manifold.active_tier,
        "cayley_orthogonality_error": STATE.manifold.manifold.orthogonality_error(),
        "workspace_tokens_indexed": STATE.manifold.total_tokens_indexed,
        "workspace_chunks_indexed": len(STATE.manifold.chunks),
        "radix_cache_entries": STATE.manifold.radix_cache.size,
        "radix_cache_hits": STATE.manifold.radix_cache.cache_hits,
        "requests_total": STATE.requests_total,
        "accelerated_requests_total": STATE.accelerated_requests_total,
        "tokens_original_total": STATE.tokens_original_total,
        "tokens_forwarded_total": STATE.tokens_forwarded_total,
        "tokens_saved_total": STATE.tokens_saved_total,
        "effective_compression_ratio": ratio,
        "estimated_frontier_usd_saved": round(usd_saved, 4),
    }


@app.get("/metrics")
async def prometheus_metrics():
    usd_saved = (STATE.tokens_saved_total / 1_000_000.0) * STATE.ref_price_per_million_usd
    lines = [
        "# HELP ael_requests_total Total LLM API requests handled by Ael.",
        "# TYPE ael_requests_total counter",
        f"ael_requests_total {STATE.requests_total}",
        "# HELP ael_accelerated_requests_total Requests compressed by ISOM-R2.",
        "# TYPE ael_accelerated_requests_total counter",
        f"ael_accelerated_requests_total {STATE.accelerated_requests_total}",
        "# HELP ael_tokens_original_total Raw context tokens before ISOM-R2 compression.",
        "# TYPE ael_tokens_original_total counter",
        f"ael_tokens_original_total {STATE.tokens_original_total}",
        "# HELP ael_tokens_forwarded_total Salient micro-window tokens forwarded to upstream models.",
        "# TYPE ael_tokens_forwarded_total counter",
        f"ael_tokens_forwarded_total {STATE.tokens_forwarded_total}",
        "# HELP ael_tokens_saved_total Prompt tokens eliminated by ISOM-R2.",
        "# TYPE ael_tokens_saved_total counter",
        f"ael_tokens_saved_total {STATE.tokens_saved_total}",
        "# HELP ael_estimated_usd_saved_total Estimated Frontier API USD saved.",
        "# TYPE ael_estimated_usd_saved_total gauge",
        f"ael_estimated_usd_saved_total {usd_saved:.6f}",
        "# HELP ael_radix_cache_hits_total O(1) SHA-256 Radix delta cache hits.",
        "# TYPE ael_radix_cache_hits_total counter",
        f"ael_radix_cache_hits_total {STATE.manifold.radix_cache.cache_hits}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


# ---------------------------------------------------------------------------
# Ael ISOM-R2 Workspace Ingestion & Direct Retrieval Endpoints
# ---------------------------------------------------------------------------
@app.post("/v1/ael/ingest")
async def ingest_text_endpoint(req: IngestTextRequest):
    return STATE.manifold.ingest(req.context, source_label=req.source_label or "api_stream", reset=bool(req.reset))


@app.post("/v1/ael/ingest-dir")
async def ingest_dir_endpoint(req: IngestDirRequest):
    if not os.path.isdir(req.directory):
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.directory}")
    return STATE.manifold.ingest_directory(req.directory, reset=bool(req.reset))


@app.post("/v1/ael/remember")
async def remember_endpoint(req: RememberRequest):
    try:
        return STATE.manifold.remember(
            content=req.content,
            topic=req.topic or "general",
            kind=req.kind or "decision",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/ael/ingest-source")
async def ingest_source_endpoint(req: IngestSourceRequest):
    try:
        source_kind, docs = ingest_remote_source(
            source=req.source,
            ref=req.ref,
            github_token=os.environ.get("GITHUB_TOKEN") or None,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stats = STATE.manifold.ingest_documents(docs, reset=bool(req.reset))
    stats["source_kind"] = source_kind
    stats["documents_fetched"] = len(docs)
    return stats


@app.get("/v1/ael/sources")
async def list_sources_endpoint(limit: int = 50):
    return STATE.manifold.list_sources(limit=limit)


@app.post("/v1/ael/read-span")
async def read_span_endpoint(req: ReadSpanRequest):
    try:
        return STATE.manifold.read_span(
            source_contains=req.source_contains,
            symbol_or_query=req.symbol_or_query,
            start_line=req.start_line,
            end_line=req.end_line,
            context_lines=req.context_lines,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/ael/retrieve")
async def retrieve_endpoint(req: RetrieveRequest):
    res = STATE.manifold.retrieve(req.query, top_k=req.top_k, micro_window_tokens=req.micro_window_tokens)
    return {
        "query": res.query,
        "extracted_entities": res.extracted_entities,
        "original_tokens": res.original_tokens,
        "compressed_tokens": res.compressed_tokens,
        "tokens_saved": res.tokens_saved,
        "reduction_percent": res.reduction_percent,
        "compression_ratio": res.compression_ratio,
        "retrieval_ms": res.retrieval_ms,
        "hits": [
            {
                "chunk_id": h.chunk_id,
                "score": h.score,
                "matched_entities": h.matched_entities,
                "token_range": list(h.token_range),
                "source_label": h.source_label,
                "excerpt": h.excerpt,
            }
            for h in res.hits
        ],
    }


# ---------------------------------------------------------------------------
# OpenAI Compatible Endpoints (/v1/models, /v1/chat/completions)
# ---------------------------------------------------------------------------
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "openai/gpt-4.1", "object": "model", "owned_by": "ael-hybrid-accelerator"},
            {"id": "anthropic/claude-sonnet-4-5", "object": "model", "owned_by": "ael-hybrid-accelerator"},
            {"id": "gemini/gemini-2.5-pro", "object": "model", "owned_by": "ael-hybrid-accelerator"},
            {"id": "deepseek/deepseek-chat", "object": "model", "owned_by": "ael-hybrid-accelerator"},
            {"id": "ollama/qwen3-coder", "object": "model", "owned_by": "ael-hybrid-accelerator"},
            {"id": "vllm/default", "object": "model", "owned_by": "ael-hybrid-accelerator"},
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions_endpoint(req: ChatCompletionRequest, request: Request, response: Response):
    bearer, anth_key = _extract_auth_headers(request)
    target = resolve_upstream_target(req.model, inbound_bearer=bearer, inbound_anthropic_key=anth_key)

    accelerated_msgs, retrieval = accelerate_messages(
        req.messages,
        enable_acceleration=bool(req.ael_accelerate),
        top_k=req.ael_top_k,
    )
    _record_telemetry(req.messages, retrieval)

    accel_headers: Dict[str, str] = {}
    if retrieval is not None:
        accel_headers = {
            "x-ael-tokens-original": str(retrieval.original_tokens),
            "x-ael-tokens-forwarded": str(retrieval.compressed_tokens),
            "x-ael-tokens-saved": str(retrieval.tokens_saved),
            "x-ael-compression-ratio": f"{retrieval.compression_ratio}x",
            "x-ael-retrieval-ms": str(retrieval.retrieval_ms),
        }

    if req.stream:
        return StreamingResponse(
            stream_chat_completion_sse(
                target=target,
                messages=accelerated_msgs,
                temperature=req.temperature or 0.2,
                max_tokens=req.max_tokens or 2048,
            ),
            media_type="text/event-stream",
            headers=accel_headers,
        )

    try:
        upstream_resp = await dispatch_chat_completion(
            target=target,
            messages=accelerated_msgs,
            temperature=0.2 if req.temperature is None else req.temperature,
            max_tokens=req.max_tokens or 2048,
            top_p=req.top_p,
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code, detail=exc.response.text) from exc

    upstream_resp.pop("_raw_anthropic", None)
    if retrieval is not None:
        for hk, hv in accel_headers.items():
            response.headers[hk] = hv
        upstream_resp["ael_acceleration"] = {
            "original_tokens": retrieval.original_tokens,
            "forwarded_tokens": retrieval.compressed_tokens,
            "tokens_saved": retrieval.tokens_saved,
            "reduction_percent": retrieval.reduction_percent,
            "compression_ratio": retrieval.compression_ratio,
            "retrieved_chunks": [h.chunk_id for h in retrieval.hits],
            "retrieval_ms": retrieval.retrieval_ms,
            "tier": retrieval.tier_used,
        }
    return upstream_resp


# ---------------------------------------------------------------------------
# Native Anthropic Messages Endpoint (/v1/messages for Claude Code & Anthropic SDK!)
# ---------------------------------------------------------------------------
@app.post("/v1/messages")
async def anthropic_messages_endpoint(req: AnthropicMessagesRequest, request: Request, response: Response):
    bearer, anth_key = _extract_auth_headers(request)
    override_provider = os.environ.get("AEL_UPSTREAM_PROVIDER", "").strip().lower()
    override_model = os.environ.get("AEL_UPSTREAM_MODEL", "").strip()
    if "/" in req.model or req.model.startswith("mock/"):
        model_str = req.model
    elif override_provider:
        model_str = f"{override_provider}/{override_model or req.model}"
    elif (anth_key or bearer or "").startswith("gsk_"):
        model_str = f"groq/{override_model or 'qwen/qwen3.8-27b'}"
    else:
        model_str = f"anthropic/{req.model}"
    target = resolve_upstream_target(model_str, inbound_bearer=bearer, inbound_anthropic_key=anth_key)

    combined_msgs: List[Dict[str, Any]] = []
    if req.system:
        combined_msgs.append({"role": "system", "content": _flatten_content(req.system)})
    combined_msgs.extend(req.messages)

    accelerated_msgs, retrieval = accelerate_messages(combined_msgs, enable_acceleration=True)
    _record_telemetry(combined_msgs, retrieval)

    try:
        oai_resp = await dispatch_chat_completion(
            target=target,
            messages=accelerated_msgs,
            temperature=0.2 if req.temperature is None else req.temperature,
            max_tokens=req.max_tokens,
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code, detail=exc.response.text) from exc

    accel_headers: Dict[str, str] = {}
    if retrieval is not None:
        accel_headers = {
            "x-ael-tokens-saved": str(retrieval.tokens_saved),
            "x-ael-compression-ratio": f"{retrieval.compression_ratio}x",
        }
        for hk, hv in accel_headers.items():
            response.headers[hk] = hv

    if req.stream and "_raw_anthropic" not in oai_resp:
        text_out = oai_resp["choices"][0]["message"]["content"]
        usage = oai_resp.get("usage", {})
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))

        async def _anthropic_sse():
            yield (
                "event: message_start\ndata: "
                + json.dumps({
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": req.model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": in_tok, "output_tokens": 0},
                    },
                })
                + "\n\n"
            )
            yield (
                "event: content_block_start\ndata: "
                + json.dumps({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
                + "\n\n"
            )
            for i in range(0, max(1, len(text_out)), 256):
                chunk = text_out[i : i + 256]
                yield (
                    "event: content_block_delta\ndata: "
                    + json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": chunk}})
                    + "\n\n"
                )
            yield "event: content_block_stop\ndata: " + json.dumps({"type": "content_block_stop", "index": 0}) + "\n\n"
            yield (
                "event: message_delta\ndata: "
                + json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": out_tok}})
                + "\n\n"
            )
            yield "event: message_stop\ndata: " + json.dumps({"type": "message_stop"}) + "\n\n"

        return StreamingResponse(_anthropic_sse(), media_type="text/event-stream", headers=accel_headers)

    if "_raw_anthropic" in oai_resp:
        return oai_resp["_raw_anthropic"]

    text_out = oai_resp["choices"][0]["message"]["content"]
    usage = oai_resp.get("usage", {})
    return {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": req.model,
        "content": [{"type": "text", "text": text_out}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ---------------------------------------------------------------------------
# Ollama Compatibility Endpoints (/api/tags, /api/chat)
# ---------------------------------------------------------------------------
@app.get("/api/tags")
async def ollama_tags():
    return {
        "models": [
            {
                "name": "ael-frontier-accelerator:latest",
                "model": "ael-frontier-accelerator:latest",
                "modified_at": "2026-12-24T00:00:00Z",
                "size": 150_000_000,
                "digest": "sha256:ael_isom_r2_hybrid_frontier",
                "details": {"family": "isom_r2", "parameter_size": "2M-10M Context"},
            }
        ]
    }


@app.post("/api/chat")
async def ollama_chat(request: Request):
    body = await request.json()
    bearer, anth_key = _extract_auth_headers(request)
    target = resolve_upstream_target(body.get("model"), inbound_bearer=bearer, inbound_anthropic_key=anth_key)
    msgs = body.get("messages", [])
    accelerated_msgs, retrieval = accelerate_messages(msgs, enable_acceleration=True)
    _record_telemetry(msgs, retrieval)
    res = await dispatch_chat_completion(target=target, messages=accelerated_msgs)
    return {
        "model": body.get("model", target.model),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "message": {"role": "assistant", "content": res["choices"][0]["message"]["content"]},
        "done": True,
    }


# ---------------------------------------------------------------------------
# Zero-Download Remote Streamable-HTTP MCP Endpoint (/mcp)
# Session-Isolated (Mcp-Session-Id) + Realpath Workspace Sandbox
# ---------------------------------------------------------------------------
def _verify_mcp_gateway_key(request: Request) -> None:
    expected = (os.environ.get("AEL_GATEWAY_API_KEY") or STATE.gateway_api_key or "").strip()
    if not expected:
        return
    auth = request.headers.get("authorization", "")
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    candidate = (
        bearer
        or request.headers.get("x-ael-api-key", "").strip()
        or request.headers.get("x-api-key", "").strip()
        or request.query_params.get("api_key", "").strip()
    )
    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid AEL_GATEWAY_API_KEY required via Bearer header, x-api-key, or ?api_key=.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.get("/mcp")
async def mcp_streamable_get(request: Request):
    _verify_mcp_gateway_key(request)
    accept = (request.headers.get("accept") or "").lower()
    sid = request.headers.get("mcp-session-id") or request.headers.get("x-ael-session-id")
    sid, _ = STATE.mcp_sessions.get_or_create(sid)
    if "text/event-stream" in accept:
        async def _idle_sse():
            yield ": ael-mcp-streamable-http-ready\n\n"

        return StreamingResponse(
            _idle_sse(),
            media_type="text/event-stream",
            headers={"Mcp-Session-Id": sid, "Cache-Control": "no-cache"},
        )
    return JSONResponse(
        {
            "service": "ael",
            "version": __version__,
            "transport": "streamable-http",
            "endpoint": "/mcp",
            "active_isolated_sessions": STATE.mcp_sessions.active_count,
        },
        headers={"Mcp-Session-Id": sid},
    )


@app.post("/mcp")
async def mcp_streamable_post(request: Request):
    _verify_mcp_gateway_key(request)
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON-RPC body: {exc}") from exc

    inbound_sid = request.headers.get("mcp-session-id") or request.headers.get("x-ael-session-id")
    sid, session_manifold = STATE.mcp_sessions.get_or_create(inbound_sid)
    headers = {"Mcp-Session-Id": sid}

    is_batch = isinstance(payload, list)
    requests_list = payload if is_batch else [payload]
    responses: List[Dict[str, Any]] = []

    for item in requests_list:
        if not isinstance(item, dict):
            continue
        resp_item = handle_mcp_request(
            item,
            manifold=session_manifold,
            remote_mode=True,
            allowed_root=STATE.allowed_workspace_root,
            base_manifold=STATE.manifold,
        )
        if resp_item is not None:
            responses.append(resp_item)

    if not responses:
        return Response(status_code=202, headers=headers)

    out_body: Any = responses if is_batch else responses[0]
    accept = (request.headers.get("accept") or "").lower()
    # Return JSON by default (standard Streamable-HTTP fast path); emit SSE only if client exclusively requests SSE
    if "text/event-stream" in accept and "application/json" not in accept:
        async def _sse_reply():
            yield f"event: message\ndata: {json.dumps(out_body)}\n\n"

        return StreamingResponse(
            _sse_reply(),
            media_type="text/event-stream",
            headers={**headers, "Cache-Control": "no-cache"},
        )

    return JSONResponse(content=out_body, headers=headers)


@app.delete("/mcp")
async def mcp_streamable_delete(request: Request):
    _verify_mcp_gateway_key(request)
    sid = request.headers.get("mcp-session-id") or request.headers.get("x-ael-session-id")
    if not sid:
        raise HTTPException(status_code=400, detail="Missing Mcp-Session-Id header.")
    removed = STATE.mcp_sessions.delete(sid)
    return {"deleted": removed, "session_id": sid}
