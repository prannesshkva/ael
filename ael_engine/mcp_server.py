# -*- coding: utf-8 -*-
"""
Ael Built-In Model Context Protocol (MCP) Server (`ael mcp` & `POST /mcp`)
==========================================================================
Zero-dependency JSON-RPC 2.0 MCP server supporting BOTH:
  1. Local `stdio` (`ael mcp` / `uvx ael-engine mcp`)
  2. Multi-tenant, session-isolated Streamable-HTTP (`POST /mcp` on `ael serve`)
     with LRU session eviction, zero-migration shared workspace fallback, and
     strict realpath directory sandboxing.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from ael_engine import __version__
from ael_engine.manifold import DualTierISOMR2Manifold, IndexedChunk, RadixChunkDeltaCache
from ael_engine.sources import ingest_remote_source


MCP_MANIFOLD = DualTierISOMR2Manifold(
    persist_path=os.environ.get("AEL_PERSIST_PATH") or None,
)

SUPPORTED_MCP_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")

MCP_TOOLS = [
    {
        "name": "ael_remember",
        "description": (
            "Persists an everyday product decision, architecture choice, PRD requirement, API contract, "
            "metric/date/pricing decision, bug root-cause, or chat takeaway incrementally into the ISOM-R2 "
            "working memory manifold (with automatic deduplication and optional zero-migration JSONL journaling)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Verbatim decision, spec detail, root-cause, requirement, or note to remember.",
                },
                "topic": {
                    "type": "string",
                    "description": "Short topic/feature tag (e.g. 'auth-sso', 'pricing-v2', 'release-timeline').",
                    "default": "general",
                },
                "kind": {
                    "type": "string",
                    "description": "Category: 'decision', 'spec', 'bug', 'note', or 'chat'.",
                    "enum": ["decision", "spec", "bug", "note", "chat"],
                    "default": "decision",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "ael_ingest_source",
        "description": (
            "Streams and indexes any public HTTPS documentation page, spec URL, raw file URL, or GitHub "
            "repository (`owner/repo` or `https://github.com/owner/repo`) directly into the ISOM-R2 manifold "
            "in RAM with SSRF protection and zero local cloning. Defaults to `reset: false` so everyday context accumulates."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Public `https://...` URL or GitHub repo (`owner/repo` or `https://github.com/owner/repo`).",
                },
                "ref": {
                    "type": "string",
                    "description": "Optional Git branch, tag, or commit SHA when `source` is a GitHub repository.",
                },
                "reset": {
                    "type": "boolean",
                    "description": "If true, clears prior session context before indexing (default false).",
                    "default": False,
                },
            },
            "required": ["source"],
        },
    },
    {
        "name": "ael_ingest_directory",
        "description": (
            "Streams and indexes a repository or multi-million-token directory into "
            "the bounded ISOM-R2 Lie-manifold + O(1) SHA-256 Radix delta cache (<200 MB RAM). "
            "On remote HTTP servers, paths are strictly sandboxed under the allowed workspace root."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Path to the repository/directory to index."},
                "reset": {"type": "boolean", "description": "Clear previous session index first (default true).", "default": True},
            },
            "required": ["directory"],
        },
    },
    {
        "name": "ael_ingest_text",
        "description": "Indexes a large text, PRD, meeting transcript, log dump, or multi-file bundle into your ISOM-R2 manifold.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "context": {"type": "string", "description": "Raw text, spec, or codebase dump to stream into ISOM-R2."},
                "source_label": {"type": "string", "default": "mcp_stream"},
                "reset": {"type": "boolean", "default": False},
            },
            "required": ["context"],
        },
    },
    {
        "name": "ael_retrieve_salient_windows",
        "description": (
            "Performs Submodular Entity-Balanced Multi-Hop Retrieval across all indexed chat memories, PRDs, "
            "decisions, URLs, and up to 10M repository tokens, returning exact anchor-centered verbatim micro-windows."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Multi-hop product, decision, doc, or engineering query."},
                "top_k": {"type": "integer", "description": "Number of micro-windows to retrieve (default 3).", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ael_list_sources",
        "description": (
            "Lists exact provenance for all indexed GitHub repositories, HTTPS URLs, workspace directories, "
            "and persistent `memory/*` decision/spec/bug records, including file counts, token counts, and UTC timestamps."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Maximum source groups to return (default 50).", "default": 50},
            },
        },
    },
    {
        "name": "ael_read_span",
        "description": (
            "Surgically reads a verbatim line-numbered function definition, symbol reference, or exact line range "
            "directly from the indexed ISOM-R2 manifold (zero disk I/O). Use this immediately when a retrieved "
            "window calls a helper function whose body wasn't included (e.g. `_is_https_redirect`)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_contains": {"type": "string", "description": "Optional file path or label substring (e.g. `httpx/_client.py`)."},
                "symbol_or_query": {"type": "string", "description": "Optional exact symbol name or substring to locate (prefers definitions)."},
                "start_line": {"type": "integer", "description": "Optional 1-indexed start line when reading a range."},
                "end_line": {"type": "integer", "description": "Optional 1-indexed end line when reading a range."},
                "context_lines": {"type": "integer", "description": "Lines of surrounding context (default 25, max 120).", "default": 25},
            },
        },
    },
    {
        "name": "ael_manifold_stats",
        "description": "Returns ISOM-R2 indexed token count, scope/provenance summary, Radix delta cache hits, memory persistence status, and SO(16) Cayley orthogonality telemetry.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class McpSessionPool:
    """
    Thread-safe bounded LRU pool of isolated per-session ISOM-R2 manifolds.
    Guarantees zero cross-user context leakage on shared remote `/mcp` gateways
    while preventing unbounded RAM growth via LRU + idle-TTL eviction.
    """

    def __init__(
        self,
        max_sessions: int = 128,
        ttl_seconds: int = 3600,
        shared_radix_cache: Optional[RadixChunkDeltaCache] = None,
        persist_dir: Optional[str] = None,
    ) -> None:
        self.max_sessions = max(4, max_sessions)
        self.ttl_seconds = max(60, ttl_seconds)
        self.shared_radix_cache = shared_radix_cache
        self.persist_dir = Path(persist_dir).resolve() if persist_dir else None
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, Tuple[DualTierISOMR2Manifold, float]]" = OrderedDict()

    def _session_journal_path(self, sid: str) -> Optional[Path]:
        if self.persist_dir is None:
            return None
        safe_sid = re.sub(r"[^A-Za-z0-9_\-]", "_", sid)[:80] or "default_session"
        return (self.persist_dir / f"{safe_sid}.jsonl").resolve()

    def _evict_expired_locked(self, now: float) -> None:
        expired = [sid for sid, (_, ts) in self._sessions.items() if (now - ts) > self.ttl_seconds]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def get_or_create(self, session_id: Optional[str] = None) -> Tuple[str, DualTierISOMR2Manifold]:
        now = time.time()
        sid = (session_id or "").strip() or f"ael_mcp_{uuid.uuid4().hex}"
        with self._lock:
            self._evict_expired_locked(now)
            if sid in self._sessions:
                manifold, _ = self._sessions.pop(sid)
                self._sessions[sid] = (manifold, now)
                return sid, manifold

            manifold = DualTierISOMR2Manifold(
                chunk_tokens=int(os.environ.get("AEL_CHUNK_TOKENS", "2048")),
                micro_window_tokens=int(os.environ.get("AEL_MICRO_WINDOW_TOKENS", "1536")),
                default_top_k=int(os.environ.get("AEL_TOP_K", "3")),
                persist_path=self._session_journal_path(sid),
            )
            if self.shared_radix_cache is not None:
                manifold.radix_cache = self.shared_radix_cache
            self._sessions[sid] = (manifold, now)
            self._evict_expired_locked(now)
            return sid, manifold

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    @property
    def active_count(self) -> int:
        with self._lock:
            self._evict_expired_locked(time.time())
            return len(self._sessions)


def _resolve_read_manifold(
    active_manifold: DualTierISOMR2Manifold,
    base_manifold: Optional[DualTierISOMR2Manifold],
) -> Tuple[DualTierISOMR2Manifold, bool]:
    """
    Returns `(effective_read_manifold, includes_shared_base)`.
    - If `active_manifold` explicitly ran a clean-slate `reset=True` ingest, or `base_manifold` is empty,
      reads solely from `active_manifold`.
    - If `active_manifold` is empty and `base_manifold` has chunks, reads directly from `base_manifold`.
    - If BOTH `base_manifold` (shared repo/personal journal) and `active_manifold` (session memories/URLs)
      contain chunks, constructs an O(chunks) zero-copy unified view with exact combined IDF — without
      mutating `base_manifold` or leaking session chunks to any other session!
    """
    has_base = (
        base_manifold is not None
        and base_manifold is not active_manifold
        and base_manifold.total_tokens_indexed > 0
        and not active_manifold.exclude_shared_base
    )
    if not has_base:
        return active_manifold, False
    assert base_manifold is not None
    if active_manifold.total_tokens_indexed == 0:
        return base_manifold, True

    view = object.__new__(DualTierISOMR2Manifold)
    view.chunk_tokens = active_manifold.chunk_tokens
    view.chunk_chars = active_manifold.chunk_chars
    view.micro_window_tokens = active_manifold.micro_window_tokens
    view.micro_window_chars = active_manifold.micro_window_chars
    view.default_top_k = active_manifold.default_top_k
    view.manifold = base_manifold.manifold
    view.radix_cache = active_manifold.radix_cache
    view.neural_model = active_manifold.neural_model
    view.neural_tokenizer = active_manifold.neural_tokenizer
    view.persist_path = active_manifold.persist_path or base_manifold.persist_path
    view.exclude_shared_base = False

    combined_chunks: List[IndexedChunk] = list(base_manifold.chunks)
    base_chunk_count = len(combined_chunks)
    base_tok_offset = base_manifold.total_tokens_indexed
    for idx, ch in enumerate(active_manifold.chunks):
        combined_chunks.append(
            replace(
                ch,
                chunk_id=base_chunk_count + idx,
                token_offset=base_tok_offset + ch.token_offset,
            )
        )
    view.chunks = combined_chunks
    view._chunk_digests = set()
    view._memory_digests = set()
    view.doc_freq = Counter(base_manifold.doc_freq)
    view.doc_freq.update(active_manifold.doc_freq)
    view.def_to_chunks = {}
    view.total_tokens_indexed = base_tok_offset + active_manifold.total_tokens_indexed
    view.last_ingest_seconds = active_manifold.last_ingest_seconds
    view.last_cache_hits = active_manifold.last_cache_hits
    view.last_cache_misses = active_manifold.last_cache_misses
    return view, True


def _resolve_sandboxed_directory(target_dir: str, allowed_root: Optional[str]) -> str:
    if not target_dir:
        raise ValueError("Directory path must not be empty.")
    real_target = os.path.realpath(target_dir)
    if allowed_root is not None:
        real_root = os.path.realpath(allowed_root)
        if not os.path.isdir(real_root):
            raise PermissionError(
                "Remote directory ingestion is disabled on this server (no mounted workspace root). "
                "Use `ael_ingest_text` to stream context into your isolated session."
            )
        try:
            common = os.path.commonpath([real_root, real_target])
        except ValueError as exc:
            raise PermissionError(f"Directory outside allowed workspace root: {allowed_root}") from exc
        if common != real_root:
            raise PermissionError(
                f"Sandbox violation: remote `/mcp` only permits directories inside `{allowed_root}`."
            )
    if not os.path.isdir(real_target):
        raise ValueError(f"Directory does not exist: {target_dir}")
    return real_target


def handle_mcp_request(
    req: Dict[str, Any],
    manifold: Optional[DualTierISOMR2Manifold] = None,
    remote_mode: bool = False,
    allowed_root: Optional[str] = None,
    base_manifold: Optional[DualTierISOMR2Manifold] = None,
) -> Optional[Dict[str, Any]]:
    active_manifold = manifold if manifold is not None else MCP_MANIFOLD
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    # JSON-RPC notifications have no `id` and expect no response payload
    if req_id is None:
        return None

    if method == "initialize":
        client_proto = str(params.get("protocolVersion") or "")
        negotiated = (
            client_proto
            if client_proto in SUPPORTED_MCP_PROTOCOLS
            else ("2025-03-26" if remote_mode else "2024-11-05")
        )
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ael", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "ael_remember":
                # In personal `--persist` single-owner mode (`base_manifold.persist_path` set), persist into
                # the owner's durable journal so memories carry across separate Claude Web chat tabs & restarts.
                # In multi-tenant mode (default), write strictly into the isolated `active_manifold` session.
                write_target = (
                    base_manifold
                    if (
                        base_manifold is not None
                        and base_manifold.persist_path is not None
                        and not active_manifold.exclude_shared_base
                    )
                    else active_manifold
                )
                stats = write_target.remember(
                    content=str(args.get("content", "")),
                    topic=str(args.get("topic", "general")),
                    kind=str(args.get("kind", "decision")),
                )
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_ingest_source":
                do_reset = bool(args.get("reset", False))
                if do_reset:
                    active_manifold.exclude_shared_base = True
                source_kind, docs = ingest_remote_source(
                    source=str(args.get("source", "")),
                    ref=(str(args["ref"]) if args.get("ref") else None),
                    github_token=os.environ.get("GITHUB_TOKEN") or None,
                )
                write_target = (
                    base_manifold
                    if (
                        not do_reset
                        and base_manifold is not None
                        and base_manifold.persist_path is not None
                        and not active_manifold.exclude_shared_base
                    )
                    else active_manifold
                )
                stats = write_target.ingest_documents(docs, reset=do_reset)
                stats["source_kind"] = source_kind
                stats["documents_fetched"] = len(docs)
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_ingest_directory":
                effective_root = allowed_root if remote_mode else None
                safe_dir = _resolve_sandboxed_directory(str(args.get("directory", "")), effective_root)
                do_reset = bool(args.get("reset", True))
                if do_reset:
                    active_manifold.exclude_shared_base = True
                stats = active_manifold.ingest_directory(safe_dir, reset=do_reset)
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_ingest_text":
                do_reset = bool(args.get("reset", False))
                if do_reset:
                    active_manifold.exclude_shared_base = True
                write_target = (
                    base_manifold
                    if (
                        not do_reset
                        and base_manifold is not None
                        and base_manifold.persist_path is not None
                        and not active_manifold.exclude_shared_base
                    )
                    else active_manifold
                )
                stats = write_target.ingest(
                    str(args.get("context", "")),
                    source_label=str(args.get("source_label", "mcp_stream")),
                    reset=do_reset,
                )
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_retrieve_salient_windows":
                read_manifold, _ = _resolve_read_manifold(active_manifold, base_manifold)
                res = read_manifold.retrieve(str(args.get("query", "")), top_k=int(args.get("top_k", 3)))
                summary = (
                    f"[Ael ISOM-R2 Multi-Hop Retrieval | {res.original_tokens:,} -> {res.compressed_tokens:,} tokens "
                    f"({res.reduction_percent}% reduction / {res.compression_ratio}x) in {res.retrieval_ms} ms]\n\n"
                    f"{res.assembled_context}"
                )
                text_out = summary
            elif name == "ael_list_sources":
                read_manifold, _ = _resolve_read_manifold(active_manifold, base_manifold)
                listing = read_manifold.list_sources(limit=int(args.get("limit", 50)))
                text_out = json.dumps(listing, indent=2)
            elif name == "ael_read_span":
                read_manifold, _ = _resolve_read_manifold(active_manifold, base_manifold)
                span_res = read_manifold.read_span(
                    source_contains=(str(args["source_contains"]) if args.get("source_contains") else None),
                    symbol_or_query=(str(args["symbol_or_query"]) if args.get("symbol_or_query") else None),
                    start_line=(int(args["start_line"]) if args.get("start_line") is not None else None),
                    end_line=(int(args["end_line"]) if args.get("end_line") is not None else None),
                    context_lines=int(args.get("context_lines", 25)),
                )
                if not span_res.get("matches"):
                    text_out = json.dumps(span_res, indent=2)
                else:
                    parts = []
                    for m_item in span_res["matches"]:
                        lr = m_item["line_range"]
                        hdr = (
                            f"// [Ael ReadSpan | Source: {m_item['source']} | "
                            f"Lines {lr[0]}..{lr[1]}/{m_item['total_lines']} | "
                            f"Match: {m_item['match_type']} | Ingested: {m_item['ingested_at'] or 'n/a'}]"
                        )
                        parts.append(f"{hdr}\n{m_item['content']}")
                    text_out = "\n\n---\n\n".join(parts)
            elif name == "ael_manifold_stats":
                read_manifold, using_shared = _resolve_read_manifold(active_manifold, base_manifold)
                persisted = bool(
                    active_manifold.persist_path is not None
                    or (
                        not active_manifold.exclude_shared_base
                        and base_manifold is not None
                        and base_manifold.persist_path is not None
                    )
                )
                scope_label = (
                    "personal-persistent"
                    if persisted
                    else ("shared-workspace-fallback" if using_shared else "isolated-session")
                )
                prov = read_manifold.list_sources(limit=8)
                text_out = json.dumps(
                    {
                        "version": __version__,
                        "transport": "streamable-http" if remote_mode else "stdio",
                        "scope": scope_label,
                        "isolated_session": remote_mode,
                        "using_shared_workspace_fallback": using_shared,
                        "persistent_memory_enabled": persisted,
                        "session_private_tokens": active_manifold.total_tokens_indexed,
                        "tier": read_manifold.active_tier,
                        "total_tokens_indexed": read_manifold.total_tokens_indexed,
                        "chunks_indexed": len(read_manifold.chunks),
                        "source_groups_count": prov["source_groups_count"],
                        "top_sources": [
                            f"{s['source']} ({s['kind']}, {s['tokens']:,} tok, {s['latest_ingested_at']})"
                            for s in prov["sources"]
                        ],
                        "radix_cache_entries": read_manifold.radix_cache.size,
                        "radix_cache_hits": read_manifold.radix_cache.cache_hits,
                        "cayley_orthogonality_error": read_manifold.manifold.orthogonality_error(),
                    },
                    indent=2,
                )
            else:
                raise ValueError(f"Unknown MCP tool: {name}")

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text_out}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_mcp_stdio(initial_dir: Optional[str] = None, persist_path: Optional[str] = None) -> None:
    if persist_path:
        p = Path(persist_path).resolve()
        MCP_MANIFOLD.persist_path = p
        if p.is_file():
            MCP_MANIFOLD.load_journal(p)
    if initial_dir and os.path.isdir(initial_dir):
        # Load initial directory first, then re-overlay persistent memory journal if present
        MCP_MANIFOLD.ingest_directory(initial_dir, reset=True)
        if MCP_MANIFOLD.persist_path and MCP_MANIFOLD.persist_path.is_file():
            MCP_MANIFOLD.load_journal(MCP_MANIFOLD.persist_path)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_mcp_request(req, manifold=MCP_MANIFOLD, remote_mode=False)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
