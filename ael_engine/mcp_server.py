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

from collections import OrderedDict
import json
import os
import sys
import threading
import time
import uuid
from typing import Any, Dict, Optional, Tuple

from ael_engine import __version__
from ael_engine.manifold import DualTierISOMR2Manifold, RadixChunkDeltaCache


MCP_MANIFOLD = DualTierISOMR2Manifold()

SUPPORTED_MCP_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")

MCP_TOOLS = [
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
        "description": "Indexes a large text, log dump, or multi-file bundle into your isolated ISOM-R2 session manifold.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "context": {"type": "string", "description": "Raw text or codebase dump to stream into ISOM-R2."},
                "source_label": {"type": "string", "default": "mcp_stream"},
                "reset": {"type": "boolean", "default": False},
            },
            "required": ["context"],
        },
    },
    {
        "name": "ael_retrieve_salient_windows",
        "description": (
            "Performs Entity-Balanced Multi-Hop Retrieval across up to 10M indexed tokens, returning only "
            "the exact anchor-centered verbatim micro-windows (99.8%-99.96% token reduction)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Multi-hop engineering or analytical query."},
                "top_k": {"type": "integer", "description": "Number of micro-windows to retrieve (default 3).", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ael_manifold_stats",
        "description": "Returns ISOM-R2 indexed token count, Radix delta cache hits, session isolation status, and SO(16) Cayley orthogonality telemetry.",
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
    ) -> None:
        self.max_sessions = max(4, max_sessions)
        self.ttl_seconds = max(60, ttl_seconds)
        self.shared_radix_cache = shared_radix_cache
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, Tuple[DualTierISOMR2Manifold, float]]" = OrderedDict()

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
            if name == "ael_ingest_directory":
                effective_root = allowed_root if remote_mode else None
                safe_dir = _resolve_sandboxed_directory(str(args.get("directory", "")), effective_root)
                stats = active_manifold.ingest_directory(safe_dir, reset=bool(args.get("reset", True)))
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_ingest_text":
                stats = active_manifold.ingest(
                    str(args.get("context", "")),
                    source_label=str(args.get("source_label", "mcp_stream")),
                    reset=bool(args.get("reset", False)),
                )
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_retrieve_salient_windows":
                # Zero-migration fallback: if session has no private context yet, read from shared pre-indexed workspace
                read_manifold = (
                    base_manifold
                    if (
                        active_manifold.total_tokens_indexed == 0
                        and base_manifold is not None
                        and base_manifold.total_tokens_indexed > 0
                    )
                    else active_manifold
                )
                res = read_manifold.retrieve(str(args.get("query", "")), top_k=int(args.get("top_k", 3)))
                summary = (
                    f"[Ael ISOM-R2 Multi-Hop Retrieval | {res.original_tokens:,} -> {res.compressed_tokens:,} tokens "
                    f"({res.reduction_percent}% reduction / {res.compression_ratio}x) in {res.retrieval_ms} ms]\n\n"
                    f"{res.assembled_context}"
                )
                text_out = summary
            elif name == "ael_manifold_stats":
                using_shared = (
                    active_manifold.total_tokens_indexed == 0
                    and base_manifold is not None
                    and base_manifold.total_tokens_indexed > 0
                )
                read_manifold = base_manifold if using_shared and base_manifold is not None else active_manifold
                text_out = json.dumps(
                    {
                        "version": __version__,
                        "transport": "streamable-http" if remote_mode else "stdio",
                        "isolated_session": remote_mode,
                        "using_shared_workspace_fallback": using_shared,
                        "tier": read_manifold.active_tier,
                        "total_tokens_indexed": read_manifold.total_tokens_indexed,
                        "chunks_indexed": len(read_manifold.chunks),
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


def run_mcp_stdio(initial_dir: Optional[str] = None) -> None:
    if initial_dir and os.path.isdir(initial_dir):
        MCP_MANIFOLD.ingest_directory(initial_dir, reset=True)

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
