# -*- coding: utf-8 -*-
"""
Ael Built-In Model Context Protocol (MCP) Server (`ael mcp`)
============================================================
Zero-dependency JSON-RPC 2.0 stdio MCP server exposing ISOM-R2 2M-10M+ token
bounded-memory codebase indexing and retrieval directly to:
  - Claude Code / Claude Desktop
  - Cursor / Windsurf / VS Code GitHub Copilot / Cline / Roo Code
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Optional

from ael_engine import __version__
from ael_engine.manifold import DualTierISOMR2Manifold


MCP_MANIFOLD = DualTierISOMR2Manifold()

MCP_TOOLS = [
    {
        "name": "ael_ingest_directory",
        "description": (
            "Streams and indexes an entire local repository or multi-million-token directory into "
            "the bounded ISOM-R2 Lie-manifold + O(1) SHA-256 Radix delta cache (<200 MB RAM)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Absolute path to the repository/directory to index."},
                "reset": {"type": "boolean", "description": "Clear previous index first (default true).", "default": True},
            },
            "required": ["directory"],
        },
    },
    {
        "name": "ael_ingest_text",
        "description": "Indexes a large text, log dump, or multi-file bundle into the ISOM-R2 manifold.",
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
            "the exact anchor-centered 1,024-token verbatim micro-windows (99.8%-99.9% token reduction)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Multi-hop engineering or analytical query."},
                "top_k": {"type": "integer", "description": "Number of micro-windows to retrieve (default 2).", "default": 2},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ael_manifold_stats",
        "description": "Returns ISOM-R2 indexed token count, Radix delta cache hits, and SO(16) Cayley orthogonality telemetry.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_mcp_request(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no `id` and expect no response
    if req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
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
                target_dir = args.get("directory", "")
                if not os.path.isdir(target_dir):
                    raise ValueError(f"Directory does not exist: {target_dir}")
                stats = MCP_MANIFOLD.ingest_directory(target_dir, reset=bool(args.get("reset", True)))
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_ingest_text":
                stats = MCP_MANIFOLD.ingest(
                    args.get("context", ""),
                    source_label=args.get("source_label", "mcp_stream"),
                    reset=bool(args.get("reset", False)),
                )
                text_out = json.dumps(stats, indent=2)
            elif name == "ael_retrieve_salient_windows":
                res = MCP_MANIFOLD.retrieve(args.get("query", ""), top_k=int(args.get("top_k", 2)))
                summary = (
                    f"[Ael ISOM-R2 Multi-Hop Retrieval | {res.original_tokens:,} -> {res.compressed_tokens:,} tokens "
                    f"({res.reduction_percent}% reduction / {res.compression_ratio}x) in {res.retrieval_ms} ms]\n\n"
                    f"{res.assembled_context}"
                )
                text_out = summary
            elif name == "ael_manifold_stats":
                text_out = json.dumps(
                    {
                        "version": __version__,
                        "tier": MCP_MANIFOLD.active_tier,
                        "total_tokens_indexed": MCP_MANIFOLD.total_tokens_indexed,
                        "chunks_indexed": len(MCP_MANIFOLD.chunks),
                        "radix_cache_entries": MCP_MANIFOLD.radix_cache.size,
                        "radix_cache_hits": MCP_MANIFOLD.radix_cache.cache_hits,
                        "cayley_orthogonality_error": MCP_MANIFOLD.manifold.orthogonality_error(),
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
        resp = handle_mcp_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
