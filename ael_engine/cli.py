# -*- coding: utf-8 -*-
"""
Ael CLI (`ael serve`, `ael benchmark`, `ael mcp`, `ael ingest`, `ael info`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import uvicorn

from ael_engine import __version__
from ael_engine.benchmark import run_analytical_benchmark
from ael_engine.mcp_server import run_mcp_stdio


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ael",
        description="Ael — Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. `ael serve`
    p_serve = sub.add_parser("serve", help="Start the OpenAI + Anthropic + Ollama Hybrid Frontier Accelerator")
    p_serve.add_argument("--host", default=os.environ.get("AEL_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("AEL_PORT", "8000")))
    p_serve.add_argument("--dir", default=None, help="Optional workspace directory to pre-index on startup")
    p_serve.add_argument("--provider", default=None, help="Default upstream provider (openai, anthropic, gemini, groq, deepseek, openrouter, ollama, vllm)")
    p_serve.add_argument("--model", default=None, help="Default upstream model name")

    # 2. `ael benchmark`
    p_bench = sub.add_parser("benchmark", help="Run the reproducible multi-million-token ISOM-R2 analytical benchmark")
    p_bench.add_argument("--tokens", type=int, default=2_150_000, help="Target real codebase tokens (default: 2,150,000)")
    p_bench.add_argument("--out", default=None, help="Optional JSON path to save audited benchmark telemetry")

    # 3. `ael mcp`
    p_mcp = sub.add_parser("mcp", help="Run the stdio Model Context Protocol (MCP) server for Claude/Cursor/VS Code")
    p_mcp.add_argument("--dir", default=None, help="Optional repository path to index at MCP startup")

    # 4. `ael info`
    sub.add_parser("info", help="Display Ael ISOM-R2 runtime capabilities & upstream endpoint bindings")

    args = parser.parse_args()

    if args.cmd == "serve":
        if args.provider:
            os.environ["AEL_UPSTREAM_PROVIDER"] = args.provider
        if args.model:
            os.environ["AEL_UPSTREAM_MODEL"] = args.model

        from ael_engine.proxy import STATE, app

        if args.dir:
            print(f"[Ael] Pre-indexing workspace directory: {args.dir} ...", flush=True)
            stats = STATE.manifold.ingest_directory(args.dir, reset=True)
            print(f"[Ael] Indexed {stats['total_tokens']:,} tokens across {stats['chunks_indexed']:,} chunks in {stats['ingest_seconds']}s!", flush=True)

        print("=" * 78, flush=True)
        print(f"  AEL HYBRID FRONTIER ACCELERATOR v{__version__} LIVE ON http://{args.host}:{args.port}", flush=True)
        print("=" * 78, flush=True)
        print(f"  • OpenAI / Cursor / SDK : OPENAI_BASE_URL=http://localhost:{args.port}/v1", flush=True)
        print(f"  • Claude Code / SDK     : ANTHROPIC_BASE_URL=http://localhost:{args.port}", flush=True)
        print(f"  • Ollama / Continue     : http://localhost:{args.port}/api/chat", flush=True)
        print(f"  • Workspace Ingestion   : POST http://localhost:{args.port}/v1/ael/ingest-dir", flush=True)
        print(f"  • Prometheus Metrics    : GET  http://localhost:{args.port}/metrics", flush=True)
        print("=" * 78, flush=True)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")

    elif args.cmd == "benchmark":
        out_path = Path(args.out).resolve() if args.out else None
        run_analytical_benchmark(target_tokens=args.tokens, output_json=out_path, verbose=True)

    elif args.cmd == "mcp":
        run_mcp_stdio(initial_dir=args.dir)

    elif args.cmd == "info":
        print(
            json.dumps(
                {
                    "engine": "ael",
                    "version": __version__,
                    "license": "AGPL-3.0-or-later",
                    "architecture": "Dual-Tier ISOM-R2 (SO(16) Cayley Transport + O(1) SHA-256 Radix Delta Cache)",
                    "protocols": ["OpenAI /v1/chat/completions", "Anthropic /v1/messages", "Ollama /api/chat", "MCP stdio"],
                    "supported_upstreams": [
                        "openai/*", "anthropic/*", "gemini/*", "azure/*",
                        "groq/*", "deepseek/*", "openrouter/*", "vllm/*", "ollama/*",
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
