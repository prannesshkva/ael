# -*- coding: utf-8 -*-
"""
Ael CLI (`ael chat`, `ael claude`, `ael serve`, `ael benchmark`, `ael mcp`, `ael info`)
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import uvicorn

from ael_engine import __version__
from ael_engine.benchmark import run_analytical_benchmark
from ael_engine.mcp_server import run_mcp_stdio


_DEFAULT_MODELS = {
    "groq": "qwen/qwen3.8-27b",
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-pro",
    "deepseek": "deepseek-chat",
    "openrouter": "openai/gpt-4.1-mini",
    "ollama": "qwen3-coder",
    "vllm": "default",
    "mock": "offline-test",
}

_ENV_KEY_MAP = (
    ("GROQ_API_KEY", "groq"),
    ("ANTHROPIC_API_KEY", "anthropic"),
    ("OPENAI_API_KEY", "openai"),
    ("GEMINI_API_KEY", "gemini"),
    ("DEEPSEEK_API_KEY", "deepseek"),
    ("OPENROUTER_API_KEY", "openrouter"),
)


def _infer_provider_from_key(api_key: str) -> str:
    k = api_key.strip()
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("sk-or-"):
        return "openrouter"
    return "openai"


def _resolve_cli_credentials(
    provider: Optional[str],
    model: Optional[str],
    api_key: Optional[str],
    allow_prompt: bool = True,
) -> Tuple[str, str, str]:
    """Resolves (provider, model, api_key) from flags, env vars, or a 1-line prompt."""
    key = (api_key or "").strip()
    prov = (provider or "").strip().lower()

    if not prov and key:
        prov = _infer_provider_from_key(key)

    if not prov:
        for env_name, env_prov in _ENV_KEY_MAP:
            val = os.environ.get(env_name, "").strip()
            if val:
                prov = env_prov
                key = key or val
                break

    if not key and prov not in ("ollama", "vllm", "mock"):
        for env_name, env_prov in _ENV_KEY_MAP:
            if env_prov == prov and os.environ.get(env_name, "").strip():
                key = os.environ[env_name].strip()
                break

    if not key and prov not in ("ollama", "vllm", "mock") and allow_prompt and sys.stdin.isatty():
        entered = getpass.getpass("Paste API key (Groq gsk_... / OpenAI sk-... / Claude sk-ant-... / Gemini AIza...) or press Enter for local Ollama: ").strip()
        if entered:
            key = entered
            prov = prov or _infer_provider_from_key(key)
        else:
            prov = prov or "ollama"

    prov = prov or "ollama"
    if prov in ("ollama", "vllm", "mock") and not key:
        key = prov
    resolved_model = (model or _DEFAULT_MODELS.get(prov, "gpt-4.1-mini")).strip()
    return prov, resolved_model, key


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_chat_command(
    target_dir: str,
    provider: Optional[str],
    model: Optional[str],
    api_key: Optional[str],
    single_query: Optional[str],
    top_k: int,
) -> None:
    from ael_engine.manifold import DualTierISOMR2Manifold
    from ael_engine.providers import dispatch_chat_completion, resolve_upstream_target

    prov, resolved_model, key = _resolve_cli_credentials(
        provider, model, api_key, allow_prompt=(single_query is None)
    )
    if prov not in ("ollama", "vllm", "mock") and not key:
        print("Error: No API key found. Pass `--key <YOUR_KEY>` or set GROQ_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY.", file=sys.stderr)
        sys.exit(1)

    manifold = DualTierISOMR2Manifold(default_top_k=top_k)
    print(f"[Ael] Indexing `{target_dir}` ...", flush=True)
    stats = manifold.ingest_directory(target_dir, reset=True)
    print(
        f"[Ael] Ready! {stats['total_tokens']:,} tokens ({stats['chunks_indexed']} chunks) in {stats['ingest_seconds']}s | "
        f"Model: {prov}/{resolved_model}",
        flush=True,
    )

    target = resolve_upstream_target(
        f"{prov}/{resolved_model}",
        inbound_bearer=key,
        inbound_anthropic_key=(key if prov == "anthropic" else None),
    )

    def _ask(question: str) -> None:
        res = manifold.retrieve(question, top_k=top_k)
        print(
            f"\n[ISOM-R2: {res.original_tokens:,} -> {res.compressed_tokens:,} tokens "
            f"({res.reduction_percent}% saved / {res.compression_ratio}x) in {res.retrieval_ms} ms]",
            flush=True,
        )
        msgs = [
            {
                "role": "system",
                "content": "You are an expert software engineer. Answer concisely and accurately using only the retrieved workspace excerpts.",
            },
            {
                "role": "user",
                "content": f"Workspace Excerpts:\n\n{res.assembled_context}\n\nQuestion:\n{question}",
            },
        ]
        out = asyncio.run(dispatch_chat_completion(target=target, messages=msgs))
        reply = out["choices"][0]["message"]["content"]
        print(f"\n{reply}\n", flush=True)

    if single_query:
        _ask(single_query)
        return

    print("Type your question (or `exit` / `quit` to stop):", flush=True)
    while True:
        try:
            q = input("ael> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "/exit", "/quit"):
            break
        _ask(q)


def _run_claude_command(
    target_dir: str,
    provider: Optional[str],
    model: Optional[str],
    api_key: Optional[str],
    extra_args: list[str],
) -> int:
    claude_bin = shutil.which("claude")
    if not claude_bin:
        print("Error: `claude` CLI not found in PATH. Install Claude Code or use `ael chat --dir .` directly.", file=sys.stderr)
        return 1

    prov, resolved_model, key = _resolve_cli_credentials(provider, model, api_key, allow_prompt=True)
    if prov not in ("ollama", "vllm", "mock") and not key:
        print("Error: No API key provided. Run `ael claude --key gsk_...` (or `--provider ollama`).", file=sys.stderr)
        return 1

    os.environ["AEL_UPSTREAM_PROVIDER"] = prov
    os.environ["AEL_UPSTREAM_MODEL"] = resolved_model

    from ael_engine.proxy import STATE, app

    print(f"[Ael] Indexing `{target_dir}` ...", flush=True)
    stats = STATE.manifold.ingest_directory(target_dir, reset=True)
    port = _find_free_port()
    print(
        f"[Ael] Indexed {stats['total_tokens']:,} tokens in {stats['ingest_seconds']}s | "
        f"Launching Claude Code via {prov}/{resolved_model} on 127.0.0.1:{port} ...",
        flush=True,
    )

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    # Wait briefly until uvicorn binds and reports started
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    child_env = os.environ.copy()
    child_env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"
    child_env["ANTHROPIC_API_KEY"] = key

    try:
        proc = subprocess.run([claude_bin, *extra_args], env=child_env, cwd=target_dir)
        return int(proc.returncode)
    finally:
        server.should_exit = True
        srv_thread.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ael",
        description="Ael — Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. `ael chat` (1-command zero-setup interactive repo Q&A)
    p_chat = sub.add_parser("chat", help="1-command interactive codebase chat powered by ISOM-R2 + any API key")
    p_chat.add_argument("--dir", default=".", help="Repository directory to index (default: current directory)")
    p_chat.add_argument("--key", default=None, help="API key (auto-detects Groq gsk_, Claude sk-ant-, Gemini AIza, OpenAI sk-)")
    p_chat.add_argument("--provider", default=None, help="Upstream provider (groq, openai, anthropic, gemini, deepseek, ollama, vllm, mock)")
    p_chat.add_argument("--model", default=None, help="Optional upstream model override")
    p_chat.add_argument("-q", "--query", default=None, help="Run a single non-interactive query and exit")
    p_chat.add_argument("--top-k", type=int, default=3, help="Number of ISOM-R2 anchor slices to retrieve (default: 3)")

    # 2. `ael claude` (1-command Claude Code launcher with Groq/Ollama/Anthropic)
    p_claude = sub.add_parser("claude", help="Launch Claude Code in 1 command backed by Ael + Groq/Ollama/Claude")
    p_claude.add_argument("--dir", default=".", help="Repository directory to index (default: current directory)")
    p_claude.add_argument("--key", default=None, help="API key (auto-detects Groq gsk_, Claude sk-ant-, Gemini AIza, OpenAI sk-)")
    p_claude.add_argument("--provider", default=None, help="Upstream provider (groq, ollama, anthropic, openai, gemini)")
    p_claude.add_argument("--model", default=None, help="Optional upstream model override")

    # 3. `ael serve`
    p_serve = sub.add_parser("serve", help="Start the OpenAI + Anthropic + Ollama + MCP Hybrid Frontier Accelerator")
    p_serve.add_argument("--host", default=os.environ.get("AEL_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("AEL_PORT", "8000")))
    p_serve.add_argument("--dir", default=None, help="Optional workspace directory to pre-index on startup")
    p_serve.add_argument("--persist", default=None, help="Optional JSONL journal path to persist `ael_remember` memories across chats & restarts")
    p_serve.add_argument("--provider", default=None, help="Default upstream provider (openai, anthropic, gemini, groq, deepseek, openrouter, ollama, vllm)")
    p_serve.add_argument("--model", default=None, help="Default upstream model name")

    # 4. `ael benchmark`
    p_bench = sub.add_parser("benchmark", help="Run the reproducible multi-million-token ISOM-R2 analytical benchmark")
    p_bench.add_argument("--tokens", type=int, default=2_150_000, help="Target real codebase tokens (default: 2,150,000)")
    p_bench.add_argument("--out", default=None, help="Optional JSON path to save audited benchmark telemetry")

    # 5. `ael mcp`
    p_mcp = sub.add_parser("mcp", help="Run the stdio Model Context Protocol (MCP) server for Claude/Cursor/VS Code")
    p_mcp.add_argument("--dir", default=None, help="Optional repository path to index at MCP startup")
    p_mcp.add_argument("--persist", default=None, help="Optional JSONL journal path to persist `ael_remember` memories across restarts")

    # 6. `ael info`
    sub.add_parser("info", help="Display Ael ISOM-R2 runtime capabilities & upstream endpoint bindings")

    args, extra = parser.parse_known_args()

    if args.cmd == "chat":
        _run_chat_command(args.dir, args.provider, args.model, args.key, args.query, args.top_k)

    elif args.cmd == "claude":
        sys.exit(_run_claude_command(args.dir, args.provider, args.model, args.key, extra))

    elif args.cmd == "serve":
        if args.provider:
            os.environ["AEL_UPSTREAM_PROVIDER"] = args.provider
        if args.model:
            os.environ["AEL_UPSTREAM_MODEL"] = args.model
        if args.persist:
            os.environ["AEL_PERSIST_PATH"] = str(Path(args.persist).resolve())

        from ael_engine.proxy import STATE, app

        if args.dir:
            print(f"[Ael] Pre-indexing workspace directory: {args.dir} ...", flush=True)
            stats = STATE.manifold.ingest_directory(args.dir, reset=True)
            if STATE.manifold.persist_path and STATE.manifold.persist_path.is_file():
                STATE.manifold.load_journal(STATE.manifold.persist_path)
            print(f"[Ael] Indexed {STATE.manifold.total_tokens_indexed:,} tokens across {len(STATE.manifold.chunks):,} chunks in {stats['ingest_seconds']}s!", flush=True)
        elif STATE.manifold.persist_path:
            print(f"[Ael] Durable memory journal active: {STATE.manifold.persist_path} ({STATE.manifold.total_tokens_indexed:,} tokens loaded)", flush=True)

        print("=" * 78, flush=True)
        print(f"  AEL HYBRID FRONTIER ACCELERATOR v{__version__} LIVE ON http://{args.host}:{args.port}", flush=True)
        print("=" * 78, flush=True)
        print(f"  • OpenAI / Cursor / SDK : OPENAI_BASE_URL=http://localhost:{args.port}/v1", flush=True)
        print(f"  • Claude Code / SDK     : ANTHROPIC_BASE_URL=http://localhost:{args.port}", flush=True)
        print(f"  • Ollama / Continue     : http://localhost:{args.port}/api/chat", flush=True)
        print(f"  • Remote MCP Streamable : http://localhost:{args.port}/mcp", flush=True)
        print(f"  • Workspace Ingestion   : POST http://localhost:{args.port}/v1/ael/ingest-dir", flush=True)
        print(f"  • Prometheus Metrics    : GET  http://localhost:{args.port}/metrics", flush=True)
        print("=" * 78, flush=True)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")

    elif args.cmd == "benchmark":
        out_path = Path(args.out).resolve() if args.out else None
        run_analytical_benchmark(target_tokens=args.tokens, output_json=out_path, verbose=True)

    elif args.cmd == "mcp":
        run_mcp_stdio(initial_dir=args.dir, persist_path=args.persist)

    elif args.cmd == "info":
        print(
            json.dumps(
                {
                    "engine": "ael",
                    "version": __version__,
                    "license": "AGPL-3.0-or-later",
                    "architecture": "Dual-Tier ISOM-R2 (SO(16) Cayley Transport + O(1) SHA-256 Radix Delta Cache)",
                    "protocols": ["OpenAI /v1/chat/completions", "Anthropic /v1/messages", "Ollama /api/chat", "MCP stdio & HTTP /mcp"],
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
