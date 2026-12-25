---
name: ael-isom-r2
description: Index and retrieve exact multi-hop architectural code/document slices across massive 500K-10M+ token monorepos in bounded RAM (<200 MB) using the Ael ISOM-R2 MCP tools instead of reading entire repositories into the prompt window.
---

# Ael ISOM-R2 Long-Context & Monorepo Acceleration Skill

Use **Ael (`ael_*` MCP tools)** whenever working on a large repository, multi-service monorepo, or large technical/log bundle where scanning or reading raw files would consume tens of thousands of prompt tokens.

## Core Workflow

1. **Check or Initialize the Manifold Index:**
   - Call `ael_manifold_stats` first to see if the current workspace is already indexed (`total_tokens_indexed > 0`).
   - If `total_tokens_indexed == 0` (or after major file edits), call `ael_ingest_directory` with the repository root path (`reset: true`). Thanks to Ael's $\mathcal{O}(1)$ SHA-256 Radix delta cache, incremental re-indexing reuses unchanged chunks in milliseconds.
   - For ad-hoc pasted logs, stack traces, or large text dumps, call `ael_ingest_text`.

2. **Multi-Hop Architectural Retrieval (99.8%–99.96% Token Savings):**
   - Call `ael_retrieve_salient_windows` with a rich query naming the target symbols, classes, constants, or plain-English subsystems you need to trace across modules (default `top_k: 3`).
   - Ael's $\text{SO}(16)$ Cayley Lie-manifold + submodular IDF-coverage MMR returns **only the exact 1,536-token executable anchor windows** across distant files — preserving 100% verbatim code fidelity while saving ~99.9% of context window tokens.

3. **Targeted Follow-Up Edits:**
   - Use the exact file paths (`# FILE: ...`) and line context returned by `ael_retrieve_salient_windows` to make surgical edits without reading unrelated modules.
