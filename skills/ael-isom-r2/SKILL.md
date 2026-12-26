---
name: ael-isom-r2
description: Use Ael ISOM-R2 MCP tools automatically as persistent working memory and long-context retrieval across everyday chat, product specs/PRDs, architecture decisions, live documentation URLs, GitHub repositories, and multi-million-token codebases — with surgical line-numbered follow-up (`ael_read_span`) and live provenance (`ael_list_sources`).
---

# Ael ISOM-R2 — Everyday Product Memory & Long-Context Runtime Skill

Treat **Ael (`ael_*` MCP tools)** as your continuous, zero-migration working memory across everyday conversations, product development, documentation, and repositories.

## Automatic Everyday Workflow

1. **Check Scope & Provenance When Needed (`ael_manifold_stats` / `ael_list_sources`):**
   - Call `ael_list_sources` to inspect the exact indexed GitHub repos, HTTPS URLs, `memory/*` topics, token counts, and UTC ingestion timestamps instead of guessing whether the index is stale.
   - When `ael_manifold_stats` reports `scope: "personal-persistent"`, treat indexed repos and `memory/*` records as the user's durable workspace carried across tabs and restarts.

2. **Retrieve Multi-Hop Context (`ael_retrieve_salient_windows`):**
   - Call `ael_retrieve_salient_windows` (`top_k: 3`) with specific terms, symbols, dates, ticket IDs, or subsystem names.
   - Ground answers strictly in the verbatim anchor windows returned.

3. **Follow Up Surgically on Missing Helpers or Line Ranges (`ael_read_span`):**
   - Whenever a retrieved window references a helper function, class, or config whose body wasn't included (e.g. `_is_https_redirect`), immediately call `ael_read_span` with `symbol_or_query` (and optional `source_contains`) or `start_line`/`end_line` to read the exact verbatim line-numbered source instead of hedging or stopping early.

4. **Remember Decisions & Specs Automatically (`ael_remember`):**
   - Proactively persist key product decisions, architecture choices, API contracts, pricing/timeline updates, and bug root-causes with `content`, `topic`, and `kind` (`"decision"`, `"spec"`, `"bug"`, `"note"`, `"chat"`).
   - Appends incrementally with automatic SHA-256 deduplication; newer revisions under the same `topic` are automatically flagged `ACTIVE LATEST REVISION`.

5. **Ingest Live URLs & GitHub Repositories On-Demand (`ael_ingest_source`):**
   - Stream public `https://...` docs/specs or GitHub repos (`owner/repo`) directly into RAM (`reset: false` keeps prior memories intact).
