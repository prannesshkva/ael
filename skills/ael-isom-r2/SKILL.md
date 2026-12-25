---
name: ael-isom-r2
description: Use Ael ISOM-R2 MCP tools automatically as persistent working memory and long-context retrieval across everyday chat, product specs/PRDs, architecture decisions, live documentation URLs, GitHub repositories, and multi-million-token codebases.
---

# Ael ISOM-R2 — Everyday Product Memory & Long-Context Runtime Skill

Treat **Ael (`ael_*` MCP tools)** as your continuous, zero-migration working memory across everyday conversations, product development, documentation, and repositories — not only static monorepos.

## Automatic Everyday Workflow

1. **Retrieve Context Before Answering (`ael_retrieve_salient_windows`):**
   - Whenever a prompt references prior product decisions, PRDs, specs, pricing/dates/SLAs, ticket IDs, bug root-causes, API contracts, indexed URLs, or codebase architecture, call `ael_retrieve_salient_windows` (`top_k: 3`) with the specific terms, symbols, dates, or subsystem names.
   - Ground your answer strictly in the verbatim anchor windows returned (never guess or pad unverified details).

2. **Remember Decisions & Specs Automatically (`ael_remember`):**
   - Whenever a key product decision, architecture choice, API schema, pricing/timeline commitment, or bug root-cause is established in chat, proactively call `ael_remember` with:
     - `content`: concise verbatim summary including exact numbers, dates, ports, or identifiers
     - `topic`: short slug (e.g. `pricing-tiers`, `auth-session`, `q1-roadmap`)
     - `kind`: `"decision"`, `"spec"`, `"bug"`, `"note"`, or `"chat"`
   - `ael_remember` appends incrementally without overwriting existing repo or URL context and automatically deduplicates repeated notes.

3. **Ingest Live URLs & GitHub Repositories On-Demand (`ael_ingest_source`):**
   - Whenever the user shares a public `https://...` documentation link, RFC/spec URL, raw file URL, or GitHub repository (`owner/repo` or `https://github.com/owner/repo`), call `ael_ingest_source` (`reset: false` by default so prior memories stay intact) and then query it via `ael_retrieve_salient_windows`.

4. **Ingest Pasted Docs, Transcripts, or Local Workspaces (`ael_ingest_text` / `ael_ingest_directory`):**
   - For large pasted PRDs, meeting notes, or log dumps, call `ael_ingest_text` (`reset: false`).
   - On local stdio/sandboxed workspaces, use `ael_ingest_directory` to index or refresh local directories via Ael's $\mathcal{O}(1)$ SHA-256 Radix delta cache.
