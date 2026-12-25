---
description: Index or incrementally refresh the current workspace directory in the Ael ISOM-R2 10M-token manifold
argument-hint: [optional-directory-path]
---

Index the target workspace directory (defaulting to the current project root if `$ARGUMENTS` is empty) using the `ael_ingest_directory` MCP tool with `reset: true`, then call `ael_manifold_stats` and report:
1. Total tokens and chunks indexed
2. O(1) SHA-256 Radix delta cache hits
3. SO(16) Cayley orthogonality error
