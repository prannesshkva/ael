---
description: Run entity-balanced multi-hop ISOM-R2 retrieval across up to 10M indexed codebase tokens
argument-hint: <architectural-or-symbol-query>
---

First check `ael_manifold_stats`; if `total_tokens_indexed` is `0`, index the current workspace root with `ael_ingest_directory`.

Then call `ael_retrieve_salient_windows` (`top_k: 3`) for the query:

`$ARGUMENTS`

Synthesize a precise engineering answer grounded strictly in the retrieved verbatim micro-windows, citing exact file paths and symbols, and note the token reduction achieved.
