---
description: Stream and index a public HTTPS documentation URL or GitHub repository (owner/repo) into Ael ISOM-R2 in RAM
argument-hint: <https-url-or-owner/repo>
---

Call `ael_ingest_source` with `source` set to `$ARGUMENTS` and `reset: false` so existing workspace and chat memories remain intact, then summarize the number of documents and total tokens indexed.
