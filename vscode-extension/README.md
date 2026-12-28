# Ael Engine — ISOM-R2 10M-Token Memory & MCP

**Bounded `O(1)` long-context working memory (`9M–10M+` real tokens in `<256 MB` RAM) for VS Code GitHub Copilot Agent Mode, Cursor, Windsurf, and VSCodium.**

Ael (`ael-engine`) indexes your entire monorepo, documentation, and logs on CPU with zero vector database and zero embedding API calls, compressing massive corpora by **99.93%–99.98%** before your coding agent ever hits its context limit.

---

## Features

- **Automatic Native VS Code MCP Registration:** On VS Code `1.101+`, Ael automatically registers its **ISOM-R2 MCP Server** (`uvx --from ael-engine ael mcp --dir <workspace>`) via `vscode.lm.registerMcpServerDefinitionProvider` — zero manual JSON required.
- **One-Click Workspace Config for Cursor & VS Code:**
  - `Ael: Configure MCP for VS Code (.vscode/mcp.json)`
  - `Ael: Configure MCP for Cursor (.cursor/mcp.json)`
- **Local OpenAI/Anthropic Proxy & Remote `/mcp` Server:**
  - `Ael: Start Local Proxy & Remote /mcp Server` launches `ael serve --port 8000` inside an integrated terminal.
- **Zero-Telemetry, 100% Free & Open-Source (`AGPL-3.0-or-later`):** Runs completely locally on your machine.

---

## Prerequisites

Install either [`uv`](https://docs.astral.sh/uv/) (recommended, zero-install via `uvx`) or `pip install ael-engine`:

```bash
# Option A (Recommended — zero install via uvx):
uvx --from ael-engine ael --version

# Option B (pip):
pip install ael-engine
```

---

## Extension Settings

| Setting | Default | Description |
| :--- | :--- | :--- |
| `ael.launcher` | `"uvx"` | `"uvx"` (recommended), `"ael"`, `"python"`, or `"remote"` |
| `ael.remoteUrl` | `"http://localhost:8000/mcp"` | Streamable-HTTP `/mcp` URL when `ael.launcher` is `"remote"` |
| `ael.autoIndexWorkspace` | `true` | Automatically pass `--dir <workspaceFolder>` on startup |
| `ael.showStatusBar` | `true` | Toggle the `Ael` quick-action button in the status bar |

---

## Links

- **GitHub Repository & 4-Paradigm Benchmarks:** [github.com/prannesshkva/ael](https://github.com/prannesshkva/ael)
- **PyPI Package:** [pypi.org/project/ael-engine](https://pypi.org/project/ael-engine/)
- **License:** AGPL-3.0-or-later (`Copyright (c) 2026 Prannessh K. V. A.`)
