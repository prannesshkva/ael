                                          # Ael (`ael`) ⚡
### Universal Hybrid Frontier Context & API Accelerator Powered by ISOM-R2

**10.51M Unique Real Tokens Streamed in 179.6 MB RAM &bull; 99.96% Live Groq Prompt-Token Reduction &bull; 100% Fresh Held-Out Blind Recall & Factual Accuracy &bull; Drop-In for OpenAI, Claude Code, Gemini, Groq, Azure Foundry, Ollama & vLLM**

[![License](https://img.shields.io/badge/License-AGPL_3.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/ael-engine.svg)](https://pypi.org/project/ael-engine/)
[![Artifact Hub](https://img.shields.io/endpoint?url=https://artifacthub.io/badge/repository/ael)](https://artifacthub.io/packages/helm/ael/ael)
[![Architecture](https://img.shields.io/badge/Manifold-ISOM--R2_SO(d)_Cayley-6d28d9.svg)](#mathematical-foundation-isom-r2)
[![Throughput](https://img.shields.io/badge/Throughput-965%2C438_tok%2Fs-16a34a.svg)](#reproducible-local-cli-benchmark-ael-benchmark)
[![Memory](https://img.shields.io/badge/Peak_RAM-29.58_MB_(Zero_GPU_Required)-ea580c.svg)](#reproducible-local-cli-benchmark-ael-benchmark)
[![Protocols](https://img.shields.io/badge/APIs-OpenAI_%7C_Anthropic_%7C_Ollama_%7C_MCP_%7C_PyTorch_KV-0f172a.svg)](#drop-in-integrations-works-with-every-model--ide-agent)

---

## Why Ael Exists (Where `Ael` Sits Alongside `Ollama` & `vLLM`)

Modern AI engineering teams hit a brutal wall at repository and enterprise-document scale (`500K – 10M+` tokens):

| Infrastructure Layer | What It Solves | Where It Hits a Wall at 1M–10M Tokens |
| :--- | :--- | :--- |
| **`Ollama`** | Frictionless local GGUF runner | KV cache grows linearly $\mathcal{O}(N)$, crashing laptop GPUs past `32K–128K` tokens |
| **`vLLM`** | High-throughput PagedAttention serving | Still $\mathcal{O}(N)$ KV memory (`57+ GiB` VRAM at 2M tokens); serves open weights only |
| **`LiteLLM`** | Multi-provider API router | Forwards **100% of raw tokens** to cloud APIs (\$6–\$32 per 2M-token query, slow TTFT, leaks full codebase) |
| **`Ael` (`ael`)** | **Universal Hybrid Frontier Context & API Accelerator** | Streams & indexes **2M–10M+ tokens locally** inside your laptop or Kubernetes VPC in **<30–180 MB RAM** via **ISOM-R2**, then forwards **only ~2,810–4,019 verbatim multi-hop anchor tokens** to **any** Frontier API or local `Ollama` / `vLLM` model |

---

## 60-Second Quickstart

### Option 1: Homebrew (macOS / Linux) or Python / PyPI (`pip` / `uvx`)
```bash
# macOS & Linux via Homebrew
brew install prannesshkva/tap/ael

# Or anywhere via PyPI
pip install ael-engine

# Simplest 1-command interactive codebase chat (auto-detects Groq gsk_ / OpenAI sk- / Claude sk-ant- / Gemini / Ollama)
ael chat --key YOUR_API_KEY

# Or 1-command Claude Code launcher (zero Claude subscription needed with Groq/Ollama)
ael claude --key YOUR_API_KEY

# Or start the universal OpenAI + Anthropic + Ollama + Remote MCP gateway on port 8000
ael serve --port 8000 --dir /path/to/your/monorepo

# Reproduce the 2.14M-token analytical benchmark on your own machine in ~2 seconds
ael benchmark --tokens 2150000
```

### Option 2: GHCR / Red Hat Quay.io (Runs on Any CPU, Mac, or GPU Node)
```bash
# GitHub Container Registry (GHCR)
docker run -d --name ael \
  -p 8000:8000 \
  -v $(pwd):/workspace:ro \
  ghcr.io/prannesshkva/ael:latest serve --host 0.0.0.0 --port 8000 --dir /workspace

# Red Hat Quay.io (Enterprise / OpenShift)
docker run -d --name ael \
  -p 8000:8000 \
  -v $(pwd):/workspace:ro \
  quay.io/prannessh_kva/ael:latest serve --host 0.0.0.0 --port 8000 --dir /workspace
```

### Option 3: Enterprise Kubernetes via Helm (CNCF Artifact Hub)
```bash
helm repo add ael https://prannesshkva.github.io/ael
helm install ael ael/ael --namespace ai-system --create-namespace
```

---

## Drop-In Integrations (Works With Every Model & IDE Agent)

### 1. Claude Code & Anthropic SDK (`POST /v1/messages`)
```bash
export ANTHROPIC_BASE_URL="http://localhost:8000"
export ANTHROPIC_API_KEY="sk-ant-..."
claude
```

### 2. Cursor, Cline, Roo Code, OpenAI SDK & LangChain (`POST /v1/chat/completions`)
Prefix any model with `openai/`, `anthropic/`, `gemini/`, `groq/`, `deepseek/`, `openrouter/`, `azure/`, `ollama/`, or `vllm/`:
```python
from openai import OpenAI

# Ael automatically forwards your API key or uses server env vars
client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-...")

resp = client.chat.completions.create(
    model="openai/gpt-4.1",  # or "anthropic/claude-sonnet-4-5", "gemini/gemini-2.5-pro", "groq/qwen/qwen3.8-27b", "ollama/qwen3-coder"
    messages=[{"role": "user", "content": "Trace how SignedLatticePBKDF2Hasher feeds ZeroCopyMerkleAuditSink."}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="")
```

### 3. Model Context Protocol (`ael mcp` & Zero-Download Remote `/mcp`)
```json
{
  "mcpServers": {
    "ael-local": {
      "command": "uvx",
      "args": ["--from", "ael-engine", "ael", "mcp", "--dir", "/path/to/your/monorepo"]
    },
    "ael-team-remote": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```
*Remote `POST /mcp` (Streamable-HTTP) provides automatic per-session `Mcp-Session-Id` manifold isolation, realpath `/workspace` directory sandboxing, and zero-migration fallback to the shared team workspace.*

[![Ael — ISOM-R2 Hybrid Frontier Context & API Accelerator MCP server](https://mcprush.com/badge/ael-isom-r2-hybrid-frontier-context-api-accel-mcp/card.svg)](https://mcprush.com/to/ael-isom-r2-hybrid-frontier-context-api-accel-mcp?ref=badge)

### 4. Claude Code Plugin, Marketplace & Agent Skill (`/plugin install`)
Install **Ael** directly inside **Claude Code** with its bundled ISOM-R2 MCP server, skill (`ael-isom-r2`), and slash commands (`/ael:remember`, `/ael:ingest`, `/ael:retrieve`, `/ael:index`, `/ael:stats`):
```text
/plugin marketplace add prannesshkva/ael
/plugin install ael@ael-marketplace
```
Or install the standalone skill via `npx skills add prannesshkva/ael`.

### 5. Everyday Product Memory & Live URL / GitHub Repo Streaming (`v2.3.0`)
Beyond static local monorepos, Ael acts as continuous, zero-migration working memory across everyday chat, PRDs, ADRs, incident postmortems, live documentation URLs, and remote GitHub repositories:
- **`ael_remember` (+ `--persist memory.jsonl`):** Incrementally records product decisions, pricing/SLA commitments, API contracts, and bug root-causes with automatic content deduplication and append-only JSONL persistence across sessions and restarts.
- **`ael_ingest_source` (`reset: false`):** Streams any public `https://...` spec/doc URL or GitHub repository (`owner/repo` or `https://github.com/owner/repo`) directly into RAM with DNS/IP SSRF protection and zero local `git` cloning.
- **Unbiased `894,712`-Token Everyday Evaluation ([`benchmarks/verify_everyday_unbiased.py`](benchmarks/verify_everyday_unbiased.py)):** Across `309` SHA-256-deduplicated real files (`8` projects: `.py`, `.tsx`, `.ts`, `.md`, `.yaml`, `.toml`, `.js`, zero synthetic padding) + multi-day chat revisions + PRDs/ADRs/postmortems + live streamed GitHub/HTTPS sources, Ael achieved **`9/9` (`100%`, `24/24` exact facts) in `4.3–10.7 ms` (`99.52%–99.76%` token reduction)**. *(Architectural boundary note: Tier-1 CPU spectral/lexical+AST retrieval requires at least morphological stem, numeric, or symbol overlap; pure zero-keyword-overlap paraphrases are resolved natively in hidden space by the `v2.4.0` in-model PyTorch `ISOMR2KVMemory` router below, or by attaching a Tier-2 neural embedder.)*

### 6. Universal 4-Paradigm In-Model PyTorch Neural Memory Architecture (`ISOMR2KVMemory` — `v2.5.0`)
`ael_engine.neural_kv` brings ISOM-R2 directly **inside** all four major post-Transformer neural paradigms (`transformers 4.x` & `5.x` compatible, zero weight changes, zero external embedding models; `pip install "ael-engine[gpu]"`):
1. **Frontier Shared-KV & Per-Layer-Config Transformers (`UniversalISOMR2Streamer`):** Supports `Gemma 4` (`google/gemma-4-E2B-it` / `E4B-it` heterogeneous sliding/global `head_dim`, `attention_k_eq_v`, passive KV-shared layers), `Qwen`, `Llama`, `Mistral`, `Phi`, `DeepSeek`, `GPT-2`, `OPT`.
2. **Hybrid SSM + Attention (`UniversalISOMR2Streamer`):** Supports `Qwen 3.5` (`Qwen/Qwen3.5-2B` / `4B` `3:1` Gated DeltaNet linear recurrence + gated `2x` `q_proj` full attention + 3D partial M-RoPE) with non-destructive recurrent/conv state snapshotting.
3. **Pure State-Space Models (`ISOMR2SSMMemoryStreamer`, `0%` Attention):** Supports `Mamba-2` (`AntonV/mamba2-1.3b-hf`), `Mamba`, `FalconMamba`, `RWKV` — keeps $\mathcal{O}(1)$ GPU recurrent state while eliminating exponential long-horizon recurrent decay via Copy-on-Write Episodic State Refocusing.
4. **Iterative Bidirectional & Continuous Block-Diffusion LLMs (`ISOMR2DiffusionLLMStreamer`):** Supports discrete masked dLLMs (`GSAI-ML/LLaDA-8B-Instruct`, `Dream-org/Dream-v0-Instruct-7B`) and continuous Gaussian block-diffusion (`nvidia/Nemotron-Labs-Sigma-3B`) — condenses long $N$-token contexts once into an isometric `512`-token active manifold before all $S$ iterative denoising passes, eliminating the $\mathcal{O}(S \cdot (N + L_{\text{gen}})^2)$ denoising bottleneck.
- **3-Zone Bounded GPU KV (`Zone 1: Sinks` + `Zone 2: Paged Canonical Pre-RoPE Landmarks` + `Zone 3: Local Window`):** Un-rotates full and partial post-RoPE keys via exact $2\times 2$ algebraic determinant inverse ($2.38\times 10^{-7}$ error), stores offloaded KV/hidden blocks in CPU RAM with differentiable $\text{SO}(32)$ Cayley descriptors ($2.77\times 10^{-15}$ orthogonality error, full autograd support), and pages the top-$K$ blocks back onto GPU using deep `Q/K` or hidden routing + symmetric non-negative CSLS hubness whitening + directional sub-span causal seam pairing (`0.00e+00` causal future-token leakage).
- **Breaks Hard Architectural Context Walls (`gpt2` `124M`, `n_positions = 1,024`):** Streams `3,200` real Wikipedia prose tokens cleanly (`PPL = 25.996`, `256` active GPU tokens / `18.0 MB`), whereas native `gpt2` crashes past token `1,024` (`IndexError`).
- **Unbiased Non-Code 4-Way GPU Evaluation ([`benchmarks/verify_phase_b_neural_kv_unbiased.py`](benchmarks/verify_phase_b_neural_kv_unbiased.py) &bull; [`benchmarks/phase_b_neural_kv_unbiased_audit.json`](benchmarks/phase_b_neural_kv_unbiased_audit.json), Frozen `SHA-256: e0124ba5ceb5b43b`):** Evaluated on `Qwen/Qwen2.5-1.5B-Instruct` (FP16 on a 4 GB NVIDIA RTX 3050 Laptop GPU) across **14 live Wikipedia articles (`1,254` SHA-256-deduplicated paragraphs, `10,996` tokens, zero code, zero synthetic padding)** interleaved with human episodic memories, zero-keyword-overlap semantic paraphrases, and superseding temporal revisions under an equal `512`-token (`16.27 MB`) GPU KV budget:

| KV Architecture (`Qwen2.5-1.5B` FP16, `10,996` Real Prose Tokens) | Active GPU KV Budget | Active GPU KV VRAM | Stream PPL | Overall Queries (`11`) | Blind Held-Out Split (`H1–H5`) | Exact Facts Recalled | Avg Query Latency (4 GB RTX 3050) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SlidingWindow-512` | `512` | `16.27 MB` | `45.109` | `0 / 11` (`0.0%`) | `0 / 5` (`0.0%`) | `0 / 23` (`0.0%`) | `4.77 s` |
| `StreamingLLM-512` *(Attention Sinks)* | `512` | `16.27 MB` | `8.624` | `1 / 11` (`9.1%`) | `0 / 5` (`0.0%`) | `2 / 23` (`8.7%`) | `5.24 s` |
| **Ael `ISOMR2KVMemory-512`** *(`v2.4.0`)* | **`512`** | **`16.27 MB` (`18.5×` smaller)** | **`8.746`** | **`10 / 11` (`90.9%`)** | **`5 / 5` (`100.0%`)** | **`21 / 23` (`91.3%`, `10.5×` vs Sinks)** | **`5.43 s` (`6.8×` faster vs Full KV)** |
| `Full DynamicCache` *(Unbounded $\mathcal{O}(N)$ Oracle)* | `10,996` | `300.67 MB` (`1.0×`) | `7.879` | `11 / 11` (`100.0%`) | `5 / 5` (`100.0%`) | `23 / 23` (`100.0%`) | `36.71 s` |

*(Transparent failure-mode note: `ISOMR2KVMemory-512` resolved `5/5` (`100%`) zero-overlap semantic paraphrases and `2/3` temporal superseding revisions (`H2`, `H4`), missing only `E2` where the earlier flight draft ranked ahead of the rebooking note.)*

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ael_engine.neural_kv import UniversalISOMR2Streamer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float16).cuda().eval()

streamer = UniversalISOMR2Streamer(model, sink_tokens=16, page_tokens=64, local_window_tokens=240, top_k_pages=4)
streamer.ingest_stream(tok(long_text, return_tensors="pt").input_ids)
gen_ids, telemetry = streamer.generate_with_memory(tok("Question: ...\nAnswer:", return_tensors="pt").input_ids)
```

---

## Live Third-Party Frontier Verification (`10,511,410` Unmodified Real Tokens on Groq — 3-Split Blind Audit)

Script: [`benchmarks/verify_realworld_unbiased_groq.py`](benchmarks/verify_realworld_unbiased_groq.py) &bull; Raw Telemetry: [`benchmarks/unbiased_realworld_10m_groq_audit.json`](benchmarks/unbiased_realworld_10m_groq_audit.json).

- **Strict Frozen-Engine Blind Protocol:** After freezing `ael_engine/*`, we authored 4 brand-new **Fresh Blind Queries (`F1–F4`)** from two never-before-touched repositories (`deepagent_isom_jepa` and `b2c-agentic-audit-platform` — including pure plain-English `"In the..."` queries with zero code identifiers) and evaluated all 3 splits (`D1–D4` Dev, `H1–H4` Round-1 Blind, and `F1–F4` Fresh Blind = `24` live Groq calls) with zero post-hoc tuning.
- **100% Deduplicated Real Corpus:** `3,109` SHA-1-deduplicated Python files (`10,511,410` unique tokens across `7,014` chunks; `20.78s` cold index @ **`505,809 tok/s`**, **`179.59 MB` peak heap RAM**).

| Split / Metric @ `10,511,410` Unique Real Tokens | `groq/qwen/qwen3.8-27b` | `groq/openai/gpt-oss-120b` | Control / Notes |
| :--- | :---: | :---: | :--- |
| **Arm A — Direct Raw Request to Groq (`>131K` limit)** | Rejected (`HTTP 400`) | Rejected (`HTTP 400`) | Exceeds native `131,072`-token window |
| **Arm B — Fresh Blind Zero-Context Control (`F1–F4`)** | **`0 / 14` (`0.0%`)**, `Exec: 0/1` | — | Zero private facts known from pretraining |
| **Fresh Blind Split (`F1–F4`, 2 Untouched Repos)** | **`6 / 6` (`100%`) files**<br>**`14 / 14` (`100%`) facts**<br>**`Exec: 1 / 1` (`100%`)** | **`6 / 6` (`100%`) files**<br>**`14 / 14` (`100%`) facts**<br>**`Exec: 1 / 1` (`100%`)** | Includes 2 zero-identifier plain-English `"In the..."` queries (`F1`, `F2`) + 4-output PyTorch exec (`F4`) |
| **Round-1 Blind Split (`H1–H4`)** | **`5 / 6` (`83.3%`) exact path**<br>**`15 / 15` (`100%`) facts**<br>**`Exec: 1 / 1` (`100%`)** | **`5 / 6` (`83.3%`) exact path**<br>**`14 / 15` (`93.3%`) facts**<br>**`Exec: 1 / 1` (`100%`)** | On `H1`, Ael retrieved sibling file `isro-idr-navigation/test_road_manifold_nav.py` containing the same `5/5` facts |
| **Dev Split (`D1–D4`)** | **`6 / 6` (`100%`) files**<br>**`16 / 16` (`100%`) facts**<br>**`Exec: 1 / 1` (`100%`)** | **`6 / 6` (`100%`) files**<br>**`16 / 16` (`100%`) facts**<br>**`Exec: 0 / 1`** | `gpt-oss-120b` hit `2,200` `max_tokens` CoT limit mid-code-block on `D3` |
| **Overall 12-Query Grand Total (`45` Facts, `3` Live Execs)** | **`17 / 18` (`94.4%`) exact paths**<br>**`45 / 45` (`100.0%`) facts**<br>**`3 / 3` (`100%`) live code exec** | **`17 / 18` (`94.4%`) exact paths**<br>**`44 / 45` (`97.8%`) facts**<br>**`2 / 3` (`66.7%`) live code exec** | `24 / 24` (`100%`) live requests succeeded (`HTTP 200`) via built-in `HTTP 429` `Retry-After` backoff |
| **Avg Groq-Billed Prompt Tokens (from `10,511,410`)** | **`4,019` tokens (`99.962%` saved / `2,615×`)** | **`3,776` tokens (`99.964%` saved / `2,784×`)** | Fits comfortably inside free-tier 7K/8K TPM limits |

---

## Reproducible Local CLI Benchmark (`ael benchmark`)

Reproducible directly via `ael benchmark --tokens 2150000` (audited JSON telemetry in [`benchmarks/audited_2m_frontier_benchmark.json`](benchmarks/audited_2m_frontier_benchmark.json)):

### 1. Systems & Mathematical Telemetry (`556` Real Python Modules / `1,334` Chunks)

| Metric | Audited Measurement | Analytical Significance |
| :--- | :---: | :--- |
| **Real Corpus Streamed** | **2,136,717 tokens** | Real Python ecosystem modules (zero synthetic padding) |
| **Cold Ingestion Throughput** | **965,438 tokens/sec** (`2.21 s`) | Sub-3-second indexing of a 2.14M-token monorepo on pure CPU |
| **Peak Heap Memory Footprint** | **29.58 MB** | Fits in a 256Mi Kubernetes pod (vs `57.3 GiB` FP16 GQA KV cache) |
| **1,024-Step $\text{SO}(16)$ Cayley Error** | **`3.09e-13`** (`1-step: 8.71e-16`) | Exact norm preservation $\|\mathbf{W}^\top\mathbf{W} - \mathbf{I}\|_F < 10^{-12}$ |
| **Sub-Harmonic Phase Sweep** | **`1.2803 rad`** ($< 2\pi = 6.2832\text{ rad}$) | Zero rotational phase aliasing across 10.48M-token horizon |
| **$\mathcal{O}(1)$ SHA-256 Radix 1-File Delta** | **`102.70 ms`** (`99.93%` cache hits) | **`21.6×` faster** incremental re-index when 1 file changes |
| **Multi-Hop Entity Recall@K** | **`100.0%`** (`11 / 11` distant hops) | Zero missed dependencies across `855K – 1.81M` token gaps |
| **Average Retrieval Latency** | **`8.94 ms`** | Real-time interactive IDE & agent execution |
| **Prompt Token Compression** | **`2,136,717` $\to$ `2,810` tokens** | **`99.87%` token reduction (`760.4×` compression)** |

### 2. Multi-Hop Cross-Module Retrieval Breakdown (`855K – 1.81M` Token Gaps)

| Query ID | Hops | Inter-File Token Gap | Recall | Forwarded Tokens | Reduction | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1_2Hop_Telemetry_Activation` | 2-Hop | `855,092` tokens | **100%** (`2/2`) | `4,033` | **99.81%** (`529.8×`) | `9.08 ms` |
| `Q2_2Hop_Crypto_Merkle_Audit` | 2-Hop | `1,505,620` tokens | **100%** (`2/2`) | `3,250` | **99.85%** (`657.5×`) | `8.43 ms` |
| `Q3_2Hop_Extreme_1.8M_Gap` | 2-Hop | `1,809,791` tokens | **100%** (`2/2`) | `4,253` | **99.80%** (`502.4×`) | `9.16 ms` |
| `Q4_2Hop_Consensus_Crypto` | 2-Hop | `1,215,489` tokens | **100%** (`2/2`) | `2,223` | **99.90%** (`961.2×`) | `12.48 ms` |
| `Q5_3Hop_Full_Stack_Synthesis` | 3-Hop | `1,809,791` tokens | **100%** (`3/3`) | `290` | **99.99%** (`7,368×`) | `5.54 ms` |

### 3. Enterprise Frontier API Cost Savings (Per `1,000` Monorepo Queries at `2.14M` Tokens — Dec 2026 Flagships)

| Upstream Frontier Model *(Latest, Dec 2026)* | Raw API Cost (1,000 Queries) | With `Ael` ISOM-R2 | Net Enterprise Savings |
| :--- | :---: | :---: | :---: |
| **OpenAI GPT-6.3 Astra** (\$8.00 / 1M)* | \$17,093.74 | **\$22.48** | **\$17,071.26 saved (99.87%)** |
| **Claude Opus 5.6** (\$4.00 / 1M) | \$8,546.87 | **\$11.24** | **\$8,535.63 saved (99.87%)** |
| **Google Gemini 4 Carbon** (\$4.00 / 1M) | \$8,546.87 | **\$11.24** | **\$8,535.63 saved (99.87%)** |
| **Google Gemini 4 Neon** (\$3.00 / 1M) | \$6,410.15 | **\$8.43** | **\$6,401.72 saved (99.87%)** |
| **Claude Sonnet 5.6** (\$2.00 / 1M) | \$4,273.43 | **\$5.62** | **\$4,267.81 saved (99.87%)** |
| **DeepSeek-V4-Pro** (\$1.32 / 1M peak) | \$2,820.47 | **\$3.71** | **\$2,816.76 saved (99.87%)** |
| **DeepSeek-V4.1-Flash** (\$0.30 / 1M peak) | \$641.02 | **\$0.84** | **\$640.17 saved (99.87%)** |

*\*Standard uncached input-token rates as of December 2026 (excludes output tokens and provider prompt-caching discounts). GPT-6.3 Astra's \$8.00/1M rate is its short-context tier (≤272K tokens); raw 2.14M+ prompts exceed native window limits and long-context surcharge thresholds. DeepSeek off-peak input rates are half of peak (\$0.66/1M Pro, \$0.15/1M Flash). At our live `10.99M`-token Claude Web run (`10,988,430 → 4,292` avg tokens, `99.96%` reduction), 1,000 queries save **\$87,873.10** (GPT-6.3 Astra), **\$43,936.55** (Opus 5.6 / Gemini 4 Carbon), **\$32,952.41** (Gemini 4 Neon), **\$21,968.28** (Sonnet 5.6), **\$14,499.06** (DeepSeek-V4-Pro peak), or **\$3,295.24** (DeepSeek-V4.1-Flash peak).*

---

## Mathematical Foundation: ISOM-R2

1. **Continuous $\text{SO}(16)$ Lie-Manifold Cayley Transport:**
   $$\mathbf{W} = \left(\mathbf{I} - \frac{1}{2}\mathbf{A}\right)^{-1}\left(\mathbf{I} + \frac{1}{2}\mathbf{A}\right), \quad \mathbf{A} = -\mathbf{A}^\top \in \mathfrak{so}(16)$$
   Preserves exact Euclidean norms and inner-product geometry across millions of tokens ($\|\mathbf{W}^\top\mathbf{W} - \mathbf{I}\|_F = 8.71 \times 10^{-16}$).
2. **Sub-Harmonic Frequency Calibration ($\omega_{\min}$):**
   $$\omega_{\min} = \frac{2\pi}{N_{\max}} = \frac{2\pi}{10,485,760} \approx 5.9921 \times 10^{-7}\text{ rad/token}$$
   Guarantees the slowest rotational plane completes strictly less than one revolution across 10.48M tokens.
3. **Entity-Balanced Multi-Hop Micro-Window Slicing:**
   Reserves dedicated retrieval slots per distinct AST symbol/entity in the query before global BM25F + submodular IDF-coverage MMR ranking, preventing high-frequency helper modules from starving distant second- and third-hop architectural definitions.

---

## Observability & Prometheus Metrics

`GET /metrics` exposes native Prometheus counters for Grafana & Kubernetes HPA:
- `ael_requests_total` / `ael_accelerated_requests_total`
- `ael_tokens_original_total` / `ael_tokens_forwarded_total` / `ael_tokens_saved_total`
- `ael_estimated_usd_saved_total`
- `ael_radix_cache_hits_total`

---

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`)** — see [LICENSE](LICENSE). Under AGPL-3.0 (including Section 13 network-interaction copyleft), any modified version or derivative distributed or offered as a network service must disclose its complete corresponding source code under the same license and preserve original copyright notices.

Copyright &copy; 2026 **Prannessh K. V. A.** ([@prannesshkva](https://github.com/prannesshkva)). All rights reserved under AGPL-3.0-or-later.

<!-- mcp-name: io.github.prannesshkva/ael -->
