# Ael (`ael`) Helm Chart

Deploys **Ael — Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)** on Kubernetes.

- **10,511,410 real deduplicated tokens streamed in 20.78s (`505.8K tok/s`)** using **179.6 MB RAM** (zero GPU required in Tier-1).
- **99.96% live Groq prompt-token reduction (`2,615x - 2,784x`)** with **100% (`6/6` files, `14/14` facts, `1/1` live PyTorch exec)** on the untouched Fresh Blind Split (`45/45 = 100%` overall facts on `qwen3.8-27b`, `44/45 = 97.8%` on `gpt-oss-120b`) at `10.51M` tokens.
- Drop-in OpenAI (`/v1/chat/completions`), Anthropic Claude Code (`/v1/messages`), and Ollama (`/api/chat`) gateway + native Prometheus `/metrics`.

## Install

```bash
helm repo add ael https://prannesshkva.github.io/ael
helm repo update
helm install ael ael/ael --namespace ai-system --create-namespace
```

## Key Configuration (`values.yaml`)

| Parameter | Description | Default |
| :--- | :--- | :--- |
| `image.repository` | Container image repository | `ghcr.io/prannesshkva/ael` |
| `image.tag` | Container image tag | `"2.0.0"` |
| `ael.chunkTokens` | ISOM-R2 streaming page size (tokens) | `2048` |
| `ael.microWindowTokens` | Sliced verbatim anchor micro-window size | `1536` |
| `ael.topK` | Default minimum retrieved micro-windows | `2` |
| `ael.compressThresholdTokens` | Auto-compress inline prompts larger than this | `4096` |
| `ael.upstreamProvider` | Optional default upstream (`openai`, `anthropic`, `gemini`, `ollama`, `vllm`) | `""` |
| `apiKeys.existingSecret` | Existing Kubernetes Secret containing upstream provider keys | `""` |
| `resources.requests.memory` | Pod memory request | `256Mi` |
