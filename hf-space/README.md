---
title: Ael Engine v2.5.2 — 4-Paradigm Neural Memory Suite
emoji: 📑
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: agpl-3.0
short_description: Audited 9.24M-token 4-paradigm benchmarks (ISOM-R2)
models:
  - google/gemma-4-E2B-it
  - Qwen/Qwen3.5-2B
  - tiiuae/falcon-mamba-7b-instruct
  - nvidia/Nemotron-Labs-Sigma-3B
datasets:
  - Prannesshkva/ael-4paradigm-sec-benchmark
tags:
  - long-context
  - kv-cache
  - ssm
  - mamba
  - gated-deltanet
  - diffusion-llm
  - mcp
  - isom-r2
---

# Ael Engine (`ael-engine` v2.5.2) — Universal 4-Paradigm Neural Memory Suite

**Audited 9.24M Real-Token 2025–2026 SEC EDGAR & In-Model KV-Cache Evaluations Powered by the ISOM-R2 Architecture**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22649142.svg)](https://doi.org/10.5281/zenodo.22649142)
[![PyPI](https://img.shields.io/badge/PyPI-ael--engine_2.5.2-1d1d1f.svg)](https://pypi.org/project/ael-engine/2.5.2/)
[![VS Marketplace](https://img.shields.io/badge/VS_Marketplace-prannesshkva.ael--isom--r2-374151.svg)](https://marketplace.visualstudio.com/items?itemName=prannesshkva.ael-isom-r2)
[![Author](https://img.shields.io/badge/Author-Prannessh_K._V._A.-374151.svg)](https://www.linkedin.com/in/prannesshkva/)

---

## Executive Summary

This benchmark suite presents the audited multi-million-token evaluations for **Ael (`ael-engine` v2.5.2)**, engineered by **Prannessh K. V. A.** and powered by the **ISOM-R2 (Isometric State Operator Manifold)** bounded-memory runtime.

All evaluations are executed on unpadded, live **2025–2026 SEC EDGAR `10-K`/`10-Q` filings** (`9,238,478` real tokens across `96` filings from `24` public technology companies, up to December 4, 2026) on a single free **Google Colab NVIDIA Tesla T4 (`14.56 GiB` VRAM)** with zero external APIs and zero vector databases. Using Dual-Tier ISOM-R2 orthogonal landmark paging (`255.83 MB` peak CPU heap RAM, $SO(16)$ Cayley orthogonality error $\|Q^\top Q - I\|_F = 1.17 \times 10^{-15}$), Ael unifies **Shared-KV Transformers**, **`3:1` Hybrid Gated-DeltaNet SSMs**, **Pure `0%`-Attention SSMs**, and **Continuous 16D Block-Diffusion LLMs** under a single bounded $O(1)$ memory interface.

---

## Audited 9.24M-Token 4-Paradigm Evaluation Matrix (1× Tesla T4 GPU)

| Model Paradigm | Official Checkpoint | Live SEC EDGAR Corpus | Compression Factor | CPU Retrieval Latency | T4 GPU Decode | Audited Outcome & Empirical Boundary |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Shared-KV Transformer** | [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) | **9,238,478 tok**<br>(96 filings) | **1,513×**<br>(`99.934%`) | **189.9 ms** | **30.61 s** | **22/22** exact 2026 filings cited; in-model `ISOMR2KVMemory-400` (`2.41 MB` KV) achieved **6/6 (100%)** recall vs `StreamingLLM-400` **0/6 (0%)** |
| **2A. 3:1 Hybrid Gated-DeltaNet** | [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) | **9,238,478 tok**<br>(96 filings) | **1,513×**<br>(`99.934%`) | **210.5 ms** | **33.71 s** | **12/12** companies extracted cleanly with zero entity cross-bleed |
| **2B. Pure 0%-Attention SSM** | [`tiiuae/falcon-mamba-7b-instruct`](https://huggingface.co/tiiuae/falcon-mamba-7b-instruct) | **9,238,478 tok**<br>(96 filings) | **1,513×**<br>(`99.934%`) | **226.1 ms** | **125.14 s** | Exact on clean statements (`CRM $11,133M`, `PLTR $10,199,183`); empirically exposes `0%`-attention tabular decay vs `3:1` Hybrid DeltaNet |
| **3. Continuous Diffusion LLM** | [`nvidia/Nemotron-Labs-Sigma-3B`](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B) | **5,624,054 tok**<br>(12 target cos) | **1,936×**<br>(`99.948%`) | **136.6 ms** | **246.27 s**<br>(32-step DDIM) | Exact decimal extraction (`AMD $11.5B +50%`, `ANET $2,709M`, `SNOW $4.7B`) in `7.14 GiB` VRAM (`CFG=3.0`) |

---

## Resources & Reproducibility

* **GitHub Repository**: [github.com/prannesshkva/ael](https://github.com/prannesshkva/ael) (`AGPL-3.0-or-later`)
* **Audited HF Dataset**: [Prannesshkva/ael-4paradigm-sec-benchmark](https://huggingface.co/datasets/Prannesshkva/ael-4paradigm-sec-benchmark)
* **Companion A100 Model Suite**: [Prannesshkva/Ael-Benchmark](https://huggingface.co/spaces/Prannesshkva/Ael-Benchmark)
* **Executed 18-Cell Colab Notebook**: [Evaluation_Ael_4Paradigm_SEC_2026.ipynb](https://colab.research.google.com/github/prannesshkva/ael/blob/main/benchmarks/Evaluation_Ael_4Paradigm_SEC_2026.ipynb)
* **Zenodo DOI**: [10.5281/zenodo.22649142](https://doi.org/10.5281/zenodo.22649142)
* **Author**: [Prannessh K. V. A. (LinkedIn)](https://www.linkedin.com/in/prannesshkva/)
