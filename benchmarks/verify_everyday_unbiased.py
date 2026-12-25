# -*- coding: utf-8 -*-
"""
Unbiased, Unpadded Real-World Everyday Product + Chat + Docs + Repo Benchmark
=============================================================================
Audit Rules Enforced:
  1. ZERO synthetic filler loops (`def filler_fn_i` etc.) and ZERO duplicated files.
     Every corpus file loaded from disk is SHA-256 deduplicated before ingestion.
  2. Engine files (`ael_engine/*.py`) are SHA-256 fingerprinted BEFORE running queries.
  3. Evaluates everyday product development workflows (not just static repo symbols):
     - Real multi-project Markdown docs, configs, and source files on disk
     - Incremental `ael_remember` chat decisions (including a Day-1 -> Day-4 superseded pricing decision)
     - Product Requirements Documents (PRDs), ADRs, and Incident Postmortems (`INC-88`)
     - Inflected plain-English queries (`retries` vs `retry`, `migrating` vs `migrated`, zero backticks)
     - Cross-domain multi-hop queries (chat memory + PRD + real codebase module in 1 turn)
     - Live `ael_ingest_source` HTTPS URL + GitHub repository streaming (`prannesshkva/homebrew-tap`)
     - Adversarial zero-keyword-overlap paraphrase test (transparently exposing Tier-1 lexical limits!)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ael_engine.manifold import DualTierISOMR2Manifold
from ael_engine.mcp_server import McpSessionPool, handle_mcp_request


def _fingerprint_engine() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in ("manifold.py", "sources.py", "mcp_server.py", "proxy.py"):
        p = REPO_ROOT / "ael_engine" / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def _collect_real_unpadded_workspace_files(scratch_root: Path) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    """
    Loads real, distinct files across diverse local projects (Markdown docs, YAML/JSON/TOML configs,
    Python & TypeScript/React modules) with strict SHA-256 content deduplication and zero padding.
    """
    project_names = [
        "ael-engine",
        "cloudops-finops-agent",
        "mediflow-ai",
        "bms-platform",
        "lendguard-qa",
        "psych-tutor-web",
        "manufacturing-defect-root-cause-panel",
        "sagus-mcp",
    ]
    allowed_ext = {".md", ".py", ".ts", ".tsx", ".js", ".yaml", ".yml", ".toml"}
    skip_dirs = {
        ".git", "node_modules", ".venv", "venv", "__pycache__",
        "dist", "build", ".next", "target", ".pytest_cache", "benchmarks",
    }
    seen_hashes = set()
    docs: List[Tuple[str, str]] = []
    ext_counts: Dict[str, int] = {}

    for proj in project_names:
        p_root = scratch_root / proj
        if not p_root.is_dir():
            continue
        for fpath in sorted(p_root.rglob("*")):
            if not fpath.is_file():
                continue
            if any(part in skip_dirs for part in fpath.parts):
                continue
            ext = fpath.suffix.lower()
            if ext not in allowed_ext:
                continue
            # Exclude synthetic benchmark generators so no synthetic strings enter the corpus
            if "benchmark" in fpath.name.lower() or fpath.stat().st_size > 250_000:
                continue
            try:
                raw = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(raw.strip()) < 80:
                continue
            digest = hashlib.sha256(raw.strip().encode("utf-8", errors="ignore")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            rel = f"{proj}/{fpath.relative_to(p_root).as_posix()}"
            docs.append((rel, f"# FILE: {rel}\n{raw}\n"))
            ext_counts[ext] = ext_counts.get(ext, 0) + 1

    return docs, ext_counts


def run_unbiased_evaluation() -> Dict[str, Any]:
    fingerprints = _fingerprint_engine()
    scratch_root = REPO_ROOT.parent
    real_docs, ext_counts = _collect_real_unpadded_workspace_files(scratch_root)

    with tempfile.TemporaryDirectory() as tmpdir:
        journal_path = Path(tmpdir) / "product_team_memory.jsonl"
        base_manifold = DualTierISOMR2Manifold(persist_path=journal_path)
        ingest_stats = base_manifold.ingest_documents(real_docs, reset=True)

        # Simulate realistic multi-day everyday product development & chat stream (zero padding)
        session_pool = McpSessionPool(max_sessions=16)
        sid, session_manifold = session_pool.get_or_create("everyday-product-dev-session")

        # 1. Multi-day chat memories via MCP `ael_remember` (including a superseded pricing decision!)
        memories = [
            {
                "topic": "billing-pricing-tiers",
                "kind": "decision",
                "ts": "2026-12-18T10:15:00Z",
                "content": (
                    "Initial draft pricing discussed in standup: Starter tier at $19/month (3 seats) "
                    "and Team Pro tier at $49/month (5 seats) with 14-day trial."
                ),
            },
            {
                "topic": "billing-pricing-tiers",
                "kind": "decision",
                "ts": "2026-12-22T16:40:00Z",
                "content": (
                    "SUPERSEDING DECISION on billing-pricing-tiers: After margin review, Team Pro tier is updated "
                    "from $49/month to $79/month with 12 included seats and annual 20% discount, effective 2027-02-15."
                ),
            },
            {
                "topic": "mobile-offline-sync",
                "kind": "chat",
                "ts": "2026-12-23T11:05:00Z",
                "content": (
                    "Design sync takeaway: iOS & Android field app will queue offline mutations in SQLite WAL "
                    "for up to 14 days and reconcile conflicts using hybrid logical clocks (HLC)."
                ),
            },
            {
                "topic": "Pure-Lexical-Boundary-Note",
                "kind": "note",
                "ts": "2026-12-23T15:00:00Z",
                "content": (
                    "Executive travel policy: employees booking transcontinental flights exceeding nine hours "
                    "may select business cabin seating when approved by their VP."
                ),
            },
        ]
        for m in memories:
            base_manifold.remember(
                content=m["content"],
                topic=m["topic"],
                kind=m["kind"],
                timestamp=m["ts"],
            )

        # 2. Pasted PRD, ADR, and Incident Postmortem via MCP `ael_ingest_text` (`reset=False`)
        prd_and_ops_docs = [
            (
                "docs/prd/enterprise-sso-scim-v2.md",
                """# PRD: Enterprise SAML 2.0 SSO & SCIM Directory Sync
**Owner**: Identity & Access Squad
**Target GA Date**: 2027-03-10
**Status**: Approved for Q1 Sprint 4

## Overview
Regulated enterprise customers require Okta and Microsoft Entra ID single sign-on before procurement approval.

## Functional Requirements
- **Assertion Consumer URL**: Must listen on dedicated TLS port `9443` with SHA-256 signature verification and clock-skew tolerance of `90 seconds`.
- **SCIM Deprovisioning SLA**: When an employee is deactivated in Okta, active refresh tokens must be revoked within `45 seconds`.
- **Outbound Webhook Delivery**: Audit webhooks sent to customer SIEM endpoints must retry up to `6 times` with exponential jittered backoff (`2s` initial, `120s` cap) on HTTP `429` or `5xx`.
""",
            ),
            (
                "docs/adr/ADR-14-event-bus.md",
                """# ADR-14: Migrating Telemetry Event Bus from Redis Streams to NATS JetStream
**Date**: 2026-12-19
**Decision**: Migrate high-volume ingestion topics from Redis Streams to NATS JetStream (`v2.10`).
**Configuration**:
- Stream retention window: `72 hours` on NVMe file store
- Consumer `max_ack_pending`: `2048` messages per shard
- Deduplication header window: `5 minutes` via `Nats-Msg-Id`
""",
            ),
            (
                "docs/incidents/INC-88-pgbouncer-502.md",
                """# Incident Postmortem INC-88: Checkout API HTTP 502 Spike
**Date**: 2026-12-20
**Duration**: 19 minutes (14:12 UTC – 14:31 UTC)
**Root Cause**: PgBouncer was deployed with `pool_mode = session` and `max_client_conn = 400`. Long-lived idle SSE transactions starved checkout workers.
**Remediation**: Switched PgBouncer to `pool_mode = transaction`, raised `max_client_conn = 2500`, and disabled prepared statements on transaction-pooled connections.
""",
            ),
        ]
        for lbl, txt in prd_and_ops_docs:
            res_ing = handle_mcp_request(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "ael_ingest_text",
                        "arguments": {"context": txt, "source_label": lbl, "reset": False},
                    },
                },
                manifold=session_manifold,
                remote_mode=True,
                base_manifold=base_manifold,
            )
            assert res_ing and res_ing["result"]["isError"] is False

        # 3. Live network ingestion via MCP `ael_ingest_source` (real public GitHub repo + real HTTPS JSON manifest)
        live_net_results: List[Dict[str, Any]] = []
        for live_src in (
            "prannesshkva/homebrew-tap",
            "https://raw.githubusercontent.com/prannesshkva/ael/main/server.json",
        ):
            t_net = time.perf_counter()
            net_resp = handle_mcp_request(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "ael_ingest_source",
                        "arguments": {"source": live_src, "reset": False},
                    },
                },
                manifold=session_manifold,
                remote_mode=True,
                base_manifold=base_manifold,
            )
            elapsed_net_ms = round((time.perf_counter() - t_net) * 1000.0, 1)
            assert net_resp is not None
            is_err = net_resp["result"]["isError"]
            payload_txt = net_resp["result"]["content"][0]["text"]
            live_net_results.append(
                {
                    "source": live_src,
                    "ok": not is_err,
                    "fetch_and_index_ms": elapsed_net_ms,
                    "response": json.loads(payload_txt) if not is_err else payload_txt,
                }
            )

        # 4. Verify cold-restart JSONL journal durability (zero data migration)
        restarted_check = DualTierISOMR2Manifold(persist_path=journal_path)
        journal_reloaded_chunks = len(restarted_check.chunks)

        # 5. Blind Evaluation Suite across 10 diverse everyday product & engineering queries
        #    (9 standard everyday queries + 1 deliberate zero-word-overlap adversarial synonym query!)
        queries: List[Dict[str, Any]] = [
            {
                "id": "Q1_superseded_chat_decision",
                "category": "Everyday Chat Memory (Revision Tracking)",
                "query": "What is our current Team Pro monthly price, seat count, and effective date after the pricing review?",
                "must_contain": ["$79/month", "12 included seats", "2027-02-15"],
            },
            {
                "id": "Q2_inflected_prd_sla",
                "category": "PRD Prose + Morphological Inflection (`retries` -> `retry`)",
                "query": "How many webhook retries do we do for customer SIEM endpoints and what port is the SAML assertion consumer on?",
                "must_contain": ["6 times", "9443", "45 seconds"],
            },
            {
                "id": "Q3_incident_postmortem",
                "category": "Incident Postmortem (`INC-88` Numbers & Remediation)",
                "query": "Why did INC-88 trigger 502 errors on checkout and what pool_mode fixed PgBouncer?",
                "must_contain": ["pool_mode = transaction", "2500", "400"],
            },
            {
                "id": "Q4_adr_migration",
                "category": "ADR Architecture Decision (`migrating` -> `Migrate`)",
                "query": "In ADR-14, after migrating our telemetry event bus to JetStream, what retention window and max_ack_pending did we pick?",
                "must_contain": ["72 hours", "2048", "Nats-Msg-Id"],
            },
            {
                "id": "Q5_mobile_chat_takeaway",
                "category": "Everyday Design Sync Note (Plain English)",
                "query": "How does the mobile field app store offline changes and resolve sync conflicts?",
                "must_contain": ["SQLite WAL", "14 days", "HLC"],
            },
            {
                "id": "Q6_cross_domain_multihop",
                "category": "Cross-Domain Multi-Hop (Chat Memory + PRD + Codebase Symbol)",
                "query": "Retrieve the SCIM token revocation SLA, the Team Pro $79 effective date, and how McpSessionPool evicts expired sessions.",
                "must_contain": ["45 seconds", "2027-02-15", "_evict_expired_locked"],
            },
            {
                "id": "Q7_live_github_repo_fetch",
                "category": "Live Streamed GitHub Repo (`prannesshkva/homebrew-tap`)",
                "query": "In the homebrew-tap Formula for ael, how is the virtualenv installed and tested?",
                "must_contain": ["homebrew-tap/Formula/ael.rb", "Language::Python::Virtualenv"],
            },
            {
                "id": "Q8_live_https_url_fetch",
                "category": "Live Streamed HTTPS Manifest (`server.json`)",
                "query": "What registry package identifier and transport type are declared in the remote server.json URL?",
                "must_contain": ["io.github.prannesshkva/ael", "pypi"],
            },
            {
                "id": "Q9_multi_repo_real_code",
                "category": "Multi-Project Real Workspace Code (Plain English, Zero Backticks)",
                "query": "How does ContinuousSOLieManifold compute the Cayley operator matrix and check orthogonality error?",
                "must_contain": ["np.linalg.solve", "orthogonality_error"],
            },
            {
                "id": "Q10_adversarial_zero_overlap_synonym",
                "category": "Adversarial Zero-Keyword-Overlap Paraphrase (Tier-1 Lexical Stress Test)",
                # Deliberately shares ZERO words or stems with "Executive travel policy: employees booking transcontinental flights exceeding nine hours may select business cabin seating when approved by their VP."
                "query": "Can staff upgrade to first-class airplane tickets on long international trips?",
                "must_contain": ["transcontinental", "business cabin"],
            },
        ]

        stats_before = json.loads(
            handle_mcp_request(
                {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "ael_manifold_stats", "arguments": {}}},
                manifold=session_manifold,
                remote_mode=True,
                base_manifold=base_manifold,
            )["result"]["content"][0]["text"]
        )

        query_reports: List[Dict[str, Any]] = []
        standard_passed = 0
        standard_total = 0

        for q in queries:
            t_q = time.perf_counter()
            mcp_out = handle_mcp_request(
                {
                    "jsonrpc": "2.0",
                    "id": 100,
                    "method": "tools/call",
                    "params": {
                        "name": "ael_retrieve_salient_windows",
                        "arguments": {"query": q["query"], "top_k": 3},
                    },
                },
                manifold=session_manifold,
                remote_mode=True,
                base_manifold=base_manifold,
            )
            wall_ms = round((time.perf_counter() - t_q) * 1000.0, 2)
            txt = mcp_out["result"]["content"][0]["text"]
            found = [needle for needle in q["must_contain"] if needle.lower() in txt.lower()]
            missed = [needle for needle in q["must_contain"] if needle.lower() not in txt.lower()]
            passed = len(missed) == 0

            is_adversarial = q["id"].startswith("Q10_")
            if not is_adversarial:
                standard_total += 1
                if passed:
                    standard_passed += 1

            header_line = txt.splitlines()[0] if txt else ""
            query_reports.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "passed": passed,
                    "facts_found": f"{len(found)}/{len(q['must_contain'])}",
                    "missed_facts": missed,
                    "wall_ms": wall_ms,
                    "telemetry_header": header_line,
                }
            )

    summary = {
        "engine_sha256_fingerprints_frozen_pre_eval": fingerprints,
        "corpus_integrity": {
            "synthetic_padding_used": False,
            "sha256_deduplicated_real_files_from_disk": len(real_docs),
            "file_extension_breakdown": ext_counts,
            "base_workspace_tokens": ingest_stats["total_tokens"],
            "combined_everyday_tokens_indexed": stats_before["total_tokens_indexed"],
            "combined_chunks_indexed": stats_before["chunks_indexed"],
            "jsonl_journal_cold_restart_chunks_recovered": journal_reloaded_chunks,
            "cayley_orthogonality_error": stats_before["cayley_orthogonality_error"],
        },
        "live_network_source_ingestion": live_net_results,
        "evaluation_results": {
            "everyday_product_chat_docs_code_queries": f"{standard_passed}/{standard_total} ({round(100.0 * standard_passed / max(1, standard_total), 1)}%)",
            "adversarial_zero_word_overlap_synonym_passed": query_reports[-1]["passed"],
            "all_10_queries_including_adversarial": f"{sum(1 for r in query_reports if r['passed'])}/{len(query_reports)}",
            "per_query_breakdown": query_reports,
        },
    }
    return summary


if __name__ == "__main__":
    report = run_unbiased_evaluation()
    print(json.dumps(report, indent=2))
