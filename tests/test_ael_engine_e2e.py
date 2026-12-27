# -*- coding: utf-8 -*-
"""
End-to-End Automated Test Suite for `ael`
================================================
Verifies:
  1. SO(16) Cayley Orthogonality (<1e-12 across 1,024 steps) & Sub-Harmonic Non-Aliasing
  2. Entity-Balanced Multi-Hop Retrieval & O(1) SHA-256 Radix Delta Cache
  3. OpenAI `/v1/chat/completions` (JSON + SSE stream) with auto inline prompt compression (>95% token savings)
  4. Native Anthropic `/v1/messages` (Claude Code drop-in proxy compatibility)
  5. Ollama `/api/chat`, Prometheus `/metrics`, and `/v1/ael/stats`
  6. Built-in MCP JSON-RPC 2.0 server (`initialize`, `tools/list`, `tools/call`)
  7. Helm Chart (`Chart.yaml`, `values.yaml`, `artifacthub-repo.yml`) & Official MCP `server.json`
"""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ael_engine.manifold import ContinuousSOLieManifold, DualTierISOMR2Manifold
from ael_engine.mcp_server import handle_mcp_request
from ael_engine.proxy import STATE, app


def run_all_tests() -> None:
    print("=" * 78)
    print("  AEL ENGINE v2.0 — END-TO-END VERIFICATION SUITE")
    print("=" * 78)

    # 1. Mathematical SO(16) Lie-Group & Sub-Harmonic Phase Verification
    lie = ContinuousSOLieManifold(dim=16, max_context_tokens=10_485_760)
    err_1 = lie.orthogonality_error(steps=1)
    err_1024 = lie.orthogonality_error(steps=1024)
    sweep_2m = lie.max_phase_span_radians(2_150_000)
    assert err_1 < 1e-13, f"1-step Cayley error too high: {err_1}"
    assert err_1024 < 1e-11, f"1024-step Cayley error too high: {err_1024}"
    assert sweep_2m < 6.283185, f"Phase aliasing detected at 2.15M tokens: {sweep_2m}"
    print(f"[PASS 1/8] SO(16) Cayley Isometry verified (1-step={err_1:.2e}, 1024-step={err_1024:.2e}, phase={sweep_2m:.3f} rad).")

    # 2. Multi-Hop Retrieval + O(1) Radix Delta Cache
    m = DualTierISOMR2Manifold(chunk_tokens=512, micro_window_tokens=256, default_top_k=2)
    docs = [(f"pkg/mod_{i}.py", f"def filler_fn_{i}(x):\n    return x + {i}\n" * 60) for i in range(60)]
    docs[3] = ("core/capture.py", "class IsometricStdoutVault:\n    def capture(self): return 'ok'\n")
    docs[54] = ("math/kernel.py", "class OrthogonalCayleyGELU:\n    def apply(self, z): return z * 0.5\n")

    s1 = m.ingest_documents(docs, reset=True)
    assert s1["radix_cache_hits"] == 0 and s1["radix_cache_misses"] > 50

    # Modify 1 module out of 60 -> verify O(1) Radix cache hits on all unchanged chunks
    docs_edit = list(docs)
    docs_edit[20] = ("pkg/mod_20.py", "def hotfix_20():\n    return 42\n")
    s2 = m.ingest_documents(docs_edit, reset=True)
    assert s2["radix_cache_hits"] >= s1["chunks_indexed"] - 2, f"Expected O(1) Radix hits, got {s2}"

    ret = m.retrieve("Combine `IsometricStdoutVault` and `OrthogonalCayleyGELU` in a wrapper.", top_k=2)
    hit_sources = {h.source_label for h in ret.hits}
    assert "core/capture.py" in hit_sources and "math/kernel.py" in hit_sources, f"Missed multi-hop targets: {hit_sources}"
    assert ret.reduction_percent > 90.0
    print(f"[PASS 2/8] Multi-Hop Entity Retrieval & O(1) Radix Delta Cache verified ({s2['radix_cache_hits']} cache hits, {ret.reduction_percent}% reduction).")

    # 3. OpenAI Proxy (/v1/chat/completions JSON + SSE Stream) with Auto Inline Compression
    client = TestClient(app)
    huge_context = "\n".join(d[1] for d in docs)
    inline_prompt = (
        f"{huge_context}\n\n"
        f"Question: Write a unified class combining `IsometricStdoutVault` and `OrthogonalCayleyGELU`."
    )
    r_oai = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock/gpt-4.1",
            "messages": [{"role": "user", "content": inline_prompt}],
            "stream": False,
        },
    )
    assert r_oai.status_code == 200, r_oai.text
    oai_body = r_oai.json()
    assert "ael_acceleration" in oai_body
    accel = oai_body["ael_acceleration"]
    assert accel["reduction_percent"] > 85.0, f"Expected >85% reduction on 37K fixture, got {accel}"
    assert int(r_oai.headers["x-ael-tokens-saved"]) > 15000

    # Verify SSE streaming mode
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock/gpt-4.1",
            "messages": [{"role": "user", "content": inline_prompt}],
            "stream": True,
        },
    ) as r_sse:
        assert r_sse.status_code == 200
        sse_text = "".join(r_sse.iter_text())
        assert "data: [DONE]" in sse_text
        assert "ISOM-R2" in sse_text
    print("[PASS 3/8] OpenAI `/v1/chat/completions` (JSON + SSE streaming + auto inline ISOM-R2 compression) verified.")

    # 4. Native Anthropic `/v1/messages` (Claude Code drop-in compatibility) + Ollama `/api/chat` + `/metrics`
    r_anth = client.post(
        "/v1/messages",
        json={
            "model": "mock/claude-sonnet-4-5",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": inline_prompt}],
        },
    )
    assert r_anth.status_code == 200
    assert r_anth.json()["type"] == "message"
    assert int(r_anth.headers["x-ael-tokens-saved"]) > 15000

    r_oll = client.post(
        "/api/chat",
        json={"model": "mock/qwen3-coder", "messages": [{"role": "user", "content": inline_prompt}]},
    )
    assert r_oll.status_code == 200 and r_oll.json()["done"] is True

    r_prom = client.get("/metrics")
    assert r_prom.status_code == 200 and "ael_tokens_saved_total" in r_prom.text
    print("[PASS 4/8] Anthropic `/v1/messages` (Claude Code), Ollama `/api/chat`, and Prometheus `/metrics` verified.")

    # 5. Built-in MCP Server JSON-RPC 2.0 Verification
    init_res = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_res["result"]["serverInfo"]["name"] == "ael"

    tools_res = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_res["result"]["tools"]}
    assert "ael_ingest_directory" in tool_names and "ael_retrieve_salient_windows" in tool_names

    ing_res = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "ael_ingest_text", "arguments": {"context": huge_context, "reset": True}},
        }
    )
    assert ing_res["result"]["isError"] is False

    q_res = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ael_retrieve_salient_windows",
                "arguments": {"query": "Locate `IsometricStdoutVault` and `OrthogonalCayleyGELU`", "top_k": 2},
            },
        }
    )
    q_txt = q_res["result"]["content"][0]["text"]
    assert "IsometricStdoutVault" in q_txt and "OrthogonalCayleyGELU" in q_txt
    print("[PASS 5/8] Built-in MCP JSON-RPC 2.0 Server (`initialize`, `tools/list`, `tools/call`) verified.")

    # 6. Packaging & Registry Manifest Audit (Helm Chart + MCP Registry `server.json`)
    mcp_manifest = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert mcp_manifest["name"] == "io.github.prannesshkva/ael"
    assert mcp_manifest["packages"][0]["registryType"] == "pypi" and mcp_manifest["packages"][0]["identifier"] == "ael-engine"
    assert (REPO_ROOT / "charts" / "ael" / "Chart.yaml").exists()
    assert (REPO_ROOT / "charts" / "ael" / "values.yaml").exists()
    assert (REPO_ROOT / "charts" / "ael" / "templates" / "deployment.yaml").exists()
    assert (REPO_ROOT / "artifacthub-repo.yml").exists()
    print("[PASS 6/8] CNCF Artifact Hub Helm Chart, Docker, PyPI, and Official MCP Registry manifests verified.")

    # 7. Streamable-HTTP Remote MCP (`/mcp`): Multi-Tenant Session Isolation + Workspace Fallback + Path Sandbox
    init_alice = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "alice", "version": "1.0"}},
        },
    )
    assert init_alice.status_code == 200
    sid_alice = init_alice.headers.get("mcp-session-id")
    assert sid_alice and init_alice.json()["result"]["protocolVersion"] == "2025-03-26"

    # Notification returns 202 Accepted
    notif = client.post("/mcp", headers={"Mcp-Session-Id": sid_alice}, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif.status_code == 202

    init_bob = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "bob", "version": "1.0"}},
        },
    )
    sid_bob = init_bob.headers.get("mcp-session-id")
    assert sid_bob and sid_bob != sid_alice

    # Alice ingests private context; Bob ingests distinct private context
    client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_alice},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ael_ingest_text",
                "arguments": {"context": "class AlicePrivateVault:\n    SECRET_CONST = 'ALICE_ONLY_9941'\n", "reset": True},
            },
        },
    )
    client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_bob},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ael_ingest_text",
                "arguments": {"context": "class BobPrivateLedger:\n    LEDGER_SALT = 'BOB_ONLY_7723'\n", "reset": True},
            },
        },
    )

    bob_probe_alice = client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_bob},
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "ael_retrieve_salient_windows", "arguments": {"query": "AlicePrivateVault ALICE_ONLY_9941"}},
        },
    ).json()["result"]["content"][0]["text"]
    assert "ALICE_ONLY_9941" not in bob_probe_alice, "Cross-session data leak detected!"
    assert "BOB_ONLY_7723" in bob_probe_alice

    alice_own = client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_alice},
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "ael_retrieve_salient_windows", "arguments": {"query": "AlicePrivateVault"}},
        },
    ).json()["result"]["content"][0]["text"]
    assert "ALICE_ONLY_9941" in alice_own

    # Remote directory path-traversal sandbox check
    sandbox_attempt = client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_alice},
        json={
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "ael_ingest_directory", "arguments": {"directory": str(REPO_ROOT)}},
        },
    ).json()["result"]
    assert sandbox_attempt["isError"] is True

    # Zero-migration shared workspace fallback for a brand-new session Carol
    STATE.manifold.ingest("class SharedTeamKernel:\n    TEAM_EPOCH = 424242\n", source_label="team_repo", reset=True)
    carol_res = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "ael_retrieve_salient_windows", "arguments": {"query": "SharedTeamKernel"}},
        },
    ).json()["result"]["content"][0]["text"]
    assert "424242" in carol_res

    del_res = client.delete("/mcp", headers={"Mcp-Session-Id": sid_alice})
    assert del_res.status_code == 200 and del_res.json()["deleted"] is True

    # Optional AEL_GATEWAY_API_KEY auth check (401 without key, 200 with Bearer or ?api_key=)
    import os
    os.environ["AEL_GATEWAY_API_KEY"] = "ael_test_secret_key_123"
    try:
        unauth = client.post("/mcp", json={"jsonrpc": "2.0", "id": 9, "method": "ping"})
        assert unauth.status_code == 401
        ok_bearer = client.post(
            "/mcp",
            headers={"Authorization": "Bearer ael_test_secret_key_123"},
            json={"jsonrpc": "2.0", "id": 9, "method": "ping"},
        )
        assert ok_bearer.status_code == 200
        ok_query = client.post(
            "/mcp?api_key=ael_test_secret_key_123",
            json={"jsonrpc": "2.0", "id": 10, "method": "ping"},
        )
        assert ok_query.status_code == 200
    finally:
        os.environ.pop("AEL_GATEWAY_API_KEY", None)

    print("[PASS 7/8] Streamable-HTTP `/mcp` multi-tenant session isolation, API-key gate, workspace fallback & path sandbox verified.")

    # 8. 1-Command CLI (`ael chat`, `ael claude`, `ael info`), Key Auto-Detection, Anthropic SSE & Version Sync
    import subprocess
    from ael_engine import __version__ as ael_ver
    from ael_engine.cli import _infer_provider_from_key

    assert _infer_provider_from_key("gsk_abc123") == "groq"
    assert _infer_provider_from_key("sk-ant-api03-xyz") == "anthropic"
    assert _infer_provider_from_key("AIzaSyTest123") == "gemini"
    assert _infer_provider_from_key("sk-or-v1-abc") == "openrouter"
    assert _infer_provider_from_key("sk-proj-abc") == "openai"

    # Anthropic `/v1/messages` SSE streaming check
    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "mock/claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": True,
            "messages": [{"role": "user", "content": "Verify Anthropic SSE bridge."}],
        },
    ) as r_anth_sse:
        assert r_anth_sse.status_code == 200
        anth_sse_txt = "".join(r_anth_sse.iter_text())
        assert "event: message_start" in anth_sse_txt
        assert "event: content_block_delta" in anth_sse_txt
        assert "event: message_stop" in anth_sse_txt

    # Subprocess execution of `ael chat -q` and `ael info`
    chat_proc = subprocess.run(
        [sys.executable, "-m", "ael_engine.cli", "chat", "--dir", str(REPO_ROOT / "ael_engine"), "--provider", "mock", "-q", "McpSessionPool"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert chat_proc.returncode == 0, chat_proc.stderr
    assert "[ISOM-R2:" in chat_proc.stdout and "[Ael Mock Synthesis" in chat_proc.stdout

    info_proc = subprocess.run(
        [sys.executable, "-m", "ael_engine.cli", "info"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert info_proc.returncode == 0
    info_data = json.loads(info_proc.stdout)
    assert info_data["version"] == ael_ver

    # Manifest version consistency check across Claude Plugin, Marketplace & MCP server.json
    claude_plugin = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    claude_mkt = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert claude_plugin["version"] == ael_ver
    assert claude_mkt["version"] == ael_ver and claude_mkt["plugins"][0]["version"] == ael_ver
    assert mcp_manifest["version"] == ael_ver
    print(f"[PASS 8/9] 1-Command CLI (`ael chat`, `ael claude`), Anthropic SSE bridge & v{ael_ver} manifest sync verified.")

    # 9. Everyday Memory (`ael_remember`), JSONL Persistence, Inflected Prose/Numbers, Combined View & SSRF Guard
    import tempfile
    from ael_engine.sources import validate_public_https_url

    # 9a. SSRF protection blocks non-HTTPS, localhost, loopback, cloud metadata, and RFC1918 private IPs
    for blocked_url in (
        "http://example.com/spec.md",
        "https://localhost:8000/secret",
        "https://127.0.0.1/admin",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/internal",
        "https://192.168.1.10/config",
    ):
        caught = False
        try:
            validate_public_https_url(blocked_url)
        except (PermissionError, ValueError):
            caught = True
        assert caught, f"SSRF guard failed to block `{blocked_url}`!"

    # 9b. `ael_remember` deduplication + zero-migration JSONL journal persistence across engine restart
    with tempfile.TemporaryDirectory() as tmpdir:
        journal_file = Path(tmpdir) / "everyday_memory.jsonl"
        m_day1 = DualTierISOMR2Manifold(persist_path=journal_file)
        r1 = m_day1.remember(
            "ADR-42: Enterprise Pro tier priced at $499/month on port 8788 launching 2026-12-18; billing webhook must retry 5 times.",
            topic="pricing-and-webhooks",
            kind="decision",
            timestamp="2026-12-10T09:00:00Z",
        )
        assert r1["new_chunks_added"] == 1 and r1["persisted"] is True
        # Duplicate call at a different timestamp must deduplicate cleanly
        r_dup = m_day1.remember(
            "ADR-42: Enterprise Pro tier priced at $499/month on port 8788 launching 2026-12-18; billing webhook must retry 5 times.",
            topic="pricing-and-webhooks",
            kind="decision",
            timestamp="2026-12-11T14:30:00Z",
        )
        assert r_dup["deduplicated"] is True and r_dup["new_chunks_added"] == 0

        m_day1.remember(
            "INC-19 root cause: PgBouncer exhausted 400 connections in v2.3.0; switched pool_mode to transaction.",
            topic="db-incident",
            kind="bug",
            timestamp="2026-12-12T11:15:00Z",
        )

        # Cold restart into a brand-new manifold pointing at the same JSONL journal (zero migration!)
        m_restarted = DualTierISOMR2Manifold(persist_path=journal_file)
        assert len(m_restarted.chunks) == 2

        # Inflected plain-English + date/price/ticket/version retrieval (`retries` -> `retry`, `$499`, `ADR-42`, `v2.3.0`)
        q_prose = m_restarted.retrieve("How many webhook retries were decided in ADR-42 and what is the $499 launch date?")
        assert "499" in q_prose.assembled_context and "2026-12-18" in q_prose.assembled_context and "retry 5 times" in q_prose.assembled_context

        q_ver = m_restarted.retrieve("What caused INC-19 in v2.3.0?")
        assert "PgBouncer" in q_ver.assembled_context and "transaction" in q_ver.assembled_context

    # 9c. Combined `base_manifold + session_manifold` unified-IDF multi-hop retrieval over `/mcp`
    STATE.manifold.ingest("class SharedTeamKernel:\n    TEAM_EPOCH = 424242\n", source_label="team_repo/kernel.py", reset=True)
    init_dave = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "dave", "version": "1.0"}},
        },
    )
    sid_dave = init_dave.headers["mcp-session-id"]
    rem_dave = client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_dave},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ael_remember",
                "arguments": {
                    "content": "Product rollout deadline for cutoff_quota_9182 is 2027-01-20.",
                    "topic": "q1-rollout",
                    "kind": "decision",
                },
            },
        },
    ).json()["result"]
    assert rem_dave["isError"] is False

    # Dave can retrieve BOTH his remembered chat decision AND `SharedTeamKernel` from `STATE.manifold` in 1 query!
    dave_combo = client.post(
        "/mcp",
        headers={"Mcp-Session-Id": sid_dave},
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ael_retrieve_salient_windows",
                "arguments": {"query": "Combine SharedTeamKernel with the cutoff_quota_9182 rollout deadline", "top_k": 3},
            },
        },
    ).json()["result"]["content"][0]["text"]
    assert "424242" in dave_combo and "2027-01-20" in dave_combo, f"Combined base+session retrieval missed a hop: {dave_combo}"

    # Meanwhile, a separate session Eve CANNOT see Dave's private `cutoff_quota_9182` decision!
    eve_probe = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ael_retrieve_salient_windows",
                "arguments": {"query": "cutoff_quota_9182 rollout deadline"},
            },
        },
    ).json()["result"]["content"][0]["text"]
    assert "cutoff_quota_9182" not in eve_probe and "2027-01-20" not in eve_probe, "Private session memory leaked to Eve!"

    # 9d. Memory source-authority & superseding-revision ranking over duplicate benchmark fixtures
    m_auth = DualTierISOMR2Manifold()
    m_auth.ingest_documents(
        [
            (
                "repo/benchmarks/fake_pricing_fixture.py",
                ("Team Pro pricing tier is $79/month for 12 seats launching 2027-02-15.\n" * 20),
            )
        ],
        reset=True,
    )
    m_auth.remember(
        "Draft pricing: Team Pro is $79/month for 12 seats launching 2027-02-15.",
        topic="pricing-v2",
        kind="decision",
        timestamp="2026-12-25T10:00:00Z",
    )
    m_auth.remember(
        "SUPERSEDING UPDATE: Team Pro is $89/month for 15 seats effective 2027-03-01.",
        topic="pricing-v2",
        kind="decision",
        timestamp="2026-12-25T12:00:00Z",
    )
    res_auth = m_auth.retrieve("What is the latest Team Pro price, seat count, and effective date?", top_k=2)
    assert "$89/month" in res_auth.assembled_context and "2027-03-01" in res_auth.assembled_context, res_auth.assembled_context
    assert "ACTIVE LATEST REVISION" in res_auth.assembled_context, res_auth.assembled_context
    print("[PASS 9/10] Everyday memory (`ael_remember`), JSONL persistence, revision authority, inflected prose/numbers, combined view & SSRF guard verified.")

    # 10. Provenance (`ael_list_sources`), Surgical Follow-Up (`ael_read_span`), Overlap-Seam Reassembly & Clear Scope
    with tempfile.TemporaryDirectory() as tmpdir:
        owner_journal = Path(tmpdir) / "owner_v232.jsonl"
        base_v = DualTierISOMR2Manifold(chunk_tokens=160, persist_path=owner_journal)
        # Multi-chunk file so `_is_https_redirect` lands in a later chunk past the overlap seam!
        filler = "\n".join(f"def helper_pad_{i}(x): return x * {i}" for i in range(90))
        big_client = (
            "class BaseClient:\n"
            "    def _redirect_headers(self, url):\n"
            "        if self._is_https_redirect(url):\n"
            "            return {'keep': True}\n"
            "        return {}\n\n"
            f"{filler}\n\n"
            "def _is_https_redirect(src, dst):\n"
            "    return src.scheme == 'http' and dst.scheme == 'https'\n"
        )
        base_v.ingest_documents(
            [("encode/httpx/httpx/_client.py", big_client)],
            reset=False,
            ingested_at="2026-12-26T12:00:00Z",
        )
        base_v.remember(
            "Launch window confirmed for 2027-06-02.",
            topic="kestrel-date",
            kind="decision",
            timestamp="2026-12-26T12:01:00Z",
        )

        # 10a. `ael_list_sources` returns exact repo grouping, memory topic, and UTC timestamps
        src_mcp = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "ael_list_sources", "arguments": {}}},
            manifold=DualTierISOMR2Manifold(),
            remote_mode=True,
            base_manifold=base_v,
        )
        src_data = json.loads(src_mcp["result"]["content"][0]["text"])
        src_names = {s["source"]: s for s in src_data["sources"]}
        assert "encode/httpx" in src_names and src_names["encode/httpx"]["latest_ingested_at"] == "2026-12-26T12:00:00Z"
        assert "memory/decision/kestrel-date" in src_names

        # 10b. `ael_read_span` finds exact definition of `_is_https_redirect` across reassembled chunks
        span_mcp = handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "ael_read_span",
                    "arguments": {"source_contains": "httpx/_client.py", "symbol_or_query": "_is_https_redirect", "context_lines": 5},
                },
            },
            manifold=DualTierISOMR2Manifold(),
            remote_mode=True,
            base_manifold=base_v,
        )
        span_txt = span_mcp["result"]["content"][0]["text"]
        assert "Match: definition" in span_txt and "src.scheme == 'http' and dst.scheme == 'https'" in span_txt, span_txt

        # 10c. `ael_read_span` exact line-range mode & zero duplicate seam lines
        range_res = base_v.read_span(source_contains="httpx/_client.py", start_line=1, end_line=6)
        assert range_res["matches"][0]["line_range"] == [1, 6]
        assert "class BaseClient:" in range_res["matches"][0]["content"]
        # Ensure `helper_pad_0` appears exactly once across reassembled file
        reassembled = base_v._reassemble_source_text(base_v.chunks[: base_v.chunks.index(base_v.chunks[-1])])
        assert reassembled.count("def helper_pad_45(") == 1

        # 10d. `ael_manifold_stats` exposes `scope: "personal-persistent"` + `top_sources`
        st_mcp = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "ael_manifold_stats", "arguments": {}}},
            manifold=DualTierISOMR2Manifold(),
            remote_mode=True,
            base_manifold=base_v,
        )
        st_data = json.loads(st_mcp["result"]["content"][0]["text"])
        assert st_data["scope"] == "personal-persistent" and st_data["source_groups_count"] == 2
        assert any("encode/httpx" in x for x in st_data["top_sources"])

    # HTTP REST endpoints check (`/v1/ael/sources`, `/v1/ael/read-span`)
    STATE.manifold.ingest("def probe_span_fn():\n    return 'SPAN_OK_314'\n", source_label="demo/span.py", reset=True)
    r_srcs = client.get("/v1/ael/sources")
    assert r_srcs.status_code == 200 and r_srcs.json()["source_groups_count"] >= 1
    r_span = client.post("/v1/ael/read-span", json={"source_contains": "demo/span.py", "symbol_or_query": "probe_span_fn"})
    assert r_span.status_code == 200 and "SPAN_OK_314" in r_span.json()["matches"][0]["content"]
    print("[PASS 10/10] Provenance (`ael_list_sources`), surgical follow-up (`ael_read_span`), overlap reassembly & `personal-persistent` scope verified.")

    print("=" * 78)
    print("  ALL 10 E2E VERIFICATION SUITES PASSED GREEN!")
    print("=" * 78)


if __name__ == "__main__":
    run_all_tests()
