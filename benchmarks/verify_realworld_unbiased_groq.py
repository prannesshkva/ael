# -*- coding: utf-8 -*-
"""
Zero-Bias, Zero-Padding 3-Split 10.5M Real-Token & Live Groq Verification
=========================================================================
Evaluates the FROZEN `ael_engine` across three strictly separated splits at
>10,500,000 SHA-1-deduplicated unmodified real source-code tokens:
  1. `dev` (`D1-D4`): Original 4 development queries.
  2. `round1_blind` (`H1-H4`): Round-1 held-out split (which exposed the `"In"` regex
     & lowercase entity-slot bugs).
  3. `fresh_blind` (`F1-F4`): Brand-new Round-2 blind split authored from two
     never-before-touched repositories (`deepagent_isom_jepa` and
     `b2c-agentic-audit-platform`) AFTER freezing `ael_engine/*` — zero tuning!
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ael_engine.manifold import estimate_token_count
from ael_engine.proxy import STATE, app

SCRATCH_ROOT = Path(r"C:\Users\prann\.gemini\antigravity\scratch")


DEV_QUERIES: List[Dict[str, Any]] = [
    {
        "id": "D1_Dev_ZeroBacktick_CanarySLA",
        "split": "dev",
        "style": "Natural language (zero backticks, zero class names)",
        "query": (
            "In the cloudops finops agent canary watchdog module, what are the exact default SLA "
            "thresholds for maximum 5xx error rate percent and maximum p99 latency in ms, what exact "
            "error_rate and p99_lat numbers are injected when simulate_failure is active, and what "
            "default original_sku string is restored during automated rollback? Reply concisely with the exact values."
        ),
        "target_files": ["cloudops-finops-agent/canary.py"],
        "fact_patterns": [r"\b0\.50?\b", r"\b150(?:\.0)?\b", r"\b4\.82\b", r"\b412\.5\b", r"db\.r5\.2xlarge"],
    },
    {
        "id": "D2_Dev_ZeroBacktick_RemediationFallback",
        "split": "dev",
        "style": "Natural language (zero backticks, zero class names)",
        "query": (
            "In the cloudops finops agent remediation decision module, when an OSError or MemoryError "
            "triggers the deterministic fallback, what exact blast_score and confidence values are "
            "assigned for POLICY_VIOLATION versus APPROVED, and what minimum blast_score floor is "
            "enforced when an unremediable hazard like drop database is present? Give the exact numbers."
        ),
        "target_files": ["cloudops-finops-agent/decision.py"],
        "fact_patterns": [r"\b4\.25\b", r"\b0\.95\b", r"\b2\.15\b", r"\b0\.88\b", r"\b4\.95\b"],
    },
    {
        "id": "D3_Dev_2Hop_Executable_PyTorch_QUBO",
        "split": "dev",
        "style": "2-Hop cross-module math + live PyTorch execution",
        "query": (
            "Inspect geodesic_rope/core.py and qubo/simulated_annealer.py. First state the exact "
            "default gamma value in QUBOSolver.__init__. Second, write a self-contained Python "
            "code block defining `run_symplectic_qubo_step(key_states, target_k)` (where `key_states` "
            "is a torch tensor of shape `(1, seq_len, num_heads, head_dim)`) that imports only `torch`, "
            "computes symplectic token action using the exact `q_prev * p_curr - p_prev * q_curr` formula "
            "from `compute_symplectic_action`, constructs the QUBO matrix `Q` using `QUBOSolver`'s exact "
            "diagonal and off-diagonal equations on `key_states[0, :, 0, :]`, runs 40 steps of simulated "
            "annealing across 8 chains, and returns `(mask, gamma_default)` where `mask` has shape `(seq_len,)`."
        ),
        "target_files": ["geodesic-rope/geodesic_rope/core.py", "geodesic-rope/qubo/simulated_annealer.py"],
        "fact_patterns": [r"\b5(?:\.0)?\b"],
        "exec_mode": "qubo",
    },
    {
        "id": "D4_Dev_2Hop_CrossRepo_Router_vs_FinOps",
        "split": "dev",
        "style": "2-Hop cross-repository comparison (zero backticks)",
        "query": (
            "Compare two separate modules across the workspace: (1) in the Aurelio semantic decision "
            "router, what strategy name and exact confidence value are returned when a query word "
            "contains an underscore with length > 3, and what confidence threshold triggers the cag "
            "fallback? (2) in cloudops finops evaluate_remediation_plan, what minimum blast_score "
            "and confidence floors are enforced for an unbacked high-risk operation without a verified backup? Reply concisely."
        ),
        "target_files": [
            "Adaptive-RAG-Routing/app/services/semantic_decision_router.py",
            "cloudops-finops-agent/decision.py",
        ],
        "fact_patterns": [r"vlrag", r"\b0\.99\b", r"\b0\.35\b", r"\b3\.85\b", r"\b0\.92\b"],
    },
]

ROUND1_BLIND_QUERIES: List[Dict[str, Any]] = [
    {
        "id": "H1_R1Blind_ZeroBacktick_TopologicalMapMatcher",
        "split": "round1_blind",
        "style": "Natural language (zero backticks, zero class names)",
        "query": (
            "In the ISRO ground vehicle dead reckoning topological road map matching module, what are "
            "the default search radius in meters, heading tolerance in degrees, and default road segment "
            "width in meters, and what exact numeric pull factor and heading alignment factor are applied "
            "to the cross-track vector and heading error inside constrain to road? Reply concisely with the exact numbers."
        ),
        "target_files": ["isro-idr-navigation/src/map_matching.py"],
        "fact_patterns": [r"\b25(?:\.0)?\b", r"\b35(?:\.0)?\b", r"\b7(?:\.0)?\b", r"\b0\.20?\b", r"\b0\.02\b"],
    },
    {
        "id": "H2_R1Blind_ZeroBacktick_SalienceJacobianLens",
        "split": "round1_blind",
        "style": "Natural language (zero backticks, zero class names)",
        "query": (
            "In the salience network and external Jacobian lens over the 11 trainable parameters, what "
            "default temperature and interaction gamma are configured in init, what exact decimal weights "
            "combine learned parameter gating and Jacobian sensitivity to compute per-domain salience for "
            "working memory, and what exact dictionary key name stores top_beautiful_matches in the returned dictionary? Reply concisely."
        ),
        "target_files": ["jacobian_rsa_agentic_framework/core/jacobian_lens.py"],
        "fact_patterns": [r"\b0\.50?\b", r"\b0\.35\b", r"\b0\.65\b", r"salient_beautiful_matches"],
    },
    {
        "id": "H3_R1Blind_2Hop_CrossRepo_ISRO_vs_Jacobian",
        "split": "round1_blind",
        "style": "2-Hop cross-repository comparison (zero backticks)",
        "query": (
            "Compare two unrelated repositories in the workspace: (1) in the ISRO GeoReckon comprehensive "
            "benchmark evaluation runner, what cutoff_hz frequency is passed to KinematicVibrationFilter, "
            "what constant fwd_bias_est float is set when use_alignment is False and use_bias_cal is True, "
            "and what 0.8/0.2 style blending weights update std_pos with gnss_pos in the Standard Aviation EKF? "
            "(2) in the Jacobian salience network, what two exact dictionary keys are added onto each bridge "
            "entry inside scored_matches? Reply concisely."
        ),
        "target_files": [
            "isro-idr-navigation/run_full_benchmarks.py",
            "jacobian_rsa_agentic_framework/core/jacobian_lens.py",
        ],
        "fact_patterns": [
            r"\b3(?:\.0)?\b",
            r"\b0\.08\b",
            r"\b0\.80?\b",
            r"jacobian_co_sensitivity",
            r"salience_beauty_score",
        ],
    },
    {
        "id": "H4_R1Blind_2Hop_CrossRepo_ExactNumericalExec",
        "split": "round1_blind",
        "style": "2-Hop cross-repo exact numerical synthesis (`torch.allclose` verified)",
        "query": (
            "Inspect isro-idr-navigation/src/map_matching.py and jacobian_rsa_agentic_framework/core/jacobian_lens.py. "
            "Write a self-contained Python code block defining `project_and_integrate(pt_xy, seg_p1, seg_p2, weights_11, embeddings_11, sim_matrix)` "
            "(importing only `numpy as np`, `torch`, and `torch.nn.functional as F`) that: "
            "(1) computes the exact orthogonal segment perpendicular distance `perp_dist` using `RoadSegment.project`'s exact formula (including `+ 1e-8` on segment length and clamping along_dist to `[0.0, length]`), and "
            "(2) computes the exact normalized vector `y` using `SalienceJacobianNetwork.combine_with_11_parameters` with its exact default `temperature` and `interaction_gamma` (`use_similarity=True`), returning `(float(perp_dist), y)`. Output only the Python code block."
        ),
        "target_files": [
            "isro-idr-navigation/src/map_matching.py",
            "jacobian_rsa_agentic_framework/core/jacobian_lens.py",
        ],
        "fact_patterns": [r"0\.35"],
        "exec_mode": "isro_jacobian_numerical",
    },
]

FRESH_BLIND_QUERIES: List[Dict[str, Any]] = [
    {
        "id": "F1_FreshBlind_ZeroIdentifier_JevSystemOne",
        "split": "fresh_blind",
        "style": "Pure plain English (starts with 'In the...', zero code identifiers)",
        "query": (
            "In the B2C agentic audit platform Jev System One document pre-filter evaluator, how many "
            "characters of a newly uploaded document sample are sliced at the start, what exact numeric "
            "risk scores are returned when predatory compliance terms are detected versus when they are "
            "absent in the local deterministic evaluator, and what route string is returned by the "
            "conversational query router for dispute or penalty clause questions? Reply concisely with the exact values."
        ),
        "target_files": ["b2c-agentic-audit-platform/backend/app/agents/jev_system_one.py"],
        "fact_patterns": [r"\b2500\b", r"\b82(?:\.0)?\b", r"\b35(?:\.0)?\b", r"deep_clause_audit"],
    },
    {
        "id": "F2_FreshBlind_ZeroIdentifier_TemporalDeltaEngine",
        "split": "fresh_blind",
        "style": "Pure plain English (starts with 'In the...', zero code identifiers)",
        "query": (
            "In the year-over-year contract comparison temporal delta engine, what default dollar cost "
            "estimate is added to financial drift when a brand new risk is introduced in a renewal without "
            "an extractable dollar quote, what default dollar savings amount is subtracted when a prior "
            "risk is resolved, and what exact summary key name stores the rounded total financial drift? "
            "Reply concisely with the exact numbers and key name."
        ),
        "target_files": ["b2c-agentic-audit-platform/backend/app/reporting/delta_engine.py"],
        "fact_patterns": [r"\b300(?:\.0)?\b", r"\b200(?:\.0)?\b", r"quantified_financial_drift"],
    },
    {
        "id": "F3_FreshBlind_2Hop_ZeroBacktick_JEPA_Metacog_Synaptic",
        "split": "fresh_blind",
        "style": "2-Hop plain-English comparison (zero backticks, zero CamelCase/snake_case)",
        "query": (
            "Compare two separate modules in the deepagent JEPA repository: (1) in the metacognitive "
            "ponder gate module for adaptive computation time, what are the default state dimension, "
            "default ponder penalty float, and hidden linear layer width inside the halting network? "
            "(2) in the fast-weight synaptic engine cartridge module, what default state dimension, "
            "low-rank dimension, default imprint strength float, and payload version string are used "
            "when saving a cartridge? Reply concisely with the exact values."
        ),
        "target_files": [
            "deepagent_isom_jepa/core/metacognition.py",
            "deepagent_isom_jepa/engines/synaptic_engine.py",
        ],
        "fact_patterns": [r"\b1024\b", r"\b0\.02\b", r"\b128\b", r"\b256\b", r"\b0\.85\b", r"1\.0-synaptic"],
    },
    {
        "id": "F4_FreshBlind_2Hop_ExactExec_Synaptic_Ponder",
        "split": "fresh_blind",
        "style": "2-Hop cross-module exact numerical PyTorch execution",
        "query": (
            "Inspect deepagent_isom_jepa/core/metacognition.py and deepagent_isom_jepa/engines/synaptic_engine.py. "
            "Write a self-contained Python code block defining `simulate_synaptic_ponder(halting_probs)` "
            "(importing only `torch`) that: "
            "(1) computes the exact Adaptive Computation Time ponder loss scalar `loss` on 1D tensor `halting_probs` "
            "using `MetacognitivePonderGate.compute_ponder_loss` with its exact default `ponder_penalty`, and "
            "(2) creates zero tensors `U` and `V` of shape `(STATE_DIM, RANK)` on CPU using `SynapticEngine`'s exact "
            "default `STATE_DIM` and `RANK`, sets `torch.manual_seed(1234)`, samples `u_delta = torch.randn(STATE_DIM, 1)` "
            "and `v_delta = torch.randn(STATE_DIM, 1)`, writes column `0` using `imprint`'s exact default `strength` "
            "and normalization formula, applies `unlearn`'s exact phase inversion on `U[:, 0:1]`, and returns "
            "`(float(loss), tuple(U.shape), float(torch.norm(U[:, 0])), float(torch.sum(U[:, 0] * V[:, 0])))`. "
            "Output only the Python code block."
        ),
        "target_files": [
            "deepagent_isom_jepa/core/metacognition.py",
            "deepagent_isom_jepa/engines/synaptic_engine.py",
        ],
        "fact_patterns": [r"\b0\.85\b"],
        "exec_mode": "jepa_synaptic_ponder",
    },
]

ALL_QUERIES = DEV_QUERIES + ROUND1_BLIND_QUERIES + FRESH_BLIND_QUERIES


def collect_deduplicated_real_corpus(max_tokens: int) -> List[Tuple[str, str]]:
    seen_sha1 = set()
    local_repos = [
        "geodesic-rope",
        "cloudops-finops-agent",
        "Adaptive-RAG-Routing",
        "isro-idr-navigation",
        "jacobian_rsa_agentic_framework",
        "deepagent_isom_jepa",
        "b2c-agentic-audit-platform",
    ]
    local_docs: List[Tuple[str, str]] = []
    for repo_name in local_repos:
        rdir = SCRATCH_ROOT / repo_name
        if not rdir.exists():
            continue
        for f in sorted(rdir.rglob("*.py")):
            if any(p in f.parts for p in (".venv", "venv", "node_modules", "__pycache__", "llama.cpp")):
                continue
            raw = f.read_bytes()
            if len(raw) < 100:
                continue
            h = hashlib.sha1(raw).digest()
            if h in seen_sha1:
                continue
            seen_sha1.add(h)
            rel = f"{repo_name}/{f.relative_to(rdir).as_posix()}"
            txt = raw.decode("utf-8", errors="ignore")
            local_docs.append((rel, f"# FILE: {rel}\n{txt}\n"))

    local_toks = sum(estimate_token_count(c) for _, c in local_docs)

    stdlib_root = Path(inspect.getfile(os)).parent
    bg_docs: List[Tuple[str, str]] = []
    acc = local_toks
    for f in sorted(stdlib_root.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        try:
            raw = f.read_bytes()
        except OSError:
            continue
        if len(raw) < 400:
            continue
        h = hashlib.sha1(raw).digest()
        if h in seen_sha1:
            continue
        seen_sha1.add(h)
        rel = f.relative_to(stdlib_root).as_posix()
        txt = raw.decode("utf-8", errors="ignore")
        entry = f"# FILE: {rel}\n{txt}\n"
        bg_docs.append((rel, entry))
        acc += estimate_token_count(entry)
        if acc >= max_tokens:
            break

    combined = list(bg_docs)
    if local_docs and combined:
        stride = max(1, (len(combined) * 9) // (10 * max(1, len(local_docs))))
        offset = max(1, len(combined) // 20)
        for idx, ldoc in enumerate(local_docs):
            ins_pos = min(len(combined), offset + idx * stride)
            combined.insert(ins_pos, ldoc)
    else:
        combined.extend(local_docs)
    return combined


def _verify_exact_isro_jacobian_math(fn) -> bool:
    pt = np.array([3.0, 4.0], dtype=np.float64)
    p1 = [0.0, 0.0]
    p2 = [10.0, 0.0]
    vec = np.array([10.0, 0.0])
    length = np.linalg.norm(vec) + 1e-8
    u = vec / length
    along = np.clip(np.dot(pt - np.array(p1), u), 0.0, length)
    true_perp = float(np.linalg.norm(pt - (np.array(p1) + along * u)))

    torch.manual_seed(42)
    w11 = torch.randn(11)
    e11 = torch.randn(11, 16)
    sim = torch.rand(11, 11)
    sim = 0.5 * (sim + sim.t())

    alphas = F.softmax(w11 / 0.5, dim=0)
    eff_w = 0.5 * w11 + 0.5 * (alphas * 11)
    prim = torch.mv(e11.t(), eff_w)
    coup = torch.zeros_like(prim)
    for i in range(11):
        for j in range(i + 1, 11):
            coup = coup + (alphas[i] * alphas[j] * sim[i, j]) * (0.5 * (e11[i] + e11[j]))
    true_y = F.normalize(prim + 0.35 * coup, p=2, dim=-1, eps=1e-8)

    got_perp, got_y = fn(pt, p1, p2, w11, e11, sim)
    return abs(float(got_perp) - true_perp) < 1e-4 and torch.allclose(got_y, true_y, atol=1e-4)


def _verify_exact_synaptic_ponder_math(fn) -> bool:
    probs = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float32)
    hops = torch.arange(1, 4, dtype=torch.float32)
    true_loss = float(0.02 * torch.sum(hops * probs))

    torch.manual_seed(1234)
    u_d = torch.randn(256, 1)
    v_d = torch.randn(256, 1)
    u0 = -1.0 * (0.85 * (u_d / torch.norm(u_d)))
    v0 = 0.85 * (v_d / torch.norm(v_d))
    true_norm = float(torch.norm(u0))
    true_dot = float(torch.sum(u0[:, 0] * v0[:, 0]))

    got_loss, got_shape, got_norm, got_dot = fn(probs)
    return (
        abs(float(got_loss) - true_loss) < 1e-4
        and tuple(got_shape) == (256, 8)
        and abs(float(got_norm) - true_norm) < 1e-4
        and abs(float(got_dot) - true_dot) < 1e-4
    )


def grade_answer(answer_text: str, q_spec: Dict[str, Any]) -> Tuple[int, int, Optional[bool], str]:
    matched = 0
    for pat in q_spec["fact_patterns"]:
        if re.search(pat, answer_text, re.IGNORECASE):
            matched += 1

    exec_mode = q_spec.get("exec_mode")
    if not exec_mode:
        return matched, len(q_spec["fact_patterns"]), None, ""

    code_blocks = re.findall(r"```(?:python)?\s*(.*?)```", answer_text, re.DOTALL)
    candidate_code = "\n\n".join(code_blocks) if code_blocks else answer_text
    ns: Dict[str, Any] = {"torch": torch, "np": np, "F": F}
    try:
        exec(candidate_code, ns, ns)
        if exec_mode == "qubo":
            fn = ns.get("run_symplectic_qubo_step")
            if not callable(fn):
                return matched, len(q_spec["fact_patterns"]), False, "Function run_symplectic_qubo_step missing"
            test_k = torch.randn(1, 12, 4, 16)
            mask, gamma_val = fn(test_k, 4)
            ok = isinstance(mask, torch.Tensor) and tuple(mask.shape) == (12,) and abs(float(gamma_val) - 5.0) < 1e-4
            return matched, len(q_spec["fact_patterns"]), ok, ("" if ok else "Bad output shape/gamma")
        elif exec_mode == "isro_jacobian_numerical":
            fn = ns.get("project_and_integrate")
            if not callable(fn):
                return matched, len(q_spec["fact_patterns"]), False, "Function project_and_integrate missing"
            ok = _verify_exact_isro_jacobian_math(fn)
            return matched, len(q_spec["fact_patterns"]), ok, ("" if ok else "Numerical mismatch")
        elif exec_mode == "jepa_synaptic_ponder":
            fn = ns.get("simulate_synaptic_ponder")
            if not callable(fn):
                return matched, len(q_spec["fact_patterns"]), False, "Function simulate_synaptic_ponder missing"
            ok = _verify_exact_synaptic_ponder_math(fn)
            return matched, len(q_spec["fact_patterns"]), ok, ("" if ok else "Numerical mismatch")
    except Exception as exc:
        return matched, len(q_spec["fact_patterns"]), False, f"{type(exc).__name__}: {exc}"

    return matched, len(q_spec["fact_patterns"]), False, "Unknown exec mode"


def evaluate_model_at_10m(client: TestClient, model_slug: str, actual_tokens: int) -> Dict[str, Any]:
    print("\n" + "=" * 88, flush=True)
    print(f"  LIVE 10.5M-TOKEN EVALUATION ON: {model_slug}", flush=True)
    print("=" * 88, flush=True)

    split_names = ("dev", "round1_blind", "fresh_blind")
    split_counters = {
        s: {"f_hit": 0, "f_tot": 0, "fact_hit": 0, "fact_tot": 0, "exec_ok": 0, "exec_tot": 0}
        for s in split_names
    }
    billed_in_list: List[int] = []
    latencies: List[float] = []
    rows: List[Dict[str, Any]] = []

    for q in ALL_QUERIES:
        sp = q["split"]
        t0 = time.perf_counter()
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": model_slug,
                "messages": [{"role": "user", "content": q["query"]}],
                "temperature": 0.0,
                "max_tokens": 2200,
                "ael_top_k": 3,
            },
        )
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        ret_check = STATE.manifold.retrieve(q["query"], top_k=3)
        ret_files = [h.source_label for h in ret_check.hits]
        f_hits = sum(1 for tf in q["target_files"] if tf in ret_files)
        split_counters[sp]["f_hit"] += f_hits
        split_counters[sp]["f_tot"] += len(q["target_files"])

        if resp.status_code != 200:
            err_msg = resp.text[:220]
            print(f"  [HTTP {resp.status_code}] {q['id']}: {err_msg}", flush=True)
            split_counters[sp]["fact_tot"] += len(q["fact_patterns"])
            if q.get("exec_mode"):
                split_counters[sp]["exec_tot"] += 1
            rows.append(
                {
                    "id": q["id"],
                    "split": sp,
                    "http_status": resp.status_code,
                    "files_retrieved": f"{f_hits}/{len(q['target_files'])}",
                    "retrieved_sources": ret_files,
                    "error": err_msg,
                }
            )
            continue

        body = resp.json()
        ans = body["choices"][0]["message"]["content"]
        in_toks = int(body.get("usage", {}).get("prompt_tokens", 0))
        out_toks = int(body.get("usage", {}).get("completion_tokens", 0))
        billed_in_list.append(in_toks)
        latencies.append(e2e_ms)

        f_match, f_tot, exec_ok, exec_note = grade_answer(ans, q)
        split_counters[sp]["fact_hit"] += f_match
        split_counters[sp]["fact_tot"] += f_tot
        if exec_ok is not None:
            split_counters[sp]["exec_tot"] += 1
            if exec_ok:
                split_counters[sp]["exec_ok"] += 1

        print(
            f"  • [{sp:12s}] {q['id']:48s} | Files: {f_hits}/{len(q['target_files'])} | "
            f"Facts: {f_match}/{f_tot} | Exec: {exec_ok} {exec_note} | "
            f"In/Out: {in_toks:,}/{out_toks:,} | E2E: {e2e_ms:.0f} ms",
            flush=True,
        )

        rows.append(
            {
                "id": q["id"],
                "split": sp,
                "style": q["style"],
                "http_status": 200,
                "files_retrieved": f"{f_hits}/{len(q['target_files'])}",
                "retrieved_sources": ret_files,
                "facts_verified": f"{f_match}/{f_tot}",
                "exec_passed": exec_ok,
                "exec_note": exec_note,
                "groq_billed_prompt_tokens": in_toks,
                "groq_billed_completion_tokens": out_toks,
                "end_to_end_ms": e2e_ms,
            }
        )

    def _summarize_split(c: dict) -> dict:
        return {
            "files_retrieved": f"{c['f_hit']}/{c['f_tot']}",
            "file_recall_percent": round((c["f_hit"] / max(1, c["f_tot"])) * 100.0, 2),
            "facts_verified": f"{c['fact_hit']}/{c['fact_tot']}",
            "fact_accuracy_percent": round((c["fact_hit"] / max(1, c["fact_tot"])) * 100.0, 2),
            "live_code_exec": f"{c['exec_ok']}/{c['exec_tot']}",
        }

    tot_f_hit = sum(split_counters[s]["f_hit"] for s in split_names)
    tot_f_tot = sum(split_counters[s]["f_tot"] for s in split_names)
    tot_fact_hit = sum(split_counters[s]["fact_hit"] for s in split_names)
    tot_fact_tot = sum(split_counters[s]["fact_tot"] for s in split_names)
    tot_ex_ok = sum(split_counters[s]["exec_ok"] for s in split_names)
    tot_ex_tot = sum(split_counters[s]["exec_tot"] for s in split_names)
    avg_in = int(round(sum(billed_in_list) / max(1, len(billed_in_list))))

    return {
        "third_party_model": model_slug,
        "dev_split_summary": _summarize_split(split_counters["dev"]),
        "round1_blind_split_summary": _summarize_split(split_counters["round1_blind"]),
        "fresh_blind_split_summary": _summarize_split(split_counters["fresh_blind"]),
        "overall_12_query_summary": {
            "files_retrieved": f"{tot_f_hit}/{tot_f_tot}",
            "file_recall_percent": round((tot_f_hit / max(1, tot_f_tot)) * 100.0, 2),
            "facts_verified": f"{tot_fact_hit}/{tot_fact_tot}",
            "fact_accuracy_percent": round((tot_fact_hit / max(1, tot_fact_tot)) * 100.0, 2),
            "live_code_exec": f"{tot_ex_ok}/{tot_ex_tot}",
            "avg_groq_billed_prompt_tokens": avg_in,
            "real_token_reduction_percent": round((1.0 - avg_in / float(actual_tokens)) * 100.0, 4),
            "compression_ratio_x": round(actual_tokens / float(max(1, avg_in)), 1),
            "avg_end_to_end_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        },
        "queries": rows,
    }


def main() -> None:
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY environment variable not set.")

    print("=" * 88, flush=True)
    print("  ZERO-BIAS 3-SPLIT (DEV + R1-BLIND + FRESH-BLIND) 10.5M-TOKEN GROQ AUDIT", flush=True)
    print("=" * 88, flush=True)

    docs = collect_deduplicated_real_corpus(10_500_000)

    # Arm A: Direct unaccelerated call to Groq
    raw_snippet = "\n".join(c for _, c in docs[:450])
    with httpx.Client(timeout=30.0) as hc:
        r_raw = hc.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": raw_snippet + "\n\n" + FRESH_BLIND_QUERIES[0]["query"]}],
                "max_tokens": 128,
            },
        )
        arm_a = {"http_status": r_raw.status_code, "error": r_raw.text[:240]}
        print(f"[ARM A] Direct Raw Groq API -> HTTP {r_raw.status_code}", flush=True)

    # Arm B: Blind zero-context memorization control on the 4 Fresh Blind Queries (F1-F4)
    print("\n[ARM B] Blind Zero-Context Memorization Control on Fresh Blind Split (F1-F4)...", flush=True)
    blind_hit = 0
    blind_tot = 0
    with httpx.Client(timeout=45.0) as hc:
        for q in FRESH_BLIND_QUERIES:
            r_b = hc.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "qwen/qwen3.8-27b",
                    "messages": [{"role": "user", "content": q["query"]}],
                    "temperature": 0.0,
                    "max_tokens": 600,
                },
            )
            ans_b = r_b.json()["choices"][0]["message"]["content"] if r_b.status_code == 200 else ""
            fh, ft, ex_b, _ = grade_answer(ans_b, q)
            blind_hit += fh
            blind_tot += ft
            print(f"  • {q['id']:48s}: {fh}/{ft} facts | Exec={ex_b}", flush=True)
    print(f"  -> Fresh Blind Zero-Context Score: {blind_hit}/{blind_tot}", flush=True)

    # Arm C: Index all 10.5M+ unique real tokens into frozen Ael manifold & run live Groq models
    tracemalloc.start()
    ingest_stats = STATE.manifold.ingest_documents(docs, reset=True)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = round(peak_mem / (1024 * 1024), 2)
    actual_tokens = ingest_stats["total_tokens"]
    print(
        f"\n[ARM C] Indexed {actual_tokens:,} unique real tokens ({len(docs):,} files / {ingest_stats['chunks_indexed']:,} chunks) "
        f"in {ingest_stats['ingest_seconds']:.2f}s ({ingest_stats['throughput_tokens_per_sec']:,.0f} tok/s) | Peak Heap: {peak_mb:.2f} MB",
        flush=True,
    )

    client = TestClient(app)
    model_runs = [
        evaluate_model_at_10m(client, "groq/qwen/qwen3.8-27b", actual_tokens),
        evaluate_model_at_10m(client, "groq/openai/gpt-oss-120b", actual_tokens),
    ]

    report = {
        "protocol": "Frozen engine + Dev (D1-D4) + Round1-Blind (H1-H4) + Never-Before-Touched Fresh-Blind (F1-F4) @ 10.5M SHA-1 deduplicated real tokens + Live Groq APIs",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": {
            "unique_files": len(docs),
            "actual_unique_tokens": actual_tokens,
            "chunks_indexed": ingest_stats["chunks_indexed"],
            "ingest_seconds": ingest_stats["ingest_seconds"],
            "throughput_tok_per_sec": ingest_stats["throughput_tokens_per_sec"],
            "peak_heap_mb": peak_mb,
        },
        "arm_a_direct_raw_groq": arm_a,
        "arm_b_fresh_blind_zero_context_control": {
            "facts_hit": blind_hit,
            "facts_total": blind_tot,
            "accuracy_percent": round((blind_hit / max(1, blind_tot)) * 100.0, 2),
        },
        "arm_c_live_10m_evaluations": model_runs,
    }

    out_file = REPO_ROOT / "benchmarks" / "unbiased_realworld_10m_groq_audit.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved complete 3-split audit to:", out_file, flush=True)


if __name__ == "__main__":
    main()
