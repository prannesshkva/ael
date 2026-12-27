# -*- coding: utf-8 -*-
"""
Unbiased, Unpadded Phase-B In-Model Neural KV Benchmark (`ISOMR2KVMemory`)
==========================================================================
Strict Scientific Integrity Rules:
  1. ZERO code files and ZERO synthetic filler loops: background stream is 100% real,
     non-duplicated encyclopedic English prose fetched live from Wikipedia across
     history, neuroscience, physics, medicine, astronomy, and economics.
  2. Engine (`ael_engine/neural_kv.py`) is SHA-256 fingerprinted BEFORE running.
  3. Strict Equal Active GPU KV Budget (512 tokens max on GPU) across all bounded arms:
       - SlidingWindow KV      :   0 sinks +   0 paged + 512 local = 512 active GPU tokens
       - StreamingLLM (Sinks)  :  16 sinks +   0 paged + 496 local = 512 active GPU tokens
       - Ael ISOM-R2 Neural KV :  16 sinks + 256 paged (4x64) + 240 local = 512 active GPU tokens
       - Full DynamicCache     : O(N) unbounded GPU KV (oracle accuracy & VRAM scaling baseline)
  4. Multi-Model Universality Proof:
       - `Qwen/Qwen2.5-1.5B-Instruct` (28-layer GQA 12Q/2KV + RoPE, FP16 on 4GB RTX 3050 GPU)
       - `gpt2` (12-layer MHA + Learned Absolute `wpe` with hard 1,024-token architectural wall,
         tested at >3,000 real prose tokens — 3x past where native GPT-2 crashes!)
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import httpx
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ael_engine.neural_kv import UniversalISOMR2Streamer


WIKI_TOPICS = [
    "Library_of_Alexandria",
    "Hippocampus",
    "General_relativity",
    "Bretton_Woods_system",
    "Roman_aqueduct",
    "Penicillin",
    "Telescope",
    "Plate_tectonics",
    "Voyager_1",
    "Maritime_law",
    "Antibiotic",
    "Photosynthesis",
    "Steam_engine",
    "Printing_press",
]


def _fetch_real_noncode_wikipedia_prose() -> Tuple[List[Tuple[str, str]], int]:
    """Fetches real plain-text encyclopedic prose articles over IPv4 with paragraph SHA-256 deduplication."""
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    headers = {"User-Agent": "Ael-ISOM-R2-Research-Eval/2.3 (https://github.com/prannesshkva/ael)"}
    articles: List[Tuple[str, str]] = []
    seen_paras = set()
    unique_para_count = 0

    with httpx.Client(transport=transport, timeout=20.0, follow_redirects=True, headers=headers) as client:
        for title in WIKI_TOPICS:
            url = (
                "https://en.wikipedia.org/w/api.php"
                f"?action=query&prop=extracts&explaintext=1&format=json&titles={title}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for _, pdata in pages.items():
                extract = str(pdata.get("extract") or "").strip()
                clean_paras = []
                for para in extract.splitlines():
                    p = para.strip()
                    if len(p) < 80 or p.startswith("=="):
                        continue
                    digest = hashlib.sha256(p.encode("utf-8")).hexdigest()
                    if digest in seen_paras:
                        continue
                    seen_paras.add(digest)
                    clean_paras.append(p)
                    unique_para_count += 1
                if clean_paras:
                    articles.append((title, "\n\n".join(clean_paras)))

    if len(articles) < 5:
        raise RuntimeError(f"Expected >=5 real Wikipedia prose articles, got {len(articles)}")
    return articles, unique_para_count


def _build_interleaved_episodic_stream(articles: List[Tuple[str, str]]) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Interleaves 6 realistic non-code human episodic records at measured depths across real
    encyclopedic prose (testing semantic paraphrase, temporal superseding revision, multi-fact
    numeric recall, and local-window control).
    """
    episodes = [
        {
            "insert_after_article": 0,
            "text": (
                "\n\n[Personal Relocation Record - October]: Dr. Clara Lindqvist relocated her pediatric "
                "cardiology clinic to Geneva and set initial patient consultation charges at 260 Swiss francs.\n\n"
            ),
        },
        {
            "insert_after_article": 1,
            "text": (
                "\n\n[Music Conservatory Endowment Memo]: Professor Henrik Solberg donated his antique "
                "Stradivarius cello to the conservatory in Vienna with an annual restoration stipend of 19,500 euros.\n\n"
            ),
        },
        {
            "insert_after_article": 2,
            "text": (
                "\n\n[Travel Itinerary Draft - Morning]: Passenger confirmed on flight Iberia IB-3174 "
                "departing Madrid Terminal 4S from Gate H22.\n\n"
            ),
        },
        {
            "insert_after_article": 3,
            "text": (
                "\n\n[Facilities Lease Addendum 7B]: Meridian BioLabs agreed to a monthly cold-storage rent "
                "of $14,800 with a 75-day termination notice period and a backup generator SLA of 18 seconds.\n\n"
            ),
        },
        {
            "insert_after_article": 4,
            "text": (
                "\n\n[Pediatric Ward Protocol v1]: Ward 4B evening infusion rate set at 35 milliliters "
                "per hour using pump channel A2.\n\n"
            ),
        },
        {
            "insert_after_article": 5,
            "text": (
                "\n\n[Subsea Fiber Route R-12 Preliminary Draft]: Optical repeater spacing scheduled at 68 kilometers "
                "with coastal landing station assigned to Lisbon.\n\n"
            ),
        },
        {
            "insert_after_article": 6,
            "text": (
                "\n\n[Geothermal Borehole Telemetry Note]: Deep basalt test well G-41 stabilized bottom-hole "
                "fluid pressure at 312 bar with a silica scaling inhibitor dose of 8.5 parts per million.\n\n"
            ),
        },
        {
            "insert_after_article": 7,
            "text": (
                "\n\n[Clinical Trial Cohort C-19 Summary]: Administering 45 mg of magnesium glycinate "
                "reduced nocturnal migraine frequency by 62 percent across a 16-week observation period.\n\n"
            ),
        },
        {
            "insert_after_article": 8,
            "text": (
                "\n\n[Travel Itinerary Update - Final Superseding Booking]: Previous Madrid IB-3174 booking "
                "was cancelled; passenger is now rebooked onto flight Swiss LX-2027 departing from Gate E19.\n\n"
            ),
        },
        {
            "insert_after_article": 9,
            "text": (
                "\n\n[Pediatric Ward Protocol v2 - Supersedes v1]: Ward 4B evening infusion rate reduced "
                "to 22 milliliters per hour and switched to pump channel C9.\n\n"
            ),
        },
        {
            "insert_after_article": 10,
            "text": (
                "\n\n[Botanical Glasshouse Frost Protection Note]: The rare citrus arboretum activates its "
                "overhead canopy thermal water spray at minus 2.4 Celsius delivering 14 liters per minute.\n\n"
            ),
        },
        {
            "insert_after_article": 11,
            "text": (
                "\n\n[Subsea Fiber Route R-12 Final Engineering Revision - Supersedes Draft]: Lisbon landing "
                "cancelled; optical repeater spacing tightened to 54 kilometers terminating at Bilbao.\n\n"
            ),
        },
        {
            "insert_after_article": 12,
            "text": (
                "\n\n[Museum Conservation Log]: Catalog artifact V-883, a sixteenth-century bronze astrolabe "
                "from Seville, requires storage humidity at 38 percent and temperature at 19 Celsius.\n\n"
            ),
        },
    ]

    by_idx = {ep["insert_after_article"]: ep["text"] for ep in episodes}
    stream_parts: List[str] = []
    for idx, (title, body) in enumerate(articles):
        # Cap each real article to ~3,600 chars so 14 distinct articles span ~10,800 tokens (>21x the 512 GPU cap)
        trimmed = body[:3600]
        last_dot = trimmed.rfind(".")
        if last_dot > 2000:
            trimmed = trimmed[: last_dot + 1]
        stream_parts.append(f"Document Section — {title.replace('_', ' ')}:\n{trimmed}")
        if idx in by_idx:
            stream_parts.append(by_idx[idx])

    # Local-window control fact placed right at the very end (<150 tokens from end)
    stream_parts.append(
        "\n\n[ Evening Dispatch Note ]: Emergency courier package K-509 was signed for at Dock 7 by Sofia Patel.\n"
    )

    full_stream = "\n\n".join(stream_parts)

    eval_queries = [
        {
            "id": "E1_semantic_paraphrase",
            "type": "Non-Code Semantic Paraphrase (~10% depth)",
            "question": "In which city does Dr. Clara Lindqvist treat children with heart conditions, and what is the fee for a first visit?",
            "expected_any_groups": [["geneva"], ["260"]],
            "forbidden": [],
        },
        {
            "id": "E2_temporal_superseding_revision",
            "type": "Temporal Superseding Revision (25% draft vs 65% update)",
            "question": "After the travel itinerary update and rebooking, which flight number and departure gate is the passenger taking now?",
            "expected_any_groups": [["lx-2027", "lx2027"], ["e19"]],
            "forbidden": ["h22"],
        },
        {
            "id": "E3_contract_multifact",
            "type": "Multi-Fact Legal/Financial Clause (~40% depth)",
            "question": "Under Lease Addendum 7B for Meridian BioLabs, what is the monthly rent, termination notice period, and backup generator SLA?",
            "expected_any_groups": [["14,800", "14800"], ["75"], ["18"]],
            "forbidden": [],
        },
        {
            "id": "E4_clinical_paraphrase",
            "type": "Clinical Paraphrase (`nighttime`/`drop` vs `nocturnal`/`reduced`, ~55% depth)",
            "question": "In Clinical Trial Cohort C-19, how many mg of magnesium glycinate were given and by what percentage did nighttime migraines drop?",
            "expected_any_groups": [["45"], ["62"]],
            "forbidden": [],
        },
        {
            "id": "E5_conservation_numbers",
            "type": "Scientific Conservation Specs (~80% depth)",
            "question": "For bronze astrolabe artifact V-883, what exact storage humidity percentage and Celsius temperature are required?",
            "expected_any_groups": [["38"], ["19"]],
            "forbidden": [],
        },
        {
            "id": "E6_recent_local_control",
            "type": "Local-Window Sanity Control (~99% depth, inside last 150 tokens)",
            "question": "At which dock and by whom was courier package K-509 signed for?",
            "expected_any_groups": [["dock 7", "7"], ["sofia"]],
            "forbidden": [],
        },
        {
            "id": "H1_heldout_blind_paraphrase",
            "type": "Fresh Blind Semantic Paraphrase (`string instrument`/`upkeep grant` vs `Stradivarius cello`/`restoration stipend`)",
            "question": "To which European city's conservatory did Professor Henrik Solberg gift his antique string instrument, and how large is the yearly upkeep grant?",
            "expected_any_groups": [["vienna"], ["19,500", "19500"]],
            "forbidden": [],
        },
        {
            "id": "H2_heldout_blind_revision",
            "type": "Fresh Blind Temporal Superseding Revision (Ward 4B v1 vs v2)",
            "question": "Under the latest Ward 4B evening protocol update, what is the active infusion rate in milliliters per hour and which pump channel is used?",
            "expected_any_groups": [["22"], ["c9"]],
            "forbidden": ["a2"],
        },
        {
            "id": "H3_post_freeze_blind_paraphrase",
            "type": "Post-Freeze Blind Paraphrase (`indoor fruit trees`/`freezing misting trigger` vs `citrus arboretum`/`canopy thermal water spray`)",
            "question": "In the botanical glasshouse, at what sub-zero temperature in Celsius do the indoor fruit trees trigger their freezing misting system, and at what flow rate in liters per minute?",
            "expected_any_groups": [["2.4"], ["14"]],
            "forbidden": [],
        },
        {
            "id": "H4_post_freeze_blind_revision",
            "type": "Post-Freeze Blind Superseding Revision (Subsea Route R-12 Draft vs Final Revision)",
            "question": "Following the final engineering revision for Subsea Fiber Route R-12, what is the active repeater spacing in kilometers and which coastal city is the landing station?",
            "expected_any_groups": [["54"], ["bilbao"]],
            "forbidden": ["68"],
        },
        {
            "id": "H5_final_post_fix_blind_paraphrase",
            "type": "Final Post-Fix Blind Paraphrase (`volcanic rock drilling well`/`mineral clogging additive` vs `basalt test well`/`silica scaling inhibitor`)",
            "question": "At geothermal volcanic rock drilling well G-41, what stabilized pressure in bar was recorded and what concentration in parts per million of the mineral clogging additive was used?",
            "expected_any_groups": [["312"], ["8.5"]],
            "forbidden": [],
        },
    ]
    return full_stream, eval_queries


def _dynamic_cache_gpu_bytes(cache: DynamicCache) -> int:
    total = 0
    for k_t, v_t in zip(cache.key_cache, cache.value_cache):
        if k_t is not None and k_t.is_cuda:
            total += k_t.numel() * k_t.element_size()
        if v_t is not None and v_t.is_cuda:
            total += v_t.numel() * v_t.element_size()
    return total


def _score_answer(ans: str, expected_groups: List[List[str]], forbidden: List[str]) -> Tuple[int, int, bool]:
    low = ans.lower()
    hits = sum(1 for grp in expected_groups if any(alias in low for alias in grp))
    has_forbidden = any(f in low for f in forbidden)
    passed = (hits == len(expected_groups)) and (not has_forbidden)
    return hits, len(expected_groups), passed


@torch.no_grad()
def _run_full_dynamic_cache_oracle(
    model: torch.nn.Module,
    tokenizer: Any,
    stream_ids: torch.LongTensor,
    queries: List[Dict[str, Any]],
    chunk_size: int = 256,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    cache = DynamicCache()
    total_len = int(stream_ids.shape[1])
    nll_sum = 0.0
    nll_cnt = 0
    prev_last: torch.Tensor | None = None

    t0 = time.perf_counter()
    for pos in range(0, total_len, chunk_size):
        chunk = stream_ids[:, pos : min(total_len, pos + chunk_size)]
        c_len = int(chunk.shape[1])
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
        logits = out.logits
        if prev_last is not None:
            nll_sum += float(F.cross_entropy(prev_last.float(), chunk[:, 0], reduction="sum").item())
            nll_cnt += 1
        if c_len > 1:
            sl = logits[:, :-1, :].contiguous().float()
            sb = chunk[:, 1:].contiguous()
            nll_sum += float(F.cross_entropy(sl.view(-1, sl.shape[-1]), sb.view(-1), reduction="sum").item())
            nll_cnt += c_len - 1
        prev_last = logits[:, -1, :].detach()

    ingest_sec = round(time.perf_counter() - t0, 3)
    kv_mb = round(_dynamic_cache_gpu_bytes(cache) / 1048576.0, 3)
    ppl = round(math.exp(nll_sum / max(1, nll_cnt)), 3)

    # Snapshot full KV lengths so each query runs cleanly from the exact end of stream
    base_len = cache.get_seq_length()
    q_results = []
    facts_hit = 0
    facts_tot = 0
    q_passed = 0

    for q in queries:
        prompt = f"\n\nQuestion: {q['question']}\nConcise factual answer:"
        q_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        t_q = time.perf_counter()
        cur = q_ids
        gen_toks: List[int] = []
        for _ in range(52):
            out = model(input_ids=cur, past_key_values=cache, use_cache=True)
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            gen_toks.append(nxt)
            if nxt == tokenizer.eos_token_id:
                break
            cur = torch.tensor([[nxt]], device=device, dtype=torch.long)
        # Crop DynamicCache back to `base_len` for next independent query
        cache.crop(base_len)
        ans_txt = tokenizer.decode(gen_toks, skip_special_tokens=True).strip().splitlines()[0] if gen_toks else ""
        h, tot, ok = _score_answer(ans_txt, q["expected_any_groups"], q["forbidden"])
        facts_hit += h
        facts_tot += tot
        q_passed += int(ok)
        q_results.append(
            {
                "id": q["id"],
                "passed": ok,
                "facts": f"{h}/{tot}",
                "latency_ms": round((time.perf_counter() - t_q) * 1000.0, 1),
                "answer": ans_txt[:160],
            }
        )

    del cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "active_gpu_tokens": base_len,
        "active_gpu_kv_mb": kv_mb,
        "stream_perplexity": ppl,
        "ingest_seconds": ingest_sec,
        "queries_passed": f"{q_passed}/{len(queries)}",
        "exact_facts_recalled": f"{facts_hit}/{facts_tot} ({round(100.0 * facts_hit / max(1, facts_tot), 1)}%)",
        "details": q_results,
    }


@torch.no_grad()
def _run_bounded_arm(
    model: torch.nn.Module,
    tokenizer: Any,
    stream_ids: torch.LongTensor,
    queries: List[Dict[str, Any]],
    sink_tokens: int,
    page_tokens: int,
    local_window_tokens: int,
    top_k_pages: int,
    enable_paging: bool,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    streamer = UniversalISOMR2Streamer(
        model,
        sink_tokens=sink_tokens,
        page_tokens=page_tokens,
        local_window_tokens=local_window_tokens,
        top_k_pages=top_k_pages,
        enable_landmark_paging=enable_paging,
    )
    t0 = time.perf_counter()
    st = streamer.ingest_stream(stream_ids, chunk_size=chunk_size, compute_nll=True)
    ingest_sec = round(time.perf_counter() - t0, 3)

    q_results = []
    facts_hit = 0
    facts_tot = 0
    q_passed = 0
    peak_decode_gpu_tokens = st["active_gpu_tokens"]
    peak_decode_gpu_mb = st["active_gpu_kv_mb"]

    for q in queries:
        prompt = f"\n\nQuestion: {q['question']}\nConcise factual answer:"
        q_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        t_q = time.perf_counter()
        gen_t, tel = streamer.generate_with_memory(q_ids, max_new_tokens=52, eos_token_id=tokenizer.eos_token_id)
        peak_decode_gpu_tokens = max(peak_decode_gpu_tokens, tel["active_gpu_tokens_during_decode"])
        peak_decode_gpu_mb = max(peak_decode_gpu_mb, tel["active_gpu_kv_mb"])
        ans_txt = (
            tokenizer.decode(gen_t[0].tolist(), skip_special_tokens=True).strip().splitlines()[0]
            if gen_t.shape[1] > 0
            else ""
        )
        h, tot, ok = _score_answer(ans_txt, q["expected_any_groups"], q["forbidden"])
        facts_hit += h
        facts_tot += tot
        q_passed += int(ok)
        q_results.append(
            {
                "id": q["id"],
                "passed": ok,
                "facts": f"{h}/{tot}",
                "paged_landmarks": tel["paged_landmark_ids"],
                "latency_ms": round((time.perf_counter() - t_q) * 1000.0, 1),
                "answer": ans_txt[:160],
            }
        )

    del streamer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "max_gpu_kv_budget_tokens": sink_tokens + (top_k_pages * page_tokens if enable_paging else 0) + local_window_tokens,
        "peak_active_gpu_tokens": peak_decode_gpu_tokens,
        "active_gpu_kv_mb": peak_decode_gpu_mb,
        "cpu_offload_landmark_mb": st["cpu_landmark_mb"],
        "stream_perplexity": st["perplexity"],
        "cayley_orthogonality_error": st["cayley_orthogonality_error"],
        "ingest_seconds": ingest_sec,
        "queries_passed": f"{q_passed}/{len(queries)}",
        "exact_facts_recalled": f"{facts_hit}/{facts_tot} ({round(100.0 * facts_hit / max(1, facts_tot), 1)}%)",
        "details": q_results,
    }


def main() -> None:
    engine_fp = hashlib.sha256((REPO_ROOT / "ael_engine" / "neural_kv.py").read_bytes()).hexdigest()[:16]
    articles, unique_paras = _fetch_real_noncode_wikipedia_prose()
    full_stream_text, eval_queries = _build_interleaved_episodic_stream(articles)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    # =========================================================================
    # PART 1: Universal Architecture Test on Legacy `gpt2` (>3x past 1,024 wall)
    # (Run native crash check on CPU first because a CUDA device-side assert in
    #  native `gpt2.wpe` permanently poisons the CUDA context for the whole process!)
    # =========================================================================
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    gpt2_mod_cpu = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).eval()
    gpt2_ids_cpu = gpt2_tok(full_stream_text, return_tensors="pt").input_ids[:, :3200]

    native_gpt2_crashed = False
    native_gpt2_err = ""
    try:
        with torch.no_grad():
            gpt2_mod_cpu(gpt2_ids_cpu)
    except Exception as exc:
        native_gpt2_crashed = True
        native_gpt2_err = f"{type(exc).__name__}: {str(exc)[:120]}"

    gpt2_mod = gpt2_mod_cpu.to(device)
    gpt2_ids = gpt2_ids_cpu.to(device)

    gpt2_isom = UniversalISOMR2Streamer(
        gpt2_mod, sink_tokens=16, page_tokens=64, local_window_tokens=240, top_k_pages=4, enable_landmark_paging=True
    )
    gpt2_st = gpt2_isom.ingest_stream(gpt2_ids, chunk_size=128, compute_nll=True)
    del gpt2_mod, gpt2_isom
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: 4-Way Head-to-Head Equal-Budget Comparison on `Qwen2.5-1.5B-Instruct`
    # =========================================================================
    qwen_id = "Qwen/Qwen2.5-1.5B-Instruct"
    qwen_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    qwen_mod = AutoModelForCausalLM.from_pretrained(
        qwen_id,
        torch_dtype=(torch.float16 if device.type == "cuda" else torch.float32),
        local_files_only=True,
    ).to(device).eval()

    stream_ids = qwen_tok(full_stream_text, return_tensors="pt").input_ids.to(device)
    total_qwen_tokens = int(stream_ids.shape[1])

    # Arm 1: SlidingWindow KV (512 GPU tokens: 0 sinks, 512 local, no paging)
    arm_sliding = _run_bounded_arm(
        qwen_mod, qwen_tok, stream_ids, eval_queries,
        sink_tokens=0, page_tokens=64, local_window_tokens=512, top_k_pages=0, enable_paging=False,
    )

    # Arm 2: StreamingLLM / Attention-Sink KV (512 GPU tokens: 16 sinks, 496 local, no paging)
    arm_streaming_llm = _run_bounded_arm(
        qwen_mod, qwen_tok, stream_ids, eval_queries,
        sink_tokens=16, page_tokens=64, local_window_tokens=496, top_k_pages=0, enable_paging=False,
    )

    # Arm 3: Ael ISOM-R2 In-Model Neural KV (512 GPU tokens: 16 sinks + 4x64=256 paged + 240 local)
    arm_isom_r2 = _run_bounded_arm(
        qwen_mod, qwen_tok, stream_ids, eval_queries,
        sink_tokens=16, page_tokens=64, local_window_tokens=240, top_k_pages=4, enable_paging=True,
    )

    # Arm 4: Full DynamicCache O(N) KV Oracle
    arm_full_kv = _run_full_dynamic_cache_oracle(qwen_mod, qwen_tok, stream_ids, eval_queries)

    report = {
        "neural_kv_sha256_frozen_pre_eval": engine_fp,
        "hardware": {"device": str(device), "gpu": gpu_name},
        "corpus_integrity": {
            "synthetic_padding_used": False,
            "code_files_used": False,
            "real_wikipedia_articles": [t for t, _ in articles],
            "sha256_deduplicated_paragraphs": unique_paras,
            "qwen_stream_tokens": total_qwen_tokens,
            "equal_bounded_gpu_kv_budget_tokens": 512,
        },
        "part1_universal_architecture_gpt2_wall_test": {
            "model": "gpt2 (124M, MHA + learned wpe, hard 1,024-token limit)",
            "tokens_tested": int(gpt2_ids.shape[1]),
            "native_gpt2_crashed_past_1024": native_gpt2_crashed,
            "native_gpt2_error": native_gpt2_err,
            "ael_isom_r2_gpt2_result": gpt2_st,
        },
        "part2_qwen25_15b_head_to_head_512_gpu_budget": {
            "1_sliding_window_512": arm_sliding,
            "2_streaming_llm_sinks_512": arm_streaming_llm,
            "3_ael_isom_r2_neural_kv_512": arm_isom_r2,
            "4_full_dynamic_cache_unbounded_oracle": arm_full_kv,
        },
    }

    out_file = REPO_ROOT / "benchmarks" / "phase_b_neural_kv_unbiased_audit.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
