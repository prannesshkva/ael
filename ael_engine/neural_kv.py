# -*- coding: utf-8 -*-
"""
Ael Phase B — Universal In-Model PyTorch KV-Cache Memory Architecture (`ISOMR2KVMemory`)
========================================================================================
Model-agnostic, bounded-VRAM episodic & working memory architecture that plugs directly
into ANY HuggingFace `PreTrainedModel` (`Qwen`, `Llama`, `Mistral`, `Gemma`, `Phi`,
`DeepSeek`, `SmolLM`, `GPT-2`, `OPT`, `GPT-NeoX`, etc.) with zero weight modifications:

1. Three-Zone Bounded Active GPU KV Layout (O(1) Active VRAM):
     L_active <= sink_tokens + (top_k_pages * page_tokens) + local_window_tokens
   - Zone 1 (Attention Sinks): Retains initial `sink_tokens` so softmax denominators
     never collapse across arbitrarily long streams (Xiao et al., 2024).
   - Zone 2 (Paged ISOM-R2 Landmark Blocks): Dynamically pages up to `top_k_pages`
     verbatim historical KV blocks from CPU/host memory into active GPU attention
     using the model's own deep Query-Key inner-product subspace + differentiable
     SO(d) Cayley Lie-manifold phase transport.
   - Zone 3 (Contiguous Local Sliding Window): Exact recent `local_window_tokens` on GPU.

2. Universal Positional Compatibility (RoPE & Learned Absolute Positions):
   - Un-rotates post-RoPE keys via exact 2D inverse rotation R(-theta * p) upon caching,
     storing canonical pre-RoPE Key states in the Landmark Page Bank.
   - Within a RoPE model's safe positional horizon, preserves true relative distances;
     beyond `max_position_embeddings` (or on hard-capped absolute-position models like
     GPT-2 with `n_positions=1024`), dynamically assigns contiguous bounded positions
     so ANY model can stream arbitrarily far past its native context wall without crashing.

3. Differentiable SO(d) Cayley Lie-Manifold Router (`DifferentiableCayleyManifold`):
   - Learnable skew-symmetric generator A = M - M^T in so(d) mapped to SO(d) via
     `torch.linalg.solve(I - 0.5*A, I + 0.5*A)` (exact orthogonal isometry + autograd).
   - Multi-subblock Max-Sim deep Q-K routing prevents stopword dilution inside pages
     and resolves zero-keyword-overlap semantic paraphrases natively in hidden space.

4. Strict Causal Integrity:
   - Eviction and landmark paging occur strictly at chunk boundaries *before*
     `model(...)` constructs its 4D causal attention mask, guaranteeing zero causal
     future-token leakage (`max |logit(t | x_{>t}) - logit(t | x'_{>t})| == 0`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.cache_utils import Cache
except ImportError:  # pragma: no cover
    Cache = object  # type: ignore[misc,assignment]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_forward(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies standard HuggingFace rotary position embedding R(+theta * p) to `[B, H, L, D]`."""
    orig_dtype = x.dtype
    xf = x.float()
    cf = cos.float()
    sf = sin.float()
    if cf.dim() == 3:
        cf = cf.unsqueeze(1)
        sf = sf.unsqueeze(1)
    out = (xf * cf) + (_rotate_half(xf) * sf)
    return out.to(orig_dtype)


def apply_rope_inverse(x_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Exact algebraic 2x2 inverse of HuggingFace `apply_rotary_pos_emb` (handles standard RoPE,
    partial RoPE like Phi/GPT-NeoX, and non-duplicated channel angles):
      y1 = x1 * c1 - x2 * s1
      y2 = x2 * c2 + x1 * s2
      => det = c1 * c2 + s1 * s2
      => x1 = (y1 * c2 + y2 * s1) / det,  x2 = (y2 * c1 - y1 * s2) / det
    """
    orig_dtype = x_rot.dtype
    xf = x_rot.float()
    cf = cos.float()
    sf = sin.float()
    if cf.dim() == 3:
        cf = cf.unsqueeze(1)
        sf = sf.unsqueeze(1)
    half = xf.shape[-1] // 2
    y1, y2 = xf[..., :half], xf[..., half:]
    c1, c2 = cf[..., :half], cf[..., half:]
    s1, s2 = sf[..., :half], sf[..., half:]
    det = (c1 * c2 + s1 * s2).clamp_min(1e-8)
    x1 = (y1 * c2 + y2 * s1) / det
    x2 = (y2 * c1 - y1 * s2) / det
    return torch.cat((x1, x2), dim=-1).to(orig_dtype)


class DifferentiableCayleyManifold(nn.Module):
    """
    Differentiable PyTorch SO(d) Lie-Group Cayley Transport & Sub-Harmonic Phase Encoder.
    Supports both zero-shot isometric inference and end-to-end `loss.backward()` fine-tuning.
    """

    def __init__(
        self,
        input_dim: int,
        manifold_dim: int = 32,
        max_context_tokens: int = 10_485_760,
        step_scale: float = 0.05,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        if manifold_dim < 4 or manifold_dim % 2 != 0:
            raise ValueError("`manifold_dim` must be an even integer >= 4.")
        self.input_dim = input_dim
        self.manifold_dim = manifold_dim
        self.max_context_tokens = max_context_tokens

        gen = torch.Generator()
        gen.manual_seed(seed)

        # Orthogonal projection from flattened deep K/V head feature space -> R^{manifold_dim}
        raw_proj = torch.randn(input_dim, manifold_dim, generator=gen)
        q_mat, _ = torch.linalg.qr(raw_proj if input_dim >= manifold_dim else raw_proj.T)
        proj_init = q_mat[:, :manifold_dim] if input_dim >= manifold_dim else q_mat[:input_dim, :]
        self.proj = nn.Parameter(proj_init.contiguous(), requires_grad=True)

        raw_m = torch.randn(manifold_dim, manifold_dim, generator=gen) * (step_scale / math.sqrt(manifold_dim))
        self.skew_param = nn.Parameter(raw_m, requires_grad=True)

        omega_min = (2.0 * math.pi) / float(max_context_tokens)
        omega_max = math.pi / 4.0
        ratios = torch.linspace(0.0, 1.0, manifold_dim // 2, dtype=torch.float32)
        freqs = omega_min * ((omega_max / omega_min) ** ratios)
        self.register_buffer("frequencies", freqs)

    def cayley_operator(self) -> torch.Tensor:
        skew_a = self.skew_param - self.skew_param.transpose(0, 1)
        eye = torch.eye(self.manifold_dim, device=skew_a.device, dtype=torch.float64)
        a64 = skew_a.to(torch.float64)
        w64 = torch.linalg.solve(eye - 0.5 * a64, eye + 0.5 * a64)
        return w64.to(self.skew_param.dtype)

    def orthogonality_error(self) -> float:
        with torch.no_grad():
            skew_a = (self.skew_param - self.skew_param.transpose(0, 1)).to(torch.float64)
            eye = torch.eye(self.manifold_dim, device=skew_a.device, dtype=torch.float64)
            w64 = torch.linalg.solve(eye - 0.5 * skew_a, eye + 0.5 * skew_a)
            return float(torch.linalg.norm(w64.T @ w64 - eye, ord="fro").item())

    def forward(self, feat: torch.Tensor, token_offset: float) -> torch.Tensor:
        """Projects `[..., input_dim]` onto SO(d) with sub-harmonic phase at `token_offset`."""
        x = feat.float() @ self.proj.float()
        x = F.normalize(x, p=2, dim=-1, eps=1e-8)

        angles = self.frequencies.to(x.device) * float(token_offset)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)

        even = x[..., 0::2]
        odd = x[..., 1::2]
        rot = torch.empty_like(x)
        rot[..., 0::2] = even * cos_a - odd * sin_a
        rot[..., 1::2] = even * sin_a + odd * cos_a

        w = self.cayley_operator().float().to(x.device)
        return rot @ w.T


@dataclass
class LandmarkKVPage:
    """Offloaded verbatim KV block stored in CPU RAM with compact deep Q-K & SO(d) descriptors."""

    page_id: int
    start_pos: int
    end_pos: int
    num_tokens: int
    sha256_digest: str
    # Per-layer (key_unrotated_cpu, value_cpu), each `[B, H_kv, page_len, D_h]`
    layer_kv_cpu: List[Tuple[torch.Tensor, torch.Tensor]]
    # Routing prototypes: dict[layer_idx -> `[R_sub, H_kv, D_h]` float32 un-rotated keys]
    routing_key_protos: Dict[int, torch.Tensor]
    # Value semantic signature `[D_sig]` float32 normalized (detects topic revisions / superseding pages)
    value_topic_vec: torch.Tensor
    # SO(d) Lie-manifold descriptor `[manifold_dim]` float32
    manifold_vec: torch.Tensor
    token_ids_cpu: Optional[torch.LongTensor] = None
    superseded_by: Optional[int] = None


class ISOMR2KVMemory(Cache):
    """
    Universal HuggingFace `Cache`-compatible In-Model Bounded KV Memory.
    Works seamlessly across GQA/MHA, RoPE, and Absolute-Position Transformers.
    """

    is_sliding = False

    def __init__(
        self,
        num_layers: int,
        sink_tokens: int = 16,
        page_tokens: int = 64,
        local_window_tokens: int = 240,
        top_k_pages: int = 4,
        sub_protos_per_page: int = 8,
        manifold_dim: int = 32,
        max_position_embeddings: Optional[int] = None,
        uses_rope: bool = True,
        rotary_emb_module: Optional[nn.Module] = None,
        num_q_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        head_dim: int = 64,
        revision_topic_threshold: float = 0.86,
        enable_landmark_paging: bool = True,
    ) -> None:
        if Cache is not object:
            super().__init__()
        self.num_layers = num_layers
        self.sink_tokens = max(0, sink_tokens)
        self.page_tokens = max(8, page_tokens)
        self.local_window_tokens = max(self.page_tokens, local_window_tokens)
        self.top_k_pages = max(0, top_k_pages) if enable_landmark_paging else 0
        self.sub_protos_per_page = max(1, sub_protos_per_page)
        self.max_position_embeddings = max_position_embeddings
        self.uses_rope = uses_rope
        self.rotary_emb_module = rotary_emb_module
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.revision_topic_threshold = revision_topic_threshold
        self.enable_landmark_paging = enable_landmark_paging

        # Select 3 deep semantic routing layers (50%, 75%, and penultimate layer)
        l_mid = max(0, num_layers // 2)
        l_3q = max(0, (3 * num_layers) // 4)
        l_top = max(0, num_layers - 2)
        self.routing_layers: Tuple[int, ...] = tuple(sorted({l_mid, l_3q, l_top}))

        kv_h = num_kv_heads or 1
        feat_dim = len(self.routing_layers) * kv_h * head_dim * 2
        self.cayley = DifferentiableCayleyManifold(
            input_dim=feat_dim,
            manifold_dim=manifold_dim,
        )

        # Zone 1 (GPU): Sink KV (un-rotated keys if RoPE, else raw keys) + original positions + token IDs
        self._sink_k_raw: List[Optional[torch.Tensor]] = [None] * num_layers
        self._sink_v: List[Optional[torch.Tensor]] = [None] * num_layers
        self._sink_pos: Optional[torch.LongTensor] = None
        self._sink_ids: Optional[torch.LongTensor] = None

        # Zone 2 (GPU): Currently paged-in Landmark KV for the active query/decode step
        self._paged_k_raw: List[Optional[torch.Tensor]] = [None] * num_layers
        self._paged_v: List[Optional[torch.Tensor]] = [None] * num_layers
        self._paged_pos: Optional[torch.LongTensor] = None
        self._paged_ids_tok: Optional[torch.LongTensor] = None
        self.active_paged_ids: List[int] = []

        # Zone 3 (GPU): Local contiguous sliding KV window
        self._local_k_raw: List[Optional[torch.Tensor]] = [None] * num_layers
        self._local_v: List[Optional[torch.Tensor]] = [None] * num_layers
        self._local_pos: Optional[torch.LongTensor] = None
        self._local_ids: Optional[torch.LongTensor] = None

        # Monotonic absolute position cursor for learned-wpe models (GPT-2 / OPT)
        self._abs_wpe_cursor: int = 0

        # Active materialized GPU KV returned to attention during the current forward pass
        self._step_active_len_before_update: int = 0
        self._last_assembled_k: List[Optional[torch.Tensor]] = [None] * num_layers
        self._last_assembled_v: List[Optional[torch.Tensor]] = [None] * num_layers

        # Offloaded Landmark Bank (CPU RAM) + O(1) Radix digest table
        self.landmark_pages: List[LandmarkKVPage] = []
        self._radix_page_digests: Dict[str, int] = {}
        self.radix_dedup_hits: int = 0
        self.total_seen_tokens: int = 0
        self.total_evicted_tokens: int = 0
        self.paging_events: int = 0

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        sink_tokens: int = 16,
        page_tokens: int = 64,
        local_window_tokens: int = 240,
        top_k_pages: int = 4,
        enable_landmark_paging: bool = True,
    ) -> "ISOMR2KVMemory":
        cfg = model.config
        num_layers = int(
            getattr(cfg, "num_hidden_layers", None)
            or getattr(cfg, "n_layer", None)
            or getattr(cfg, "num_layers", 12)
        )
        num_q_heads = int(
            getattr(cfg, "num_attention_heads", None)
            or getattr(cfg, "n_head", 12)
        )
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", None) or num_q_heads)
        hidden_size = int(getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", 768))
        head_dim = int(getattr(cfg, "head_dim", None) or (hidden_size // num_q_heads))
        max_pos = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None)

        # Detect rotary_emb module on inner backbone (`model.model.rotary_emb`, `model.transformer...`)
        rotary_mod = None
        for cand in (model, getattr(model, "model", None), getattr(model, "transformer", None)):
            if cand is not None and hasattr(cand, "rotary_emb"):
                rotary_mod = getattr(cand, "rotary_emb")
                break
        uses_rope = rotary_mod is not None or hasattr(cfg, "rope_theta")

        return cls(
            num_layers=num_layers,
            sink_tokens=sink_tokens,
            page_tokens=page_tokens,
            local_window_tokens=local_window_tokens,
            top_k_pages=top_k_pages,
            max_position_embeddings=int(max_pos) if max_pos is not None else None,
            uses_rope=uses_rope,
            rotary_emb_module=rotary_mod,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            enable_landmark_paging=enable_landmark_paging,
        )

    @property
    def max_active_gpu_tokens(self) -> int:
        return self.sink_tokens + (self.top_k_pages * self.page_tokens) + self.local_window_tokens

    def _zone_len(self, t_list: List[Optional[torch.Tensor]], layer_idx: int = 0) -> int:
        t = t_list[layer_idx]
        return int(t.shape[-2]) if t is not None else 0

    def active_resident_tokens(self, layer_idx: int = 0) -> int:
        return (
            self._zone_len(self._sink_k_raw, layer_idx)
            + self._zone_len(self._paged_k_raw, layer_idx)
            + self._zone_len(self._local_k_raw, layer_idx)
        )

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = 0 if layer_idx is None else layer_idx
        last_k = self._last_assembled_k[idx]
        if last_k is not None:
            return int(last_k.shape[-2])
        return self.active_resident_tokens(idx)

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        return self.get_seq_length(layer_idx)

    def active_gpu_kv_bytes(self) -> int:
        """Exact active GPU bytes held across Sinks + Paged Landmarks + Local Window."""
        total = 0
        for lst in (self._sink_k_raw, self._sink_v, self._paged_k_raw, self._paged_v, self._local_k_raw, self._local_v):
            for t in lst:
                if t is not None and t.is_cuda:
                    total += t.numel() * t.element_size()
        return total

    def cpu_landmark_bytes(self) -> int:
        total = 0
        for pg in self.landmark_pages:
            for k_t, v_t in pg.layer_kv_cpu:
                total += k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()
        return total

    def _compute_rope_cos_sin(
        self,
        sample_tensor: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.uses_rope or self.rotary_emb_module is None:
            return None
        with torch.no_grad():
            return self.rotary_emb_module(sample_tensor, position_ids)

    def _materialize_active_zone_kv(
        self,
        layer_idx: int,
        use_virtual_contiguous_positions: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        parts_k: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []
        parts_pos: List[torch.LongTensor] = []

        for k_lst, v_lst, pos_t in (
            (self._sink_k_raw, self._sink_v, self._sink_pos),
            (self._paged_k_raw, self._paged_v, self._paged_pos),
            (self._local_k_raw, self._local_v, self._local_pos),
        ):
            kt = k_lst[layer_idx]
            vt = v_lst[layer_idx]
            if kt is not None and vt is not None and kt.shape[-2] > 0:
                parts_k.append(kt)
                parts_v.append(vt)
                if pos_t is not None:
                    parts_pos.append(pos_t)

        if not parts_k:
            return None, None

        k_raw = torch.cat(parts_k, dim=-2)
        v_cat = torch.cat(parts_v, dim=-2)

        if self.uses_rope and self.rotary_emb_module is not None:
            if use_virtual_contiguous_positions or not parts_pos:
                pos_ids = torch.arange(0, k_raw.shape[-2], device=k_raw.device, dtype=torch.long).unsqueeze(0)
            else:
                pos_ids = torch.cat(parts_pos, dim=-1)
            cos, sin = self._compute_rope_cos_sin(v_cat, pos_ids)  # type: ignore[misc]
            k_final = apply_rope_forward(k_raw, cos, sin)
        else:
            k_final = k_raw

        return k_final, v_cat

    def _reset_assembled_step_cache(self) -> None:
        for l_idx in range(self.num_layers):
            self._last_assembled_k[l_idx] = None
            self._last_assembled_v[l_idx] = None

    def prepare_step_positions(self, incoming_seq_len: int, device: torch.device) -> torch.LongTensor:
        """
        Syncs `_last_assembled_k` length with `active_resident_tokens()` BEFORE `model(...)`
        builds its 4D causal mask (preventing any causal mask slicing mismatch!) and returns
        safe `position_ids` for the incoming tokens.
        """
        use_virtual = self._needs_virtual_positions(incoming_seq_len)
        for l_idx in range(self.num_layers):
            k_act, v_act = self._materialize_active_zone_kv(l_idx, use_virtual_contiguous_positions=use_virtual)
            self._last_assembled_k[l_idx] = k_act
            self._last_assembled_v[l_idx] = v_act

        act_len = self.active_resident_tokens(0)
        self._step_active_len_before_update = act_len

        if not self.uses_rope:
            # Monotonic absolute position cursor (never runs backwards inside learned `wpe` embeddings!)
            start_p = self._abs_wpe_cursor
        elif use_virtual:
            start_p = act_len
        else:
            # Within RoPE model's native horizon: exact true global positions!
            start_p = self.total_seen_tokens

        return torch.arange(start_p, start_p + incoming_seq_len, device=device, dtype=torch.long).unsqueeze(0)

    def needs_abs_wpe_reanchor(self, incoming_seq_len: int) -> bool:
        if self.uses_rope or self.max_position_embeddings is None:
            return False
        return (self._abs_wpe_cursor + incoming_seq_len) > self.max_position_embeddings

    def record_incoming_token_ids(self, chunk_ids: torch.LongTensor) -> None:
        """Records token IDs alongside Zone 1 / Zone 3 for Radix digests & absolute-wpe re-anchoring."""
        seq_new = int(chunk_ids.shape[1])
        ids_cpu = chunk_ids.detach().cpu()
        cur_s = int(self._sink_ids.shape[1]) if self._sink_ids is not None else 0
        need_s = max(0, self.sink_tokens - cur_s)
        take_s = min(need_s, seq_new)
        if take_s > 0:
            s_part = ids_cpu[:, :take_s]
            self._sink_ids = s_part if self._sink_ids is None else torch.cat([self._sink_ids, s_part], dim=1)
        if take_s < seq_new:
            l_part = ids_cpu[:, take_s:]
            self._local_ids = l_part if self._local_ids is None else torch.cat([self._local_ids, l_part], dim=1)

    def _needs_virtual_positions(self, incoming_seq_len: int = 1) -> bool:
        if not self.uses_rope:
            return True
        if self.max_position_embeddings is None:
            return False
        return (self.total_seen_tokens + incoming_seq_len) > int(self.max_position_embeddings * 0.95)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Standard HuggingFace `Cache.update` hook called inside every attention layer.
        1. Un-rotates incoming `key_states` using `cache_kwargs['cos'/'sin']` to store canonical pre-RoPE keys.
        2. Appends new tokens to Zone 3 (Local Window) — or Zone 1 (Sink) during initial bootstrap.
        3. Returns `[active_past_K, current_K]` matching `_update_causal_mask` 100% column-for-column.
        """
        seq_new = int(key_states.shape[-2])
        past_k = self._last_assembled_k[layer_idx]
        past_v = self._last_assembled_v[layer_idx]

        # Recover canonical un-rotated Key states for position-agnostic Landmark storage
        cos = cache_kwargs.get("cos") if cache_kwargs else None
        sin = cache_kwargs.get("sin") if cache_kwargs else None
        if self.uses_rope and cos is not None and sin is not None:
            k_unrot = apply_rope_inverse(key_states.detach(), cos.detach(), sin.detach())
        else:
            k_unrot = key_states.detach()
        v_det = value_states.detach()

        # Append into Sink (until `sink_tokens` filled) and rest into Local Sliding Window
        cur_sink_len = self._zone_len(self._sink_k_raw, layer_idx)
        need_sink = max(0, self.sink_tokens - cur_sink_len)
        global_start = self.total_seen_tokens

        if need_sink > 0:
            take_s = min(need_sink, seq_new)
            ks_part = k_unrot[:, :, :take_s, :]
            vs_part = v_det[:, :, :take_s, :]
            self._sink_k_raw[layer_idx] = (
                ks_part if self._sink_k_raw[layer_idx] is None else torch.cat([self._sink_k_raw[layer_idx], ks_part], dim=-2)
            )
            self._sink_v[layer_idx] = (
                vs_part if self._sink_v[layer_idx] is None else torch.cat([self._sink_v[layer_idx], vs_part], dim=-2)
            )
            if layer_idx == self.num_layers - 1:
                new_s_pos = torch.arange(global_start, global_start + take_s, device=key_states.device, dtype=torch.long).unsqueeze(0)
                self._sink_pos = new_s_pos if self._sink_pos is None else torch.cat([self._sink_pos, new_s_pos], dim=-1)
        else:
            take_s = 0

        if take_s < seq_new:
            kl_part = k_unrot[:, :, take_s:, :]
            vl_part = v_det[:, :, take_s:, :]
            self._local_k_raw[layer_idx] = (
                kl_part if self._local_k_raw[layer_idx] is None else torch.cat([self._local_k_raw[layer_idx], kl_part], dim=-2)
            )
            self._local_v[layer_idx] = (
                vl_part if self._local_v[layer_idx] is None else torch.cat([self._local_v[layer_idx], vl_part], dim=-2)
            )
            if layer_idx == self.num_layers - 1:
                new_l_pos = torch.arange(
                    global_start + take_s, global_start + seq_new, device=key_states.device, dtype=torch.long
                ).unsqueeze(0)
                self._local_pos = new_l_pos if self._local_pos is None else torch.cat([self._local_pos, new_l_pos], dim=-1)

        out_k = key_states if past_k is None else torch.cat([past_k, key_states], dim=-2)
        out_v = value_states if past_v is None else torch.cat([past_v, value_states], dim=-2)

        self._last_assembled_k[layer_idx] = out_k
        self._last_assembled_v[layer_idx] = out_v

        if layer_idx == self.num_layers - 1:
            self.total_seen_tokens += seq_new
            self._abs_wpe_cursor += seq_new

        return out_k, out_v

    def _build_page_descriptors(
        self,
        layer_kv_cpu: List[Tuple[torch.Tensor, torch.Tensor]],
        start_pos: int,
        token_ids_slice: Optional[Sequence[int]] = None,
    ) -> Tuple[str, Dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Extracts:
          1. SHA-256 Radix content digest (from token IDs if available, else quantized deep K tensor bytes).
          2. Multi-subblock un-rotated Key prototypes `[R_sub, H_kv, D_h]` at routing layers (Max-Sim routing).
          3. Normalized Value topic signature (detects superseding revisions on the same entity/topic).
          4. Differentiable SO(d) Cayley Lie-manifold vector at `start_pos`.
        """
        if token_ids_slice is not None:
            raw_bytes = ",".join(str(int(t)) for t in token_ids_slice).encode("utf-8")
        else:
            k0 = layer_kv_cpu[self.routing_layers[0]][0].float()
            raw_bytes = (k0 * 100.0).round().to(torch.int16).numpy().tobytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()

        protos: Dict[int, torch.Tensor] = {}
        feat_chunks: List[torch.Tensor] = []
        val_chunks: List[torch.Tensor] = []

        for l_idx in self.routing_layers:
            k_blk, v_blk = layer_kv_cpu[l_idx]  # `[1, H_kv, P, D_h]`
            kf = k_blk[0].float()  # `[H_kv, P, D_h]`
            vf = v_blk[0].float()  # `[H_kv, P, D_h]`
            p_len = kf.shape[1]

            # Partition page into `R` sub-spans and store raw un-rotated sub-span key prototypes `[R_sub, H_kv, D_h]`
            r_bins = min(self.sub_protos_per_page, p_len)
            splits = torch.chunk(kf, r_bins, dim=1)
            sub_vecs = []
            for sp in splits:
                norms = sp.norm(dim=-1)  # `[H_kv, sp_len]`
                best_idx = norms.argmax(dim=-1)  # `[H_kv]`
                peak_k = torch.stack([sp[h, best_idx[h], :] for h in range(sp.shape[0])], dim=0)
                blend = 0.65 * peak_k + 0.35 * sp.mean(dim=1)
                sub_vecs.append(blend)
            protos[l_idx] = torch.stack(sub_vecs, dim=0)  # `[R_sub, H_kv, D_h]` un-centered float32

            k_mean = kf.mean(dim=1).reshape(-1)
            v_mean = vf.mean(dim=1).reshape(-1)
            # Peak-norm sub-span signature isolates high-salience entity clauses from surrounding prose dilution
            sub_stack = protos[l_idx]  # `[R_sub, H_kv, D_h]`
            peak_sub_idx = int(sub_stack.reshape(sub_stack.shape[0], -1).norm(dim=-1).argmax().item())
            peak_sub_vec = sub_stack[peak_sub_idx].reshape(-1)
            feat_chunks.append(k_mean)
            feat_chunks.append(v_mean)
            val_chunks.append(peak_sub_vec)

        flat_feat = torch.cat(feat_chunks, dim=0)
        topic_vec = F.normalize(torch.cat(val_chunks, dim=0), p=2, dim=0, eps=1e-8)
        with torch.no_grad():
            m_vec = self.cayley(flat_feat.unsqueeze(0), token_offset=float(start_pos)).squeeze(0).cpu()
        return digest, protos, topic_vec, m_vec

    def evict_overflow_to_landmarks(self, recent_token_ids: Optional[Sequence[int]] = None) -> int:
        """
        Evicts full `page_tokens` blocks from the front of Zone 3 (Local Sliding Window)
        into the CPU Landmark Page Bank whenever `local_len > local_window_tokens`.
        """
        pages_created = 0
        while self._zone_len(self._local_k_raw, 0) > self.local_window_tokens:
            evict_len = min(self.page_tokens, self._zone_len(self._local_k_raw, 0) - (self.local_window_tokens - self.page_tokens))
            if evict_len <= 0:
                break

            assert self._local_pos is not None
            ev_pos = self._local_pos[0, :evict_len]
            start_pos = int(ev_pos[0].item())
            end_pos = int(ev_pos[-1].item()) + 1
            self._local_pos = self._local_pos[:, evict_len:]
            ev_tok_ids: Optional[torch.LongTensor] = None
            if self._local_ids is not None and self._local_ids.shape[1] >= evict_len:
                ev_tok_ids = self._local_ids[:, :evict_len].contiguous()
                self._local_ids = self._local_ids[:, evict_len:].contiguous()

            layer_kv_cpu: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for l_idx in range(self.num_layers):
                lk = self._local_k_raw[l_idx]
                lv = self._local_v[l_idx]
                assert lk is not None and lv is not None
                # CRITICAL: `.contiguous()` before `.cpu()` prevents copying the entire 384-token backing storage!
                ev_k = lk[:, :, :evict_len, :].detach().contiguous().cpu()
                ev_v = lv[:, :, :evict_len, :].detach().contiguous().cpu()
                self._local_k_raw[l_idx] = lk[:, :, evict_len:, :].contiguous()
                self._local_v[l_idx] = lv[:, :, evict_len:, :].contiguous()
                layer_kv_cpu.append((ev_k, ev_v))

            self.total_evicted_tokens += evict_len

            if not self.enable_landmark_paging:
                pages_created += 1
                continue

            tok_seq = ev_tok_ids[0].tolist() if ev_tok_ids is not None else None
            digest, protos, topic_vec, m_vec = self._build_page_descriptors(
                layer_kv_cpu, start_pos=start_pos, token_ids_slice=tok_seq
            )
            if digest in self._radix_page_digests:
                # O(1) SHA-256 Radix deduplication: refresh recency of identical block instead of duplicating RAM!
                old_pid = self._radix_page_digests[digest]
                self.landmark_pages[old_pid].end_pos = end_pos
                self.radix_dedup_hits += 1
                continue

            pid = len(self.landmark_pages)
            # Detect if this new page supersedes an older page on the high-similarity entity/key topic
            for prev_pg in self.landmark_pages:
                if prev_pg.superseded_by is None:
                    sim = float(torch.dot(prev_pg.value_topic_vec, topic_vec).item())
                    if sim >= self.revision_topic_threshold:
                        prev_pg.superseded_by = pid

            page = LandmarkKVPage(
                page_id=pid,
                start_pos=start_pos,
                end_pos=end_pos,
                num_tokens=evict_len,
                sha256_digest=digest,
                layer_kv_cpu=layer_kv_cpu,
                routing_key_protos=protos,
                value_topic_vec=topic_vec,
                manifold_vec=m_vec,
                token_ids_cpu=ev_tok_ids,
            )
            self.landmark_pages.append(page)
            self._radix_page_digests[digest] = pid
            pages_created += 1

        if pages_created > 0:
            self._reset_assembled_step_cache()
        return pages_created

    @torch.no_grad()
    def route_and_page_landmarks(
        self,
        model: nn.Module,
        query_input_ids: torch.LongTensor,
    ) -> List[int]:
        """
        Probes the model's own deep Query projections Q^{(l)} on `query_input_ids` (via lightweight
        forward hooks without mutating cache state) and scores all offloaded Landmark Pages via:
          1. Multi-head GQA-aligned Max-Sim `<Q_t^{(l)}, K_{page, r}^{(l)}> / sqrt(d_h)`
          2. Differentiable SO(d) Cayley Lie-manifold phase resonance
          3. Revision-authority boost (active pages outrank `superseded_by` drafts)
        Pages the winning `top_k_pages` verbatim KV blocks onto GPU Zone 2!
        """
        if not self.enable_landmark_paging or self.top_k_pages <= 0 or not self.landmark_pages:
            self.clear_paged_landmarks()
            return []

        device = query_input_ids.device
        captured_q: Dict[int, torch.Tensor] = {}
        captured_k_seq: Dict[int, torch.Tensor] = {}
        captured_v_mean: Dict[int, torch.Tensor] = {}
        handles = []

        # Locate decoder layers + q_proj/k_proj/v_proj (or GPT-2 combined c_attn) universally
        layers_list = self._find_decoder_layers(model)
        target_set = set(self.routing_layers)

        for l_idx in target_set:
            if l_idx >= len(layers_list):
                continue
            blk = layers_list[l_idx]
            attn_mod = getattr(blk, "self_attn", None) or getattr(blk, "attn", None)
            if attn_mod is None:
                continue

            if hasattr(attn_mod, "q_proj") and hasattr(attn_mod, "k_proj") and hasattr(attn_mod, "v_proj"):
                # Capture already-computed linear projection outputs directly (zero redundant GEMMs, kwargs-safe!)
                def _make_q_hook(layer_i: int):
                    def _q_hook(_m, _inp, out):
                        bsz, qlen, _ = out.shape
                        q = out.view(bsz, qlen, self.num_q_heads or -1, self.head_dim).transpose(1, 2)
                        captured_q[layer_i] = q[0].detach().float().cpu()
                    return _q_hook

                def _make_k_hook(layer_i: int):
                    def _k_hook(_m, _inp, out):
                        bsz, qlen, _ = out.shape
                        k = out.view(bsz, qlen, self.num_kv_heads or -1, self.head_dim).transpose(1, 2)
                        captured_k_seq[layer_i] = k[0].detach().float().cpu()
                    return _k_hook

                def _make_v_hook(layer_i: int):
                    def _v_hook(_m, _inp, out):
                        bsz, qlen, _ = out.shape
                        v = out.view(bsz, qlen, self.num_kv_heads or -1, self.head_dim).transpose(1, 2)
                        captured_v_mean[layer_i] = v[0].detach().float().mean(dim=1).reshape(-1).cpu()
                    return _v_hook

                handles.append(attn_mod.q_proj.register_forward_hook(_make_q_hook(l_idx)))
                handles.append(attn_mod.k_proj.register_forward_hook(_make_k_hook(l_idx)))
                handles.append(attn_mod.v_proj.register_forward_hook(_make_v_hook(l_idx)))
            elif hasattr(attn_mod, "c_attn"):
                # GPT-2 / Conv1D combined QKV projection
                def _make_cattn_hook(layer_i: int, amod: nn.Module):
                    def _hook(_mod, _inp, out):
                        q, k, v = out.split(amod.split_size, dim=2)
                        bsz, qlen, _ = q.shape
                        nh = self.num_q_heads or amod.num_heads
                        dh = self.head_dim
                        qt = q.view(bsz, qlen, nh, dh).transpose(1, 2)
                        kt = k.view(bsz, qlen, nh, dh).transpose(1, 2)
                        vt = v.view(bsz, qlen, nh, dh).transpose(1, 2)
                        captured_q[layer_i] = qt[0].detach().float().cpu()
                        captured_k_seq[layer_i] = kt[0].detach().float().cpu()
                        captured_v_mean[layer_i] = vt[0].detach().float().mean(dim=1).reshape(-1).cpu()
                    return _hook
                handles.append(attn_mod.c_attn.register_forward_hook(_make_cattn_hook(l_idx, attn_mod)))

        # Run a fast cache-free probe on the tail of the query (`<= 64` tokens) to extract deep Q^{(l)}, K^{(l)}
        probe_ids = query_input_ids[:, -min(64, query_input_ids.shape[1]) :]
        try:
            model(input_ids=probe_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        if not captured_q:
            self.clear_paged_landmarks()
            return []

        # Build query SO(d) manifold vector
        feat_parts: List[torch.Tensor] = []
        for l_idx in self.routing_layers:
            if l_idx in captured_k_seq and l_idx in captured_v_mean:
                km = captured_k_seq[l_idx].mean(dim=1).reshape(-1)
                vm = captured_v_mean[l_idx]
                feat_parts.extend([km, vm])
        q_mvec = (
            self.cayley(torch.cat(feat_parts, dim=0).unsqueeze(0), token_offset=float(self.total_seen_tokens))
            .squeeze(0)
            .cpu()
            if len(feat_parts) == len(self.routing_layers) * 2
            else None
        )

        # Compute corpus anisotropy mean Key vector per layer across offloaded pages (All-but-the-Top centering)
        n_pages = len(self.landmark_pages)
        layer_key_mean: Dict[int, torch.Tensor] = {}
        for l_idx in captured_k_seq.keys():
            if n_pages >= 2:
                stacked = torch.stack([pg.routing_key_protos[l_idx].mean(dim=0) for pg in self.landmark_pages], dim=0)
                layer_key_mean[l_idx] = stacked.mean(dim=0)  # `[H_kv, D_h]`
            else:
                layer_key_mean[l_idx] = torch.zeros_like(captured_k_seq[l_idx][:, 0, :])

        # Prepare GQA-exact normalized Q (`[H_kv, G, L_q, D_h]`) and centered normalized K (`[H_kv, L_q, D_h]`).
        # Drop standalone probe position 0 when `L_probe > 2` because position 0 of an uncached Transformer
        # forward pass carries the degenerate attention-sink bias vector rather than lexical/semantic content.
        gqa_q_by_layer: Dict[int, torch.Tensor] = {}
        centered_k_by_layer: Dict[int, torch.Tensor] = {}
        for l_idx, qt in captured_q.items():
            q_slice = qt[:, 1:, :] if qt.shape[1] > 2 else qt
            k_raw_slice = captured_k_seq[l_idx][:, 1:, :] if captured_k_seq[l_idx].shape[1] > 2 else captured_k_seq[l_idx]
            qn = F.normalize(q_slice, p=2, dim=-1, eps=1e-8)
            hq = qn.shape[0]
            hkv = self.num_kv_heads or hq
            grp = max(1, hq // hkv) if (hq % hkv == 0) else 1
            gqa_q_by_layer[l_idx] = qn.view(hkv, grp, qn.shape[1], qn.shape[2])

            kt = k_raw_slice - layer_key_mean[l_idx].unsqueeze(1)
            centered_k_by_layer[l_idx] = F.normalize(kt, p=2, dim=-1, eps=1e-8)

        # Build `[N_pages, L_q, R_sub]` sub-span resonance tensor AND `[N_pages]` intrinsic page-to-page
        # hubness baseline `r_S(p)` (Conneau et al. 2018 true symmetric CSLS — penalizes structural/header
        # "hub" pages whose prototypes correlate broadly with many other pages in the bank!).
        first_q = next(iter(gqa_q_by_layer.values()))
        l_q_len = int(first_q.shape[2])
        r_sub_dim = int(self.landmark_pages[0].routing_key_protos[next(iter(gqa_q_by_layer.keys()))].shape[0])
        sim_matrix = torch.zeros((n_pages, l_q_len), dtype=torch.float32)
        intrinsic_page_hubness = torch.zeros((n_pages,), dtype=torch.float32)
        sub_tensor: Optional[torch.Tensor] = (
            torch.zeros((n_pages, l_q_len, r_sub_dim), dtype=torch.float32)
            if all(
                pg.routing_key_protos[l_i].shape[0] == r_sub_dim
                for pg in self.landmark_pages
                for l_i in gqa_q_by_layer.keys()
            )
            else None
        )

        for l_idx, q_gqa in gqa_q_by_layer.items():
            # Stack all pages' prototypes for this layer: `[N_pages, R_sub, H_kv, D_h]`
            all_raw_kp = torch.stack([pg.routing_key_protos[l_idx] for pg in self.landmark_pages], dim=0)
            kp_norm = F.normalize(all_raw_kp, p=2, dim=-1, eps=1e-8)
            kp_centered = F.normalize(all_raw_kp - layer_key_mean[l_idx].view(1, 1, -1, self.head_dim), p=2, dim=-1, eps=1e-8)

            # Intrinsic inter-page hubness `r_S(p)`: mean top-K cosine of page `p` against other pages `q != p`
            if n_pages >= 4:
                page_mean_vec = F.normalize(kp_centered.mean(dim=1).reshape(n_pages, -1), p=2, dim=-1, eps=1e-8)
                pp_sim = page_mean_vec @ page_mean_vec.T  # `[N_pages, N_pages]`
                pp_sim.fill_diagonal_(-1.0)
                k_nn = min(n_pages - 1, 6)
                intrinsic_page_hubness += pp_sim.topk(k_nn, dim=-1).values.mean(dim=-1)

            # 1. Isotropic Deep Contextual Key-Key Sub-Span Resonance -> `[N_pages, L_q, R_sub]`
            kk_sim = torch.einsum("hld,prhd->phlr", centered_k_by_layer[l_idx], kp_centered)
            kk_sub = kk_sim.mean(dim=1)
            kk_tok = kk_sim.max(dim=-1).values.mean(dim=1)  # `[N_pages, L_q]`

            # 2. GQA-Exact Per-Query-Head Q-K Sub-Span Resonance -> `[N_pages, L_q, R_sub]`
            qk_sim = torch.einsum("hgld,prhd->phglr", q_gqa, kp_norm)
            qk_sub = qk_sim.mean(dim=(1, 2))
            qk_tok = qk_sim.max(dim=-1).values.mean(dim=(1, 2))  # `[N_pages, L_q]`

            sim_matrix += 0.70 * kk_tok + 0.30 * qk_tok
            if sub_tensor is not None:
                sub_tensor += 0.70 * kk_sub + 0.30 * qk_sub

        if n_pages >= 4 and l_q_len >= 1:
            # Symmetric Non-Negative CSLS Margin + L2 Energy Aggregation:
            # 1. Subtract query-token runner-up baseline `r_T(j)` (`ranks #3..#8`) AND centered intrinsic
            #    inter-page hubness `r_S(p)` so recurring header/formatting hub pages cannot hijack slots.
            # 2. Aggregate via L2 norm (`sqrt(sum(margin^2))`) so 2-3 sharp entity/concept hits decisively
            #    outweigh 8 weak diffuse punctuation/framing residuals!
            top_m = min(n_pages, 8)
            start_r = min(2, top_m - 1)
            sorted_cols = sim_matrix.topk(top_m, dim=0).values
            col_bg = sorted_cols[start_r:, :].mean(dim=0, keepdim=True)  # `[1, L_q]`
            hub_excess = F.relu(intrinsic_page_hubness - intrinsic_page_hubness.median()).unsqueeze(1)  # `[N_pages, 1]`
            threshold = col_bg + 0.35 * hub_excess
            whitened_mat = F.relu(sim_matrix - threshold)
            if sub_tensor is not None:
                whitened_sub = F.relu(sub_tensor - threshold.unsqueeze(-1))
            else:
                whitened_sub = None
        else:
            whitened_mat = F.relu(sim_matrix)
            whitened_sub = F.relu(sub_tensor) if sub_tensor is not None else None

        # L2-energy pooling across query tokens: amplifies sharp semantic peaks over diffuse formatting noise
        page_resonances = torch.sqrt((whitened_mat ** 2).sum(dim=-1) + 1e-12)  # `[N_pages]`
        sub_profile = (
            torch.sqrt((whitened_sub ** 2).sum(dim=1) + 1e-12)
            if whitened_sub is not None
            else None
        )  # `[N_pages, R_sub]`

        raw_scores: List[float] = []
        scores: List[Tuple[float, int]] = []
        for idx, pg in enumerate(self.landmark_pages):
            lie_sim = float(torch.dot(q_mvec, pg.manifold_vec).item()) if q_mvec is not None else 0.0
            recency_prior = 0.025 * (float(idx) / float(max(1, n_pages)))
            rev_bonus = (-0.04 + 0.5 * recency_prior) if pg.superseded_by is not None else recency_prior
            total_sc = float(page_resonances[idx].item()) + 0.06 * lie_sim + rev_bonus
            raw_scores.append(total_sc)
            scores.append((total_sc, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        budget = min(self.top_k_pages, len(scores))

        # Directional Sub-Span Causal Seam Pairing:
        # Fixed-size KV blocks inevitably split natural sentences across `(p - 1, p)` or `(p, p + 1)`.
        # Comparing sub-span resonance in the head half vs tail half of each primary anchor reconstructs
        # the contiguous 2-page causal span from either side of the block boundary within the exact same GPU budget!
        chosen_set: set[int] = set()
        for _, p in scores:
            if len(chosen_set) >= budget:
                break
            was_new = p not in chosen_set
            chosen_set.add(p)
            if not was_new or len(chosen_set) >= budget or n_pages < 2:
                continue

            partner: Optional[int] = None
            if sub_profile is not None and r_sub_dim >= 4:
                r_mid = r_sub_dim // 2
                head_peak = float(sub_profile[p, :r_mid].max().item())
                tail_peak = float(sub_profile[p, r_mid:].max().item())
                adj_next = raw_scores[p + 1] if (p + 1) < n_pages else -1e9
                adj_prev = raw_scores[p - 1] if (p - 1) >= 0 else -1e9
                score_next = tail_peak + 0.25 * adj_next + 0.015
                score_prev = head_peak + 0.25 * adj_prev
                if (p + 1) < n_pages and (p == 0 or score_next >= score_prev):
                    partner = p + 1
                elif (p - 1) >= 0:
                    partner = p - 1
            else:
                partner = (p + 1) if (p + 1) < n_pages else (p - 1 if p > 0 else None)

            if partner is not None and partner not in chosen_set and len(chosen_set) < budget:
                chosen_set.add(partner)

        chosen_indices = sorted(chosen_set)

        # Materialize chosen Landmark Pages onto target GPU device & model dtype!
        ref_t = self._sink_v[0] if self._sink_v[0] is not None else self._local_v[0]
        target_dtype = ref_t.dtype if ref_t is not None else torch.float16

        for l_idx in range(self.num_layers):
            k_list = [self.landmark_pages[i].layer_kv_cpu[l_idx][0].to(device=device, dtype=target_dtype) for i in chosen_indices]
            v_list = [self.landmark_pages[i].layer_kv_cpu[l_idx][1].to(device=device, dtype=target_dtype) for i in chosen_indices]
            self._paged_k_raw[l_idx] = torch.cat(k_list, dim=-2) if k_list else None
            self._paged_v[l_idx] = torch.cat(v_list, dim=-2) if v_list else None

        pos_chunks = [
            torch.arange(self.landmark_pages[i].start_pos, self.landmark_pages[i].end_pos, device=device, dtype=torch.long)
            for i in chosen_indices
        ]
        self._paged_pos = torch.cat(pos_chunks, dim=0).unsqueeze(0) if pos_chunks else None
        tok_chunks = [
            self.landmark_pages[i].token_ids_cpu
            for i in chosen_indices
            if self.landmark_pages[i].token_ids_cpu is not None
        ]
        self._paged_ids_tok = (
            torch.cat(tok_chunks, dim=1) if (tok_chunks and len(tok_chunks) == len(chosen_indices)) else None
        )
        self.active_paged_ids = [self.landmark_pages[i].page_id for i in chosen_indices]
        self.paging_events += 1
        return list(self.active_paged_ids)

    def clear_paged_landmarks(self) -> None:
        for l_idx in range(self.num_layers):
            self._paged_k_raw[l_idx] = None
            self._paged_v[l_idx] = None
        self._paged_pos = None
        self._paged_ids_tok = None
        self.active_paged_ids = []
        self._reset_assembled_step_cache()

    @staticmethod
    def _find_decoder_layers(model: nn.Module) -> Sequence[nn.Module]:
        for path in (
            ("model", "layers"),
            ("transformer", "h"),
            ("gpt_neox", "layers"),
            ("model", "decoder", "layers"),
            ("layers",),
            ("h",),
        ):
            cur: Any = model
            ok = True
            for attr in path:
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and hasattr(cur, "__len__"):
                return cur
        return ()

    def to_legacy_tuple(self) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
        """Exports active Zone 1 + Zone 2 + Zone 3 KV as legacy tuple `past_key_values` (for GPT-2 / OPT / Bloom)."""
        if self.active_resident_tokens(0) == 0:
            return None
        out = []
        for l_idx in range(self.num_layers):
            kt, vt = self._materialize_active_zone_kv(l_idx, use_virtual_contiguous_positions=True)
            assert kt is not None and vt is not None
            out.append((kt, vt))
        return tuple(out)


class UniversalISOMR2Streamer:
    """
    High-level model-agnostic execution engine wrapping ANY HuggingFace `PreTrainedModel`
    (both `Cache`-based RoPE models like Qwen/Llama/Mistral/Gemma/Phi AND legacy tuple-cache
    absolute-position models like GPT-2/OPT) with `ISOMR2KVMemory`.
    """

    def __init__(
        self,
        model: nn.Module,
        memory: Optional[ISOMR2KVMemory] = None,
        sink_tokens: int = 16,
        page_tokens: int = 64,
        local_window_tokens: int = 240,
        top_k_pages: int = 4,
        enable_landmark_paging: bool = True,
    ) -> None:
        self.model = model
        self.memory = memory or ISOMR2KVMemory.from_model(
            model,
            sink_tokens=sink_tokens,
            page_tokens=page_tokens,
            local_window_tokens=local_window_tokens,
            top_k_pages=top_k_pages,
            enable_landmark_paging=enable_landmark_paging,
        )
        import inspect
        fwd_params = inspect.signature(model.forward).parameters
        # Detect whether model uses modern `Cache` (`cache_position` param present) or legacy tuple `past_key_values`
        self.accepts_cache_object = "cache_position" in fwd_params

    @torch.no_grad()
    def ingest_stream(
        self,
        input_ids: torch.LongTensor,
        chunk_size: int = 128,
        compute_nll: bool = False,
    ) -> Dict[str, Any]:
        """
        Streams an arbitrarily long token sequence `[1, T]` through `self.model` in bounded
        GPU VRAM (`O(sink + local_window)`), computing exact causal next-token NLL if requested.
        """
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        total_len = int(input_ids.shape[1])

        # During bulk ingestion, clear temporary paged landmarks so Zone 3 has clean contiguous space
        self.memory.clear_paged_landmarks()

        nll_sum = 0.0
        nll_count = 0
        prev_last_logit: Optional[torch.Tensor] = None

        for pos in range(0, total_len, chunk_size):
            chunk = input_ids[:, pos : min(total_len, pos + chunk_size)]
            c_len = int(chunk.shape[1])
            if self.memory.needs_abs_wpe_reanchor(c_len):
                self._reanchor_abs_wpe_active_zones(device=device)
            self.memory.record_incoming_token_ids(chunk)
            pos_ids = self.memory.prepare_step_positions(c_len, device=device)

            if self.accepts_cache_object:
                act_before = self.memory.active_resident_tokens(0)
                cache_pos = torch.arange(act_before, act_before + c_len, device=device, dtype=torch.long)
                out = self.model(
                    input_ids=chunk,
                    position_ids=pos_ids,
                    cache_position=cache_pos,
                    past_key_values=self.memory,
                    use_cache=True,
                )
            else:
                legacy_past = self.memory.to_legacy_tuple()
                out = self.model(
                    input_ids=chunk,
                    position_ids=pos_ids,
                    past_key_values=legacy_past,
                    use_cache=True,
                )
                self._ingest_from_legacy_present(out.past_key_values, c_len, device=device)

            logits = out.logits  # `[1, c_len, V]`
            if compute_nll:
                if prev_last_logit is not None:
                    loss_first = F.cross_entropy(prev_last_logit.float(), chunk[:, 0], reduction="sum")
                    nll_sum += float(loss_first.item())
                    nll_count += 1
                if c_len > 1:
                    shift_logits = logits[:, :-1, :].contiguous().float()
                    shift_labels = chunk[:, 1:].contiguous()
                    loss_chunk = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.shape[-1]),
                        shift_labels.view(-1),
                        reduction="sum",
                    )
                    nll_sum += float(loss_chunk.item())
                    nll_count += c_len - 1
                prev_last_logit = logits[:, -1, :].detach()

            self.memory.evict_overflow_to_landmarks()

        mean_nll = (nll_sum / max(1, nll_count)) if compute_nll and nll_count > 0 else None
        ppl = math.exp(min(20.0, mean_nll)) if mean_nll is not None else None
        return {
            "tokens_streamed": total_len,
            "total_seen_tokens": self.memory.total_seen_tokens,
            "active_gpu_tokens": self.memory.active_resident_tokens(0),
            "landmark_pages_offloaded": len(self.memory.landmark_pages),
            "active_gpu_kv_mb": round(self.memory.active_gpu_kv_bytes() / 1048576.0, 3),
            "cpu_landmark_mb": round(self.memory.cpu_landmark_bytes() / 1048576.0, 3),
            "cayley_orthogonality_error": self.memory.cayley.orthogonality_error(),
            "mean_nll": round(mean_nll, 4) if mean_nll is not None else None,
            "perplexity": round(ppl, 3) if ppl is not None else None,
        }

    def _ingest_from_legacy_present(
        self,
        present_tuples: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        seq_new: int,
        device: torch.device,
    ) -> None:
        """Captures newly appended KV slices from legacy tuple-cache models (GPT-2, OPT, Bloom)."""
        for l_idx, (k_full, v_full) in enumerate(present_tuples):
            k_new = k_full[:, :, -seq_new:, :].detach()
            v_new = v_full[:, :, -seq_new:, :].detach()
            self.memory.update(k_new, v_new, layer_idx=l_idx, cache_kwargs=None)

    @torch.no_grad()
    def _reanchor_abs_wpe_active_zones(self, device: torch.device) -> None:
        """
        For learned absolute-position models (GPT-2 / OPT, `uses_rope=False`), re-encodes the
        compact active window `[sink_ids + paged_ids + local_ids]` cleanly from `position 0`
        whenever `_abs_wpe_cursor` approaches `max_position_embeddings`, preventing both
        IndexError crashes AND backwards-position `wpe` collisions!
        """
        parts_ids: List[torch.LongTensor] = []
        s_len = 0
        p_len = 0
        l_len = 0
        if self.memory._sink_ids is not None and self.memory._sink_ids.shape[1] > 0:
            parts_ids.append(self.memory._sink_ids)
            s_len = int(self.memory._sink_ids.shape[1])
        if self.memory._paged_ids_tok is not None and self.memory._paged_ids_tok.shape[1] > 0:
            parts_ids.append(self.memory._paged_ids_tok)
            p_len = int(self.memory._paged_ids_tok.shape[1])
        if self.memory._local_ids is not None and self.memory._local_ids.shape[1] > 0:
            parts_ids.append(self.memory._local_ids)
            l_len = int(self.memory._local_ids.shape[1])

        if not parts_ids:
            self.memory._abs_wpe_cursor = 0
            return

        all_ids = torch.cat(parts_ids, dim=1).to(device)
        tot = int(all_ids.shape[1])
        pos_ids = torch.arange(0, tot, device=device, dtype=torch.long).unsqueeze(0)
        out = self.model(input_ids=all_ids, position_ids=pos_ids, past_key_values=None, use_cache=True)
        present = out.past_key_values

        for l_idx in range(self.memory.num_layers):
            kf, vf = present[l_idx]
            kf = kf.detach()
            vf = vf.detach()
            cursor = 0
            if s_len > 0:
                self.memory._sink_k_raw[l_idx] = kf[:, :, cursor : cursor + s_len, :].contiguous()
                self.memory._sink_v[l_idx] = vf[:, :, cursor : cursor + s_len, :].contiguous()
                cursor += s_len
            if p_len > 0:
                self.memory._paged_k_raw[l_idx] = kf[:, :, cursor : cursor + p_len, :].contiguous()
                self.memory._paged_v[l_idx] = vf[:, :, cursor : cursor + p_len, :].contiguous()
                cursor += p_len
            if l_len > 0:
                self.memory._local_k_raw[l_idx] = kf[:, :, cursor : cursor + l_len, :].contiguous()
                self.memory._local_v[l_idx] = vf[:, :, cursor : cursor + l_len, :].contiguous()

        self.memory._abs_wpe_cursor = tot
        self.memory._reset_assembled_step_cache()

    @torch.no_grad()
    def generate_with_memory(
        self,
        query_ids: torch.LongTensor,
        max_new_tokens: int = 48,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        """
        1. Routes `query_ids` against the offloaded ISOM-R2 Landmark Bank using the model's own deep Q*K^T
           + SO(d) Cayley manifold resonance, paging the top-K historical KV blocks onto GPU Zone 2.
        2. Runs exact greedy autoregressive decoding in strictly bounded GPU VRAM without mutating
           the underlying persistent stream state (so multiple independent queries can probe memory cleanly!).
        """
        device = next(self.model.parameters()).device
        query_ids = query_ids.to(device)

        # Snapshot Zone 1 & Zone 3 state so probing a question doesn't pollute the base memory stream
        saved_sink_k = list(self.memory._sink_k_raw)
        saved_sink_v = list(self.memory._sink_v)
        saved_sink_pos = self.memory._sink_pos.clone() if self.memory._sink_pos is not None else None
        saved_sink_ids = self.memory._sink_ids.clone() if self.memory._sink_ids is not None else None
        saved_local_k = list(self.memory._local_k_raw)
        saved_local_v = list(self.memory._local_v)
        saved_local_pos = self.memory._local_pos.clone() if self.memory._local_pos is not None else None
        saved_local_ids = self.memory._local_ids.clone() if self.memory._local_ids is not None else None
        saved_seen = self.memory.total_seen_tokens
        saved_wpe_cursor = self.memory._abs_wpe_cursor

        try:
            paged_ids = self.memory.route_and_page_landmarks(self.model, query_ids)
            if not self.memory.uses_rope and paged_ids:
                # Re-align monotonic `wpe` positions across `[sink + newly_paged_landmarks + local]`!
                self._reanchor_abs_wpe_active_zones(device=device)
            generated: List[int] = []
            cur_input = query_ids

            for step in range(max_new_tokens):
                c_len = int(cur_input.shape[1])
                if self.memory.needs_abs_wpe_reanchor(c_len):
                    self._reanchor_abs_wpe_active_zones(device=device)
                self.memory.record_incoming_token_ids(cur_input)
                pos_ids = self.memory.prepare_step_positions(c_len, device=device)

                if self.accepts_cache_object:
                    act_before = self.memory.active_resident_tokens(0)
                    cache_pos = torch.arange(act_before, act_before + c_len, device=device, dtype=torch.long)
                    out = self.model(
                        input_ids=cur_input,
                        position_ids=pos_ids,
                        cache_position=cache_pos,
                        past_key_values=self.memory,
                        use_cache=True,
                    )
                else:
                    legacy_past = self.memory.to_legacy_tuple()
                    out = self.model(
                        input_ids=cur_input,
                        position_ids=pos_ids,
                        past_key_values=legacy_past,
                        use_cache=True,
                    )
                    self._ingest_from_legacy_present(out.past_key_values, c_len, device=device)

                next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
                generated.append(next_tok)
                if eos_token_id is not None and next_tok == eos_token_id:
                    break
                cur_input = torch.tensor([[next_tok]], device=device, dtype=torch.long)

            gen_tensor = torch.tensor([generated], device=device, dtype=torch.long)
            telemetry = {
                "paged_landmark_ids": paged_ids,
                "active_gpu_tokens_during_decode": self.memory.active_resident_tokens(0),
                "active_gpu_kv_mb": round(self.memory.active_gpu_kv_bytes() / 1048576.0, 3),
                "total_stream_tokens": saved_seen,
            }
            return gen_tensor, telemetry
        finally:
            self.memory._sink_k_raw = saved_sink_k
            self.memory._sink_v = saved_sink_v
            self.memory._sink_pos = saved_sink_pos
            self.memory._sink_ids = saved_sink_ids
            self.memory._local_k_raw = saved_local_k
            self.memory._local_v = saved_local_v
            self.memory._local_pos = saved_local_pos
            self.memory._local_ids = saved_local_ids
            self.memory.total_seen_tokens = saved_seen
            self.memory._abs_wpe_cursor = saved_wpe_cursor
            self.memory.clear_paged_landmarks()
