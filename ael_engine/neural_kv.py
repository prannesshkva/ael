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


def _safe_cfg_attr(cfg: Any, name: str, default: Any = None) -> Any:
    """Safely reads `cfg.<name>`, handling heterogeneous configs (e.g. Gemma 4 `AmbiguousGlobalPerLayerAttributeError`)."""
    try:
        val = getattr(cfg, name)
        return default if val is None else val
    except Exception:
        try:
            plc = getattr(cfg, "per_layer_config", None)
            if plc is not None:
                first_lc = plc[0] if not isinstance(plc, dict) else next(iter(plc.values()))
                val = getattr(first_lc, name, default)
                return default if val is None else val
        except Exception:
            pass
        return default


def _resolve_model_eos_set(model: nn.Module, eos_token_id: Any = None) -> set[int]:
    """Collects all EOS / turn-end token IDs from explicit `eos_token_id`, `generation_config`, and `config`."""
    eos_set: set[int] = set()
    gen_cfg = getattr(model, "generation_config", None)
    cfg = getattr(model, "config", None)
    t_cfg = _safe_cfg_attr(cfg, "text_config", None) if cfg is not None else None
    for src in (
        eos_token_id,
        getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None,
        _safe_cfg_attr(cfg, "eos_token_id", None) if cfg is not None else None,
        _safe_cfg_attr(t_cfg, "eos_token_id", None) if t_cfg is not None else None,
    ):
        if isinstance(src, int):
            eos_set.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    eos_set.add(x)
    return eos_set


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_forward(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies HuggingFace rotary position embedding R(+theta * p) to `[B, H, L, D]` (supports full & partial RoPE)."""
    orig_dtype = x.dtype
    xf = x.float()
    cf = cos.float()
    sf = sin.float()
    if cf.dim() == 3:
        cf = cf.unsqueeze(1)
        sf = sf.unsqueeze(1)
    rot_dim = int(cf.shape[-1])
    if rot_dim < xf.shape[-1]:
        x_rot, x_pass = xf[..., :rot_dim], xf[..., rot_dim:]
        out_rot = (x_rot * cf) + (_rotate_half(x_rot) * sf)
        return torch.cat((out_rot, x_pass), dim=-1).to(orig_dtype)
    out = (xf * cf) + (_rotate_half(xf) * sf)
    return out.to(orig_dtype)


def apply_rope_inverse(x_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Exact algebraic 2x2 inverse of HuggingFace `apply_rotary_pos_emb` (handles standard RoPE,
    partial RoPE like Qwen3.5 / Gemma 4 / Phi / GPT-NeoX, and non-duplicated channel angles):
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
    rot_dim = int(cf.shape[-1])
    x_part = xf[..., :rot_dim]
    x_pass = xf[..., rot_dim:] if rot_dim < xf.shape[-1] else None
    half = rot_dim // 2
    y1, y2 = x_part[..., :half], x_part[..., half:]
    c1, c2 = cf[..., :half], cf[..., half:]
    s1, s2 = sf[..., :half], sf[..., half:]
    det = (c1 * c2 + s1 * s2).clamp_min(1e-8)
    x1 = (y1 * c2 + y2 * s1) / det
    x2 = (y2 * c1 - y1 * s2) / det
    rec = torch.cat((x1, x2), dim=-1)
    if x_pass is not None:
        rec = torch.cat((rec, x_pass), dim=-1)
    return rec.to(orig_dtype)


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
    Works seamlessly across `transformers 4.x` and `transformers 5.x`, GQA/MHA,
    RoPE (including QK-Norm in Qwen3 and mixed RoPE/NoPE in SmolLM3), fused-QKV (Phi-3/Phi-4),
    and Absolute-Position Transformers (GPT-2 / OPT).
    """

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
        layer_uses_rope: Optional[Sequence[bool]] = None,
        is_linear_layer: Optional[Sequence[bool]] = None,
        is_kv_shared_layer: Optional[Sequence[bool]] = None,
        layer_types: Optional[Sequence[Optional[str]]] = None,
        layer_head_dims: Optional[Sequence[int]] = None,
        layer_kv_heads: Optional[Sequence[int]] = None,
        pre_layers: Optional[List[Any]] = None,
        rotary_emb_module: Optional[nn.Module] = None,
        num_q_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        head_dim: int = 64,
        sliding_window: Optional[int] = None,
        revision_topic_threshold: float = 0.86,
        enable_landmark_paging: bool = True,
    ) -> None:
        if Cache is not object:
            try:
                super().__init__(layers=list(pre_layers) if pre_layers is not None else [])
            except TypeError:
                super().__init__()
        self.num_layers = num_layers
        self.sink_tokens = max(0, sink_tokens)
        self.page_tokens = max(8, page_tokens)
        self.local_window_tokens = max(self.page_tokens, local_window_tokens)
        self.top_k_pages = max(0, top_k_pages) if enable_landmark_paging else 0
        self.sub_protos_per_page = max(1, sub_protos_per_page)
        self.max_position_embeddings = max_position_embeddings
        self.uses_rope = uses_rope
        if layer_uses_rope is not None and len(layer_uses_rope) == num_layers:
            self._layer_uses_rope: List[bool] = [bool(x) for x in layer_uses_rope]
        else:
            self._layer_uses_rope = [bool(uses_rope)] * num_layers
        if is_linear_layer is not None and len(is_linear_layer) == num_layers:
            self._is_linear_layer: List[bool] = [bool(x) for x in is_linear_layer]
        else:
            self._is_linear_layer = [False] * num_layers
        if is_kv_shared_layer is not None and len(is_kv_shared_layer) == num_layers:
            self._is_kv_shared_layer: List[bool] = [bool(x) for x in is_kv_shared_layer]
        else:
            self._is_kv_shared_layer = [False] * num_layers
        self._is_passive_layer: List[bool] = [
            bool(lin or sh) for lin, sh in zip(self._is_linear_layer, self._is_kv_shared_layer)
        ]
        if layer_types is not None and len(layer_types) == num_layers:
            self._layer_types: List[Optional[str]] = list(layer_types)
        else:
            self._layer_types = [None] * num_layers
        if layer_head_dims is not None and len(layer_head_dims) == num_layers:
            self._layer_head_dims: List[int] = [int(d) for d in layer_head_dims]
        else:
            self._layer_head_dims = [int(head_dim)] * num_layers
        default_kvh = int(num_kv_heads or 1)
        if layer_kv_heads is not None and len(layer_kv_heads) == num_layers:
            self._layer_kv_heads: List[int] = [int(h) for h in layer_kv_heads]
        else:
            self._layer_kv_heads = [default_kvh] * num_layers

        kv_indices = [i for i, pas in enumerate(self._is_passive_layer) if not pas]
        self.kv_layer_indices: Tuple[int, ...] = tuple(kv_indices) if kv_indices else (0,)
        self._primary_kv_layer: int = self.kv_layer_indices[0]
        self._last_kv_layer: int = self.kv_layer_indices[-1]
        self.rotary_emb_module = rotary_emb_module
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self._has_sliding_attention = any(lt == "sliding_attention" for lt in self._layer_types)
        self.revision_topic_threshold = revision_topic_threshold
        self.enable_landmark_paging = enable_landmark_paging
        self._step_pos_ids: Optional[torch.LongTensor] = None

        # Prefer full_attention KV layers for semantic routing (e.g. Gemma 4 global layers, Qwen3.5 full_attention)
        full_kv = [i for i in self.kv_layer_indices if self._layer_types[i] in (None, "full_attention")]
        cand_kv = full_kv if full_kv else list(self.kv_layer_indices)
        n_kv = len(cand_kv)
        l_mid = cand_kv[max(0, n_kv // 2)]
        l_3q = cand_kv[max(0, (3 * n_kv) // 4)]
        l_top = cand_kv[max(0, n_kv - 2 if n_kv >= 2 else 0)]
        self.routing_layers: Tuple[int, ...] = tuple(sorted({l_mid, l_3q, l_top}))

        feat_dim = sum(self._layer_kv_heads[l] * self._layer_head_dims[l] * 2 for l in self.routing_layers)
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
        raw_cfg = model.config
        cfg = _safe_cfg_attr(raw_cfg, "text_config", None) or raw_cfg
        num_layers = int(
            _safe_cfg_attr(cfg, "num_hidden_layers", None)
            or _safe_cfg_attr(cfg, "n_layer", None)
            or _safe_cfg_attr(cfg, "num_layers", 12)
        )
        num_q_heads = int(
            _safe_cfg_attr(cfg, "num_attention_heads", None)
            or _safe_cfg_attr(cfg, "n_head", 12)
        )
        num_kv_heads = int(_safe_cfg_attr(cfg, "num_key_value_heads", None) or num_q_heads)
        hidden_size = int(_safe_cfg_attr(cfg, "hidden_size", None) or _safe_cfg_attr(cfg, "n_embd", 768))
        head_dim = int(_safe_cfg_attr(cfg, "head_dim", None) or (hidden_size // num_q_heads))
        max_pos = _safe_cfg_attr(cfg, "max_position_embeddings", None) or _safe_cfg_attr(cfg, "n_positions", None)

        # Detect rotary_emb module on inner backbone (`model.model.rotary_emb`, `model.model.language_model...`)
        rotary_mod = None
        inner_model = getattr(model, "model", None)
        for cand in (
            model,
            inner_model,
            getattr(model, "language_model", None),
            getattr(inner_model, "language_model", None) if inner_model is not None else None,
            getattr(model, "transformer", None),
            getattr(model, "gpt_neox", None),
        ):
            if cand is not None and hasattr(cand, "rotary_emb"):
                rotary_mod = getattr(cand, "rotary_emb")
                break
        uses_rope = rotary_mod is not None or hasattr(cfg, "rope_theta") or hasattr(cfg, "rope_parameters")

        # Detect hybrid linear-attention layers (Qwen3.5 GatedDeltaNet), KV-shared layers (Gemma 4),
        # per-layer head_dim/num_kv_heads (Gemma 4 `per_layer_config`), and per-layer RoPE vs NoPE
        layers_seq = cls._find_decoder_layers(model)
        layer_types_cfg = getattr(cfg, "layer_types", None)
        l_types_list: List[Optional[str]] = [
            (str(layer_types_cfg[i]) if (isinstance(layer_types_cfg, (list, tuple)) and i < len(layer_types_cfg)) else None)
            for i in range(num_layers)
        ]
        is_linear_flags: List[bool] = [lt == "linear_attention" for lt in l_types_list]
        pre_layers: Optional[List[Any]] = None
        if any(is_linear_flags):
            try:
                from transformers import DynamicCache as _HFDynamicCache
                pre_layers = list(_HFDynamicCache(config=cfg).layers)
            except Exception:
                pre_layers = None

        layer_rope_flags: List[bool] = []
        is_kv_shared_flags: List[bool] = []
        l_head_dims: List[int] = []
        l_kv_heads: List[int] = []
        no_rope_cfg = _safe_cfg_attr(cfg, "no_rope_layers", None)
        plc_obj = _safe_cfg_attr(cfg, "per_layer_config", None)

        for l_i in range(num_layers):
            attn_m = (
                (getattr(layers_seq[l_i], "self_attn", None) or getattr(layers_seq[l_i], "attn", None))
                if l_i < len(layers_seq)
                else None
            )
            kv_sh = bool(getattr(attn_m, "is_kv_shared_layer", False)) if attn_m is not None else False
            is_kv_shared_flags.append(kv_sh)

            lc_i = None
            if plc_obj is not None:
                try:
                    lc_i = plc_obj[l_i]
                except Exception:
                    lc_i = None

            cur_hd = int(
                (getattr(attn_m, "head_dim", None) if attn_m is not None else None)
                or (getattr(lc_i, "head_dim", None) if lc_i is not None else None)
                or head_dim
            )
            l_head_dims.append(cur_hd)

            if attn_m is not None and hasattr(attn_m, "k_proj") and getattr(attn_m, "k_proj") is not None:
                cur_kvh = max(1, int(attn_m.k_proj.out_features) // cur_hd)
            elif lc_i is not None and getattr(lc_i, "num_key_value_heads", None) is not None:
                cur_kvh = int(lc_i.num_key_value_heads)
            else:
                cur_kvh = int(num_kv_heads)
            l_kv_heads.append(cur_kvh)

            if is_linear_flags[l_i] or kv_sh:
                layer_rope_flags.append(False)
                continue
            flag = bool(uses_rope)
            if flag:
                if attn_m is not None and hasattr(attn_m, "use_rope"):
                    flag = bool(getattr(attn_m, "use_rope"))
                elif isinstance(no_rope_cfg, (list, tuple)) and l_i < len(no_rope_cfg):
                    flag = bool(no_rope_cfg[l_i])
            layer_rope_flags.append(flag)

        sliding_win_cfg = _safe_cfg_attr(cfg, "sliding_window", None)
        return cls(
            num_layers=num_layers,
            sink_tokens=sink_tokens,
            page_tokens=page_tokens,
            local_window_tokens=local_window_tokens,
            top_k_pages=top_k_pages,
            max_position_embeddings=int(max_pos) if max_pos is not None else None,
            uses_rope=uses_rope,
            layer_uses_rope=layer_rope_flags,
            is_linear_layer=is_linear_flags,
            is_kv_shared_layer=is_kv_shared_flags,
            layer_types=l_types_list,
            layer_head_dims=l_head_dims,
            layer_kv_heads=l_kv_heads,
            pre_layers=pre_layers,
            rotary_emb_module=rotary_mod,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            sliding_window=int(sliding_win_cfg) if sliding_win_cfg is not None else None,
            enable_landmark_paging=enable_landmark_paging,
        )

    @property
    def max_active_gpu_tokens(self) -> int:
        return self.sink_tokens + (self.top_k_pages * self.page_tokens) + self.local_window_tokens

    def _zone_len(self, t_list: List[Optional[torch.Tensor]], layer_idx: int = 0) -> int:
        t = t_list[layer_idx]
        return int(t.shape[-2]) if t is not None else 0

    def active_resident_tokens(self, layer_idx: Optional[int] = None) -> int:
        idx = self._primary_kv_layer if (layer_idx is None or (0 <= layer_idx < self.num_layers and self._is_passive_layer[layer_idx])) else layer_idx
        return (
            self._zone_len(self._sink_k_raw, idx)
            + self._zone_len(self._paged_k_raw, idx)
            + self._zone_len(self._local_k_raw, idx)
        )

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = self._primary_kv_layer if (layer_idx is None or (0 <= layer_idx < self.num_layers and self._is_passive_layer[layer_idx])) else layer_idx
        last_k = self._last_assembled_k[idx]
        if last_k is not None:
            return int(last_k.shape[-2])
        return self.active_resident_tokens(idx)

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self, layer_idx: Optional[int] = None) -> int:
        return -1

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> Tuple[int, int]:
        """`transformers >= 4.54 / 5.x` causal mask contract: returns `(kv_length, kv_offset)`."""
        q_len = int(query_length.shape[0]) if isinstance(query_length, torch.Tensor) else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_initialized(self) -> bool:
        return self.active_resident_tokens() > 0

    @property
    def is_croppable(self) -> bool:
        return False

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * self.num_layers

    @property
    def is_linear(self) -> List[bool]:
        return list(self._is_linear_layer)

    @property
    def is_dummy(self) -> List[bool]:
        return [bool(p) and not bool(l) for p, l in zip(self._is_passive_layer, self._is_linear_layer)]

    @property
    def batch_size(self) -> int:
        return 1 if self.active_resident_tokens() > 0 else -1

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
        layer_idx: int = 0,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.uses_rope or self.rotary_emb_module is None:
            return None
        l_type = self._layer_types[layer_idx] if 0 <= layer_idx < len(self._layer_types) else None
        with torch.no_grad():
            try:
                return self.rotary_emb_module(sample_tensor, position_ids)
            except TypeError:
                if l_type is not None:
                    return self.rotary_emb_module(sample_tensor, position_ids, l_type)
                raise
            except Exception:
                # 3D M-RoPE (`[3, B, L]`, e.g. Qwen3.5 multimodal rotary embedding)
                if position_ids.dim() == 2:
                    pos_3d = position_ids.unsqueeze(0).expand(3, position_ids.shape[0], position_ids.shape[1])
                    return self.rotary_emb_module(sample_tensor, pos_3d)
                raise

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

        if self._layer_uses_rope[layer_idx] and self.rotary_emb_module is not None:
            if use_virtual_contiguous_positions or not parts_pos:
                pos_ids = torch.arange(0, k_raw.shape[-2], device=k_raw.device, dtype=torch.long).unsqueeze(0)
            else:
                pos_ids = torch.cat(parts_pos, dim=-1)
            cos, sin = self._compute_rope_cos_sin(v_cat, pos_ids, layer_idx=layer_idx)  # type: ignore[misc]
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

        pos_out = torch.arange(start_p, start_p + incoming_seq_len, device=device, dtype=torch.long).unsqueeze(0)
        self._step_pos_ids = pos_out
        return pos_out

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
        # Hybrid sliding-attention models (e.g. Gemma 3 / Gemma 4 with 28/35 `sliding_attention` layers at
        # `sliding_window=512, rope_theta=10000`) never saw relative RoPE distances `> sliding_window` in
        # their sliding layers during pretraining. Once tokens are evicted past `sliding_window`, contiguous
        # virtual positions `[0 .. L_active - 1]` keep all active zones inside the trained RoPE horizon!
        if self._has_sliding_attention and self.sliding_window is not None:
            if len(self.landmark_pages) > 0 or (self.total_seen_tokens + incoming_seq_len) > self.sliding_window:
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
        *args: Any,
        **extra_kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Standard HuggingFace `Cache.update` hook called inside every attention layer
        (supports `transformers 4.x` `cache_kwargs=...`, `5.0-5.20` positional, and `5.27+` `kwargs=kwargs`).
        1. Un-rotates incoming `key_states` using `cos`/`sin` to store canonical pre-RoPE keys.
        2. Appends new tokens to Zone 3 (Local Window) — or Zone 1 (Sink) during initial bootstrap.
        3. Returns `[active_past_K, current_K]` matching `_update_causal_mask` 100% column-for-column.
        """
        seq_new = int(key_states.shape[-2])
        past_k = self._last_assembled_k[layer_idx]
        past_v = self._last_assembled_v[layer_idx]

        # Recover canonical un-rotated Key states for position-agnostic Landmark storage
        eff_kwargs = cache_kwargs
        if not eff_kwargs and extra_kwargs:
            nested = extra_kwargs.get("kwargs")
            eff_kwargs = nested if isinstance(nested, dict) else extra_kwargs
        cos = eff_kwargs.get("cos") if isinstance(eff_kwargs, dict) else None
        sin = eff_kwargs.get("sin") if isinstance(eff_kwargs, dict) else None
        if self._layer_uses_rope[layer_idx]:
            if (cos is None or sin is None) and self.rotary_emb_module is not None and self._step_pos_ids is not None:
                step_pos = self._step_pos_ids
                if step_pos.shape[-1] == seq_new:
                    ro_out = self._compute_rope_cos_sin(value_states, step_pos.to(value_states.device), layer_idx=layer_idx)
                    if ro_out is not None:
                        cos, sin = ro_out
            if cos is not None and sin is not None:
                k_unrot = apply_rope_inverse(key_states.detach(), cos.detach(), sin.detach())
            else:
                k_unrot = key_states.detach()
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
            if layer_idx == self._last_kv_layer:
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
            if layer_idx == self._last_kv_layer:
                new_l_pos = torch.arange(
                    global_start + take_s, global_start + seq_new, device=key_states.device, dtype=torch.long
                ).unsqueeze(0)
                self._local_pos = new_l_pos if self._local_pos is None else torch.cat([self._local_pos, new_l_pos], dim=-1)

        out_k = key_states if past_k is None else torch.cat([past_k, key_states], dim=-2)
        out_v = value_states if past_v is None else torch.cat([past_v, value_states], dim=-2)

        self._last_assembled_k[layer_idx] = out_k
        self._last_assembled_v[layer_idx] = out_v

        if layer_idx == self._last_kv_layer:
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
        p_kv = self._primary_kv_layer
        while self._zone_len(self._local_k_raw, p_kv) > self.local_window_tokens:
            evict_len = min(self.page_tokens, self._zone_len(self._local_k_raw, p_kv) - (self.local_window_tokens - self.page_tokens))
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
                if self._is_passive_layer[l_idx]:
                    layer_kv_cpu.append((torch.empty(0), torch.empty(0)))
                    continue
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

            l_hd = self._layer_head_dims[l_idx]
            l_kvh = self._layer_kv_heads[l_idx]

            if hasattr(attn_mod, "q_proj") and hasattr(attn_mod, "k_proj"):
                # Capture already-computed linear projection outputs directly (zero redundant GEMMs, kwargs-safe!)
                # Supports Qwen3/Qwen3.5/Gemma4 `q_norm`/`k_norm`, Qwen3.5 gated 2x `q_proj`, Gemma4 `v_proj=None` (`k==v`), and Llama4 `qk_norm`!
                has_v_proj = hasattr(attn_mod, "v_proj") and getattr(attn_mod, "v_proj") is not None

                def _make_q_hook(layer_i: int, amod: nn.Module = attn_mod, hd: int = l_hd):
                    def _q_hook(_m, _inp, out):
                        bsz, qlen, out_d = out.shape
                        nq = self.num_q_heads or max(1, out_d // hd)
                        if out_d == 2 * nq * hd:
                            q, _ = torch.chunk(out.view(bsz, qlen, nq, hd * 2), 2, dim=-1)
                        else:
                            q = out.view(bsz, qlen, nq, hd)
                        if hasattr(amod, "q_norm") and getattr(amod, "q_norm") is not None:
                            q = amod.q_norm(q)
                        elif hasattr(amod, "qk_norm") and getattr(amod, "qk_norm") is not None and getattr(amod, "use_rope", True):
                            q = amod.qk_norm(q)
                        captured_q[layer_i] = q.transpose(1, 2)[0].detach().float().cpu()
                    return _q_hook

                def _make_k_hook(layer_i: int, amod: nn.Module = attn_mod, hd: int = l_hd, kvh: int = l_kvh, k_eq_v: bool = not has_v_proj):
                    def _k_hook(_m, _inp, out):
                        bsz, qlen, _ = out.shape
                        k_raw_proj = out.view(bsz, qlen, kvh, hd)
                        if k_eq_v:
                            v_est = amod.v_norm(k_raw_proj) if (hasattr(amod, "v_norm") and getattr(amod, "v_norm") is not None) else k_raw_proj
                            captured_v_mean[layer_i] = v_est.transpose(1, 2)[0].detach().float().mean(dim=1).reshape(-1).cpu()
                        k = k_raw_proj
                        if hasattr(amod, "k_norm") and getattr(amod, "k_norm") is not None:
                            k = amod.k_norm(k)
                        elif hasattr(amod, "qk_norm") and getattr(amod, "qk_norm") is not None and getattr(amod, "use_rope", True):
                            k = amod.qk_norm(k)
                        captured_k_seq[layer_i] = k.transpose(1, 2)[0].detach().float().cpu()
                    return _k_hook

                def _make_v_hook(layer_i: int, amod: nn.Module = attn_mod, hd: int = l_hd, kvh: int = l_kvh):
                    def _v_hook(_m, _inp, out):
                        bsz, qlen, _ = out.shape
                        v = out.view(bsz, qlen, kvh, hd)
                        if hasattr(amod, "v_norm") and getattr(amod, "v_norm") is not None:
                            v = amod.v_norm(v)
                        captured_v_mean[layer_i] = v.transpose(1, 2)[0].detach().float().mean(dim=1).reshape(-1).cpu()
                    return _v_hook

                handles.append(attn_mod.q_proj.register_forward_hook(_make_q_hook(l_idx)))
                handles.append(attn_mod.k_proj.register_forward_hook(_make_k_hook(l_idx)))
                if has_v_proj:
                    handles.append(attn_mod.v_proj.register_forward_hook(_make_v_hook(l_idx)))
            elif hasattr(attn_mod, "qkv_proj"):
                # Microsoft Phi-3 / Phi-4-mini fused `qkv_proj` (`[q_dim, kv_dim, kv_dim]`)
                def _make_qkv_hook(layer_i: int, amod: nn.Module = attn_mod):
                    def _hook(_mod, _inp, out):
                        bsz, qlen, _ = out.shape
                        nq = self.num_q_heads or 1
                        nkv = self.num_kv_heads or nq
                        dh = self.head_dim
                        q_end = nq * dh
                        k_end = q_end + nkv * dh
                        qt = out[..., :q_end].view(bsz, qlen, nq, dh)
                        kt = out[..., q_end:k_end].view(bsz, qlen, nkv, dh)
                        vt = out[..., k_end : k_end + nkv * dh].view(bsz, qlen, nkv, dh)
                        if hasattr(amod, "q_norm") and getattr(amod, "q_norm") is not None:
                            qt = amod.q_norm(qt)
                        if hasattr(amod, "k_norm") and getattr(amod, "k_norm") is not None:
                            kt = amod.k_norm(kt)
                        captured_q[layer_i] = qt.transpose(1, 2)[0].detach().float().cpu()
                        captured_k_seq[layer_i] = kt.transpose(1, 2)[0].detach().float().cpu()
                        captured_v_mean[layer_i] = vt.transpose(1, 2)[0].detach().float().mean(dim=1).reshape(-1).cpu()
                    return _hook
                handles.append(attn_mod.qkv_proj.register_forward_hook(_make_qkv_hook(l_idx)))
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
            l_hd_cur = self._layer_head_dims[l_idx]
            kp_centered = F.normalize(all_raw_kp - layer_key_mean[l_idx].view(1, 1, -1, l_hd_cur), p=2, dim=-1, eps=1e-8)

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
        p_kv = self._primary_kv_layer
        ref_t = self._sink_v[p_kv] if self._sink_v[p_kv] is not None else self._local_v[p_kv]
        target_dtype = ref_t.dtype if ref_t is not None else torch.float16

        for l_idx in range(self.num_layers):
            if self._is_passive_layer[l_idx]:
                self._paged_k_raw[l_idx] = None
                self._paged_v[l_idx] = None
                continue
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
            ("model", "language_model", "layers"),
            ("language_model", "model", "layers"),
            ("language_model", "layers"),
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
        fwd_sig = inspect.signature(model.forward)
        fwd_params = fwd_sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params.values())
        pkv_ann = str(fwd_params.get("past_key_values", "")) + str(fwd_params.get("cache", ""))
        self._cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"
        # Detect whether model uses modern `Cache` (`transformers 4.x` `cache_position`, or `transformers 5.x` `cache` / `Cache` annotation / `**kwargs` RoPE models)
        self.accepts_cache_object = (
            ("cache" in fwd_params)
            or ("cache_position" in fwd_params)
            or ("Cache" in pkv_ann)
            or (has_var_kw and self.memory.uses_rope)
        )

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
                    use_cache=True,
                    **{self._cache_kwarg: self.memory},
                )
            else:
                legacy_past = self.memory.to_legacy_tuple()
                out = self.model(
                    input_ids=chunk,
                    position_ids=pos_ids,
                    use_cache=True,
                    **{self._cache_kwarg: legacy_past},
                )
                present_leg = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                self._ingest_from_legacy_present(present_leg, c_len, device=device)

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
        out = self.model(input_ids=all_ids, position_ids=pos_ids, use_cache=True, **{self._cache_kwarg: None})
        present = getattr(out, "cache", None) or getattr(out, "past_key_values", None)

        for l_idx in range(self.memory.num_layers):
            if hasattr(present, "layers") and l_idx < len(present.layers):
                kf = present.layers[l_idx].keys
                vf = present.layers[l_idx].values
            elif hasattr(present, "key_cache") and hasattr(present, "value_cache"):
                kf = present.key_cache[l_idx]
                vf = present.value_cache[l_idx]
            else:
                kf, vf = present[l_idx]
            assert kf is not None and vf is not None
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

        # Snapshot Zone 1, Zone 3, and any Hybrid LinearAttention recurrent states so probing never mutates base memory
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
        saved_linear_states: Dict[int, Tuple[Dict[int, Optional[torch.Tensor]], Dict[int, Optional[torch.Tensor]], Dict[int, bool], Dict[int, bool], Dict[int, bool]]] = {}
        for l_i, is_lin in enumerate(self.memory._is_linear_layer):
            if is_lin and hasattr(self.memory, "layers") and l_i < len(self.memory.layers):
                lin_obj = self.memory.layers[l_i]
                saved_linear_states[l_i] = (
                    {k: (v.clone() if v is not None else None) for k, v in lin_obj.conv_states.items()},
                    {k: (v.clone() if v is not None else None) for k, v in lin_obj.recurrent_states.items()},
                    dict(lin_obj.is_conv_states_initialized),
                    dict(lin_obj.is_recurrent_states_initialized),
                    dict(lin_obj.has_previous_state),
                )

        try:
            eos_set = _resolve_model_eos_set(self.model, eos_token_id)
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
                    act_before = self.memory.active_resident_tokens()
                    cache_pos = torch.arange(act_before, act_before + c_len, device=device, dtype=torch.long)
                    out = self.model(
                        input_ids=cur_input,
                        position_ids=pos_ids,
                        cache_position=cache_pos,
                        use_cache=True,
                        **{self._cache_kwarg: self.memory},
                    )
                else:
                    legacy_past = self.memory.to_legacy_tuple()
                    out = self.model(
                        input_ids=cur_input,
                        position_ids=pos_ids,
                        use_cache=True,
                        **{self._cache_kwarg: legacy_past},
                    )
                    present_leg = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                    self._ingest_from_legacy_present(present_leg, c_len, device=device)

                next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
                generated.append(next_tok)
                if next_tok in eos_set:
                    break
                cur_input = torch.tensor([[next_tok]], device=device, dtype=torch.long)

            gen_tensor = torch.tensor([generated], device=device, dtype=torch.long)
            telemetry = {
                "paged_landmark_ids": paged_ids,
                "active_gpu_tokens_during_decode": self.memory.active_resident_tokens(),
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
            for l_i, snap in saved_linear_states.items():
                lin_obj = self.memory.layers[l_i]
                lin_obj.conv_states = snap[0]
                lin_obj.recurrent_states = snap[1]
                lin_obj.is_conv_states_initialized = snap[2]
                lin_obj.is_recurrent_states_initialized = snap[3]
                lin_obj.has_previous_state = snap[4]
            self.memory.clear_paged_landmarks()


# ==============================================================================
# PARADIGMS 2B & 3 — PURE SSM (`Mamba-2` / `RWKV`) & DIFFUSION LLM (`Sigma` / `LLaDA` / `Dream`)
# ==============================================================================


@dataclass
class HiddenLandmarkPage:
    """Paradigm-agnostic episodic landmark block for Pure SSMs & Bidirectional Diffusion LLMs."""

    page_id: int
    start_pos: int
    end_pos: int
    num_tokens: int
    sha256_digest: str
    token_ids_cpu: torch.LongTensor  # `[1, P]`
    # Routing sub-span prototypes: dict[layer_idx -> `[R_sub, D_proj]` float32]
    routing_sub_protos: Dict[int, torch.Tensor]
    topic_vec: torch.Tensor
    manifold_vec: torch.Tensor
    superseded_by: Optional[int] = None


class HiddenStateISOMR2Bank:
    """
    Paradigm-agnostic ISOM-R2 Episodic Landmark Bank operating directly on deep hidden
    trajectories `H^{(l)} in R^{L x D}` (requires ZERO attention `Q/K/V` projections!).
    Powers both:
      - `ISOMR2SSMMemoryStreamer` (Pure State-Space Models: Mamba-2, Mamba, FalconMamba, RWKV)
      - `ISOMR2DiffusionLLMStreamer` (Iterative Bidirectional Diffusion LLMs: Sigma, LLaDA, Dream, DiffusionGemma)
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        sink_tokens: int = 16,
        page_tokens: int = 64,
        local_window_tokens: int = 240,
        top_k_pages: int = 4,
        sub_protos_per_page: int = 8,
        proj_dim: int = 192,
        manifold_dim: int = 32,
        revision_topic_threshold: float = 0.88,
        seed: int = 2026,
    ) -> None:
        self.num_layers = max(1, num_layers)
        self.hidden_size = hidden_size
        self.sink_tokens = max(0, sink_tokens)
        self.page_tokens = max(8, page_tokens)
        self.local_window_tokens = max(self.page_tokens, local_window_tokens)
        self.top_k_pages = max(0, top_k_pages)
        self.sub_protos_per_page = max(1, sub_protos_per_page)
        self.proj_dim = min(proj_dim, hidden_size)
        self.revision_topic_threshold = revision_topic_threshold

        # Select 3 deep semantic layers (1-indexed into `output_hidden_states`, where 0 is embeddings)
        l_mid = max(1, self.num_layers // 2)
        l_3q = max(1, (3 * self.num_layers) // 4)
        l_top = max(1, self.num_layers)
        self.routing_layers: Tuple[int, ...] = tuple(sorted({l_mid, l_3q, l_top}))

        gen = torch.Generator()
        gen.manual_seed(seed)
        raw_p = torch.randn(hidden_size, self.proj_dim, generator=gen)
        q_orth, _ = torch.linalg.qr(raw_p)
        self._orth_basis = q_orth[:, : self.proj_dim].contiguous()  # `[D, D_proj]` float32

        self.cayley = DifferentiableCayleyManifold(
            input_dim=len(self.routing_layers) * self.proj_dim,
            manifold_dim=manifold_dim,
            seed=seed,
        )

        self.sink_ids_cpu: Optional[torch.LongTensor] = None
        self._local_ids_cpu: Optional[torch.LongTensor] = None
        self._local_hidden_cpu: Dict[int, torch.Tensor] = {}  # `layer_idx -> [L_loc, D_proj]`
        self._local_start_pos: int = 0
        self.total_seen_tokens: int = 0

        self.landmark_pages: List[HiddenLandmarkPage] = []
        self._radix_digests: Dict[str, int] = {}
        self.radix_dedup_hits: int = 0

    def _project_hidden(self, h_tensor: torch.Tensor) -> torch.Tensor:
        """Projects `[1, L, D]` hidden states onto isometric `R^{L x D_proj}` subspace on CPU."""
        hf = h_tensor[0].detach().float().cpu()
        return hf @ self._orth_basis

    def append_chunk_and_evict(
        self,
        chunk_ids: torch.LongTensor,
        hidden_states: Sequence[torch.Tensor],
    ) -> int:
        ids_cpu = chunk_ids.detach().cpu()
        seq_new = int(ids_cpu.shape[1])
        cur_s = int(self.sink_ids_cpu.shape[1]) if self.sink_ids_cpu is not None else 0
        need_s = max(0, self.sink_tokens - cur_s)
        take_s = min(need_s, seq_new)

        if take_s > 0:
            s_part = ids_cpu[:, :take_s]
            self.sink_ids_cpu = s_part if self.sink_ids_cpu is None else torch.cat([self.sink_ids_cpu, s_part], dim=1)

        if take_s < seq_new:
            l_ids = ids_cpu[:, take_s:]
            if self._local_ids_cpu is None:
                self._local_start_pos = self.total_seen_tokens + take_s
                self._local_ids_cpu = l_ids
            else:
                self._local_ids_cpu = torch.cat([self._local_ids_cpu, l_ids], dim=1)

            for l_idx in self.routing_layers:
                h_idx = min(l_idx, len(hidden_states) - 1)
                proj_h = self._project_hidden(hidden_states[h_idx][:, take_s:, :])  # `[L_rem, D_proj]`
                self._local_hidden_cpu[l_idx] = (
                    proj_h
                    if l_idx not in self._local_hidden_cpu
                    else torch.cat([self._local_hidden_cpu[l_idx], proj_h], dim=0)
                )

        self.total_seen_tokens += seq_new
        return self._evict_overflow_pages()

    def _evict_overflow_pages(self) -> int:
        created = 0
        while self._local_ids_cpu is not None and int(self._local_ids_cpu.shape[1]) > self.local_window_tokens:
            cur_len = int(self._local_ids_cpu.shape[1])
            evict_len = min(self.page_tokens, cur_len - (self.local_window_tokens - self.page_tokens))
            if evict_len <= 0:
                break

            ev_ids = self._local_ids_cpu[:, :evict_len].contiguous()
            self._local_ids_cpu = self._local_ids_cpu[:, evict_len:].contiguous()
            start_pos = self._local_start_pos
            end_pos = start_pos + evict_len
            self._local_start_pos = end_pos

            raw_bytes = ",".join(str(int(t)) for t in ev_ids[0].tolist()).encode("utf-8")
            digest = hashlib.sha256(raw_bytes).hexdigest()

            protos: Dict[int, torch.Tensor] = {}
            feat_parts: List[torch.Tensor] = []
            topic_parts: List[torch.Tensor] = []

            for l_idx in self.routing_layers:
                h_full = self._local_hidden_cpu[l_idx]
                h_ev = h_full[:evict_len, :].contiguous()
                self._local_hidden_cpu[l_idx] = h_full[evict_len:, :].contiguous()

                r_bins = min(self.sub_protos_per_page, evict_len)
                splits = torch.chunk(h_ev, r_bins, dim=0)
                sub_vecs = []
                for sp in splits:
                    peak_i = int(sp.norm(dim=-1).argmax().item())
                    sub_vecs.append(0.65 * sp[peak_i] + 0.35 * sp.mean(dim=0))
                sub_stack = torch.stack(sub_vecs, dim=0)  # `[R_sub, D_proj]`
                protos[l_idx] = sub_stack

                feat_parts.append(h_ev.mean(dim=0))
                peak_sub = sub_stack[int(sub_stack.norm(dim=-1).argmax().item())]
                topic_parts.append(peak_sub)

            if digest in self._radix_digests:
                old_pid = self._radix_digests[digest]
                self.landmark_pages[old_pid].end_pos = end_pos
                self.radix_dedup_hits += 1
                continue

            flat_feat = torch.cat(feat_parts, dim=0)
            topic_vec = F.normalize(torch.cat(topic_parts, dim=0), p=2, dim=0, eps=1e-8)
            with torch.no_grad():
                m_vec = self.cayley(flat_feat.unsqueeze(0), token_offset=float(start_pos)).squeeze(0).cpu()

            pid = len(self.landmark_pages)
            for prev_pg in self.landmark_pages:
                if prev_pg.superseded_by is None:
                    if float(torch.dot(prev_pg.topic_vec, topic_vec).item()) >= self.revision_topic_threshold:
                        prev_pg.superseded_by = pid

            self.landmark_pages.append(
                HiddenLandmarkPage(
                    page_id=pid,
                    start_pos=start_pos,
                    end_pos=end_pos,
                    num_tokens=evict_len,
                    sha256_digest=digest,
                    token_ids_cpu=ev_ids,
                    routing_sub_protos=protos,
                    topic_vec=topic_vec,
                    manifold_vec=m_vec,
                )
            )
            self._radix_digests[digest] = pid
            created += 1
        return created

    @torch.no_grad()
    def route_query_hidden(self, query_hidden_states: Sequence[torch.Tensor]) -> List[int]:
        """
        Scores all offloaded pages against `query_hidden_states` using All-but-the-Top centering,
        Symmetric Non-Negative CSLS + L2-Energy Pooling, SO(32) Cayley phase resonance, and
        Directional Sub-Span Seam Pairing (`(p, p+-1)`).
        """
        n_pages = len(self.landmark_pages)
        if self.top_k_pages <= 0 or n_pages == 0:
            return []

        q_proj_by_layer: Dict[int, torch.Tensor] = {}
        feat_parts: List[torch.Tensor] = []
        for l_idx in self.routing_layers:
            h_idx = min(l_idx, len(query_hidden_states) - 1)
            qp = self._project_hidden(query_hidden_states[h_idx])  # `[L_q, D_proj]`
            feat_parts.append(qp.mean(dim=0))
            q_proj_by_layer[l_idx] = qp[1:, :] if qp.shape[0] > 2 else qp

        q_mvec = self.cayley(torch.cat(feat_parts, dim=0).unsqueeze(0), token_offset=float(self.total_seen_tokens)).squeeze(0).cpu()
        l_q_len = int(next(iter(q_proj_by_layer.values())).shape[0])
        r_sub_dim = int(self.landmark_pages[0].routing_sub_protos[self.routing_layers[0]].shape[0])

        sim_matrix = torch.zeros((n_pages, l_q_len), dtype=torch.float32)
        intrinsic_hubness = torch.zeros((n_pages,), dtype=torch.float32)
        sub_tensor: Optional[torch.Tensor] = (
            torch.zeros((n_pages, l_q_len, r_sub_dim), dtype=torch.float32)
            if all(pg.routing_sub_protos[l_i].shape[0] == r_sub_dim for pg in self.landmark_pages for l_i in self.routing_layers)
            else None
        )

        for l_idx, qp in q_proj_by_layer.items():
            all_p = torch.stack([pg.routing_sub_protos[l_idx] for pg in self.landmark_pages], dim=0)  # `[N_pages, R_sub, D_proj]`
            mean_vec = all_p.mean(dim=(0, 1), keepdim=True) if n_pages >= 2 else torch.zeros((1, 1, self.proj_dim))
            p_cent = F.normalize(all_p - mean_vec, p=2, dim=-1, eps=1e-8)
            q_cent = F.normalize(qp - mean_vec.squeeze(0), p=2, dim=-1, eps=1e-8)

            if n_pages >= 4:
                pm = F.normalize(p_cent.mean(dim=1), p=2, dim=-1, eps=1e-8)
                pp = pm @ pm.T
                pp.fill_diagonal_(-1.0)
                intrinsic_hubness += pp.topk(min(n_pages - 1, 6), dim=-1).values.mean(dim=-1)

            sub_sim = torch.einsum("ld,prd->plr", q_cent, p_cent)  # `[N_pages, L_q, R_sub]`
            sim_matrix += sub_sim.max(dim=-1).values
            if sub_tensor is not None:
                sub_tensor += sub_sim

        if n_pages >= 4 and l_q_len >= 1:
            top_m = min(n_pages, 8)
            start_r = min(2, top_m - 1)
            col_bg = sim_matrix.topk(top_m, dim=0).values[start_r:, :].mean(dim=0, keepdim=True)
            hub_ex = F.relu(intrinsic_hubness - intrinsic_hubness.median()).unsqueeze(1)
            thresh = col_bg + 0.35 * hub_ex
            w_mat = F.relu(sim_matrix - thresh)
            w_sub = F.relu(sub_tensor - thresh.unsqueeze(-1)) if sub_tensor is not None else None
        else:
            w_mat = F.relu(sim_matrix)
            w_sub = F.relu(sub_tensor) if sub_tensor is not None else None

        page_res = torch.sqrt((w_mat ** 2).sum(dim=-1) + 1e-12)
        sub_prof = torch.sqrt((w_sub ** 2).sum(dim=1) + 1e-12) if w_sub is not None else None

        raw_scores: List[float] = []
        scores: List[Tuple[float, int]] = []
        for idx, pg in enumerate(self.landmark_pages):
            lie_sim = float(torch.dot(q_mvec, pg.manifold_vec).item())
            recency = 0.025 * (float(idx) / float(max(1, n_pages)))
            rev_b = (-0.04 + 0.5 * recency) if pg.superseded_by is not None else recency
            sc = float(page_res[idx].item()) + 0.06 * lie_sim + rev_b
            raw_scores.append(sc)
            scores.append((sc, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        budget = min(self.top_k_pages, len(scores))
        chosen_set: set[int] = set()
        for _, p in scores:
            if len(chosen_set) >= budget:
                break
            was_new = p not in chosen_set
            chosen_set.add(p)
            if not was_new or len(chosen_set) >= budget or n_pages < 2:
                continue
            partner: Optional[int] = None
            if sub_prof is not None and r_sub_dim >= 4:
                r_mid = r_sub_dim // 2
                h_pk = float(sub_prof[p, :r_mid].max().item())
                t_pk = float(sub_prof[p, r_mid:].max().item())
                a_nxt = raw_scores[p + 1] if (p + 1) < n_pages else -1e9
                a_prv = raw_scores[p - 1] if (p - 1) >= 0 else -1e9
                if (p + 1) < n_pages and (p == 0 or (t_pk + 0.25 * a_nxt + 0.015) >= (h_pk + 0.25 * a_prv)):
                    partner = p + 1
                elif (p - 1) >= 0:
                    partner = p - 1
            else:
                partner = (p + 1) if (p + 1) < n_pages else (p - 1 if p > 0 else None)
            if partner is not None and partner not in chosen_set and len(chosen_set) < budget:
                chosen_set.add(partner)

        return sorted(chosen_set)

    def cpu_landmark_bytes(self) -> int:
        total = 0
        for pg in self.landmark_pages:
            total += pg.token_ids_cpu.numel() * pg.token_ids_cpu.element_size()
            for t in pg.routing_sub_protos.values():
                total += t.numel() * t.element_size()
        return total


def _find_decoder_block_list(model: nn.Module) -> Optional[nn.ModuleList]:
    """Locates the backbone's sequential `nn.ModuleList` of layers/blocks for hook-based hidden trajectory capture."""
    for path in (
        ("encoder", "layers"),
        ("model", "layers"),
        ("model", "transformer", "blocks"),
        ("transformer", "blocks"),
        ("transformer", "h"),
        ("backbone", "layers"),
        ("layers",),
    ):
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    for mod in model.modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2:
            return mod
    return None


@torch.no_grad()
def _extract_model_hidden_trajectory(model: nn.Module, chunk: torch.LongTensor) -> Sequence[torch.Tensor]:
    """
    Universal hidden-state trajectory extractor for Pure SSMs, Discrete Masked Diffusion LLMs
    (`LLaDA`, `Dream`), and Continuous Gaussian Block-Diffusion LLMs (`Nemotron-Labs-Sigma`).
    """
    import inspect

    device = chunk.device
    # 1. Special fast-path for NVIDIA Nemotron-Labs-Sigma (`forward()` raises NotImplementedError; clean backbone is `model.encoder`)
    encoder = getattr(model, "encoder", None)
    if (
        encoder is not None
        and hasattr(encoder, "embed_tokens")
        and hasattr(encoder, "layers")
        and "sigma" in type(model).__name__.lower()
    ):
        b, length = chunk.shape
        pos_1d = torch.arange(length, device=device, dtype=torch.long)
        pos_2d = pos_1d.unsqueeze(0).expand(b, -1)
        mask = (pos_1d[None, :, None] >= pos_1d[None, None, :]).unsqueeze(1)
        embeds = encoder.embed_tokens(chunk)
        captured: List[torch.Tensor] = [embeds.detach()]
        handles = [
            lyr.register_forward_hook(
                lambda _m, _inp, out: captured.append((out[0] if isinstance(out, tuple) else out).detach())
            )
            for lyr in encoder.layers
        ]
        try:
            encoder(
                embeds,
                position_ids=pos_2d,
                storage_positions=pos_1d,
                attn_mask=mask,
                cache=None,
                cache_mode="read",
            )
        finally:
            for h in handles:
                h.remove()
        return captured

    # 2. Standard HuggingFace / trust_remote_code forward pass with signature inspection + block-hook fallback
    sig_params = inspect.signature(model.forward).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    kw: Dict[str, Any] = {"input_ids": chunk}
    if "use_cache" in sig_params or accepts_varkw:
        kw["use_cache"] = False
    if "output_hidden_states" in sig_params or accepts_varkw:
        kw["output_hidden_states"] = True

    hook_states: List[torch.Tensor] = []
    handles = []
    blocks = _find_decoder_block_list(model)

    def _capture_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
        t = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(t, torch.Tensor):
            hook_states.append(t.detach())

    if blocks is not None:
        handles = [b_mod.register_forward_hook(_capture_hook) for b_mod in blocks]
    try:
        out = model(**kw)
    except (TypeError, NotImplementedError):
        out = model(input_ids=chunk)
    finally:
        for h in handles:
            h.remove()

    hs = getattr(out, "hidden_states", None)
    if hs is not None and len(hs) > 0:
        return hs
    if hook_states:
        return hook_states
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return [logits.detach()]
    raise RuntimeError(f"Could not extract hidden trajectory from model `{type(model).__name__}`.")


class ISOMR2SSMMemoryStreamer:
    """
    Pure State-Space Model (`Mamba`, `Mamba-2`, `FalconMamba`, `RWKV`) ISOM-R2 Episodic Adapter.
    Preserves strictly O(1) GPU recurrent state (`conv_states` + `ssm_states`) while eliminating
    exponential long-horizon recurrent forgetting via non-destructive Copy-on-Write State Refocusing.
    """

    def __init__(
        self,
        model: nn.Module,
        sink_tokens: int = 16,
        page_tokens: int = 64,
        local_window_tokens: int = 240,
        top_k_pages: int = 4,
        enable_landmark_refocusing: bool = True,
    ) -> None:
        self.model = model
        cfg = getattr(model.config, "text_config", None) or model.config
        num_layers = int(
            _safe_cfg_attr(cfg, "num_hidden_layers")
            or _safe_cfg_attr(cfg, "n_layers")
            or _safe_cfg_attr(cfg, "n_layer", 24)
        )
        hidden_size = int(
            _safe_cfg_attr(cfg, "hidden_size")
            or _safe_cfg_attr(cfg, "d_model", 768)
        )
        self.enable_landmark_refocusing = enable_landmark_refocusing
        self.bank = HiddenStateISOMR2Bank(
            num_layers=num_layers,
            hidden_size=hidden_size,
            sink_tokens=sink_tokens,
            page_tokens=page_tokens,
            local_window_tokens=local_window_tokens,
            top_k_pages=(top_k_pages if enable_landmark_refocusing else 0),
        )
        import inspect
        fwd_params = inspect.signature(model.forward).parameters
        if "cache" in fwd_params:
            self._cache_kwarg = "cache"
        elif "cache_params" in fwd_params:
            self._cache_kwarg = "cache_params"
        else:
            self._cache_kwarg = "past_key_values"
        self._accepts_cache_pos = "cache_position" in fwd_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params.values()
        )
        self.ssm_cache: Any = None

    def _ssm_gpu_bytes(self) -> int:
        if self.ssm_cache is None:
            return 0
        total = 0
        if hasattr(self.ssm_cache, "layers"):
            for lyr in self.ssm_cache.layers:
                for attr in ("conv_states", "recurrent_states", "ssm_states"):
                    st = getattr(lyr, attr, None)
                    if isinstance(st, dict):
                        for v in st.values():
                            if isinstance(v, torch.Tensor) and v.is_cuda:
                                total += v.numel() * v.element_size()
                    elif isinstance(st, torch.Tensor) and st.is_cuda:
                        total += st.numel() * st.element_size()
        else:
            for attr in ("conv_states", "ssm_states"):
                st = getattr(self.ssm_cache, attr, None)
                if isinstance(st, torch.Tensor) and st.is_cuda:
                    total += st.numel() * st.element_size()
                elif isinstance(st, (list, tuple)):
                    for v in st:
                        if isinstance(v, torch.Tensor) and v.is_cuda:
                            total += v.numel() * v.element_size()
                elif isinstance(st, dict):
                    for v in st.values():
                        if isinstance(v, torch.Tensor) and v.is_cuda:
                            total += v.numel() * v.element_size()
        return total

    def _snapshot_ssm_cache(self) -> Any:
        import copy
        if self.ssm_cache is None:
            return None
        if hasattr(self.ssm_cache, "layers"):
            snaps = []
            for lyr in self.ssm_cache.layers:
                cs = {k: (v.clone() if v is not None else None) for k, v in getattr(lyr, "conv_states", {}).items()}
                rs = {k: (v.clone() if v is not None else None) for k, v in getattr(lyr, "recurrent_states", {}).items()}
                snaps.append(
                    (
                        cs,
                        rs,
                        dict(getattr(lyr, "is_conv_states_initialized", {})),
                        dict(getattr(lyr, "is_recurrent_states_initialized", {})),
                        dict(getattr(lyr, "has_previous_state", {})),
                    )
                )
            return ("layers_v5", snaps)
        return ("deepcopy_v4", copy.deepcopy(self.ssm_cache))

    def _restore_ssm_cache(self, snap: Any) -> None:
        if snap is None:
            return
        kind, payload = snap
        if kind == "layers_v5":
            for lyr, s in zip(self.ssm_cache.layers, payload):
                lyr.conv_states = s[0]
                lyr.recurrent_states = s[1]
                lyr.is_conv_states_initialized = s[2]
                lyr.is_recurrent_states_initialized = s[3]
                lyr.has_previous_state = s[4]
        else:
            self.ssm_cache = payload

    @torch.no_grad()
    def ingest_stream(
        self,
        input_ids: torch.LongTensor,
        chunk_size: int = 256,
        compute_nll: bool = False,
    ) -> Dict[str, Any]:
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        total_len = int(input_ids.shape[1])
        nll_sum = 0.0
        nll_cnt = 0
        prev_last: Optional[torch.Tensor] = None

        for pos in range(0, total_len, chunk_size):
            chunk = input_ids[:, pos : min(total_len, pos + chunk_size)]
            c_len = int(chunk.shape[1])
            kw: Dict[str, Any] = {
                "input_ids": chunk,
                self._cache_kwarg: self.ssm_cache,
                "use_cache": True,
                "output_hidden_states": True,
            }
            if self.ssm_cache is not None and self._accepts_cache_pos:
                kw["cache_position"] = torch.arange(pos, pos + c_len, device=device, dtype=torch.long)
            out = self.model(**kw)
            self.ssm_cache = (
                getattr(out, "cache", None)
                or getattr(out, "cache_params", None)
                or getattr(out, "past_key_values", None)
                or self.ssm_cache
            )

            logits = out.logits
            if compute_nll:
                if prev_last is not None:
                    nll_sum += float(F.cross_entropy(prev_last.float(), chunk[:, 0], reduction="sum").item())
                    nll_cnt += 1
                if c_len > 1:
                    sl = logits[:, :-1, :].contiguous().float()
                    sb = chunk[:, 1:].contiguous()
                    nll_sum += float(F.cross_entropy(sl.view(-1, sl.shape[-1]), sb.view(-1), reduction="sum").item())
                    nll_cnt += c_len - 1
                prev_last = logits[:, -1, :].detach()

            hs = getattr(out, "hidden_states", None)
            if hs is None:
                hs = _extract_model_hidden_trajectory(self.model, chunk)
            self.bank.append_chunk_and_evict(chunk, hs)

        mean_nll = (nll_sum / max(1, nll_cnt)) if (compute_nll and nll_cnt > 0) else None
        return {
            "tokens_streamed": total_len,
            "total_seen_tokens": self.bank.total_seen_tokens,
            "landmark_pages_offloaded": len(self.bank.landmark_pages),
            "active_gpu_ssm_state_mb": round(self._ssm_gpu_bytes() / 1048576.0, 3),
            "cpu_landmark_mb": round(self.bank.cpu_landmark_bytes() / 1048576.0, 3),
            "cayley_orthogonality_error": self.bank.cayley.orthogonality_error(),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 3) if mean_nll is not None else None,
        }

    @torch.no_grad()
    def generate_with_memory(
        self,
        query_ids: torch.LongTensor,
        max_new_tokens: int = 48,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        device = next(self.model.parameters()).device
        query_ids = query_ids.to(device)
        snap = self._snapshot_ssm_cache()
        cursor = self.bank.total_seen_tokens

        try:
            paged_ids: List[int] = []
            if self.enable_landmark_refocusing and self.bank.landmark_pages:
                probe = query_ids[:, -min(64, query_ids.shape[1]) :]
                probe_hs = _extract_model_hidden_trajectory(self.model, probe)
                paged_ids = self.bank.route_query_hidden(probe_hs)

            if paged_ids:
                refocus_toks = torch.cat([self.bank.landmark_pages[i].token_ids_cpu for i in paged_ids], dim=1).to(device)
                cur_input = torch.cat([refocus_toks, query_ids], dim=1)
            else:
                cur_input = query_ids

            eos_set = _resolve_model_eos_set(self.model, eos_token_id)
            generated: List[int] = []
            for _ in range(max_new_tokens):
                c_len = int(cur_input.shape[1])
                kw: Dict[str, Any] = {
                    "input_ids": cur_input,
                    self._cache_kwarg: self.ssm_cache,
                    "use_cache": True,
                }
                if self.ssm_cache is not None and self._accepts_cache_pos:
                    kw["cache_position"] = torch.arange(cursor, cursor + c_len, device=device, dtype=torch.long)
                out = self.model(**kw)
                self.ssm_cache = (
                getattr(out, "cache", None)
                or getattr(out, "cache_params", None)
                or getattr(out, "past_key_values", None)
                or self.ssm_cache
            )
                cursor += c_len
                nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
                generated.append(nxt)
                if nxt in eos_set:
                    break
                cur_input = torch.tensor([[nxt]], device=device, dtype=torch.long)

            return torch.tensor([generated], device=device, dtype=torch.long), {
                "paged_landmark_ids": paged_ids,
                "active_gpu_ssm_state_mb": round(self._ssm_gpu_bytes() / 1048576.0, 3),
                "total_stream_tokens": self.bank.total_seen_tokens,
            }
        finally:
            self._restore_ssm_cache(snap)


class ISOMR2DiffusionLLMStreamer:
    """
    Iterative Bidirectional & Continuous Block-Diffusion LLM (`Nemotron-Labs-Sigma-3B`,
    `LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `DiffusionGemma`) ISOM-R2 Prefix-Condensation Adapter.
    Eliminates the O(S * (N + L_gen)^2) multi-step denoising bottleneck by condensing long N-token
    contexts once into an isometric `512`-token active manifold before all S denoising steps.
    """

    def __init__(
        self,
        model: nn.Module,
        mask_token_id: Optional[int] = None,
        sink_tokens: int = 16,
        page_tokens: int = 64,
        local_window_tokens: int = 240,
        top_k_pages: int = 4,
        enable_landmark_paging: bool = True,
    ) -> None:
        self.model = model
        cfg = getattr(model.config, "text_config", None) or model.config
        num_layers = int(
            _safe_cfg_attr(cfg, "num_hidden_layers")
            or _safe_cfg_attr(cfg, "n_layers")
            or _safe_cfg_attr(cfg, "n_layer", 24)
        )
        hidden_size = int(
            _safe_cfg_attr(cfg, "hidden_size")
            or _safe_cfg_attr(cfg, "d_model", 768)
        )
        cls_name = type(model).__name__.lower()
        model_type = str(_safe_cfg_attr(cfg, "model_type", "")).lower()
        self._is_continuous_sigma = "sigma" in cls_name or "sigma" in model_type
        self._is_dream = "dream" in cls_name or "dream" in model_type
        self.mask_token_id = (
            mask_token_id
            if mask_token_id is not None
            else _safe_cfg_attr(cfg, "mask_token_id")
            or _safe_cfg_attr(cfg, "pad_token_id")
            or _safe_cfg_attr(cfg, "eos_token_id")
            or 126336
        )
        self.enable_landmark_paging = enable_landmark_paging
        self.bank = HiddenStateISOMR2Bank(
            num_layers=num_layers,
            hidden_size=hidden_size,
            sink_tokens=sink_tokens,
            page_tokens=page_tokens,
            local_window_tokens=local_window_tokens,
            top_k_pages=(top_k_pages if enable_landmark_paging else 0),
        )

    @torch.no_grad()
    def ingest_stream(self, input_ids: torch.LongTensor, chunk_size: int = 256) -> Dict[str, Any]:
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        total_len = int(input_ids.shape[1])

        for pos in range(0, total_len, chunk_size):
            chunk = input_ids[:, pos : min(total_len, pos + chunk_size)]
            hs = _extract_model_hidden_trajectory(self.model, chunk)
            self.bank.append_chunk_and_evict(chunk, hs)

        return {
            "tokens_streamed": total_len,
            "total_seen_tokens": self.bank.total_seen_tokens,
            "landmark_pages_offloaded": len(self.bank.landmark_pages),
            "cpu_landmark_mb": round(self.bank.cpu_landmark_bytes() / 1048576.0, 3),
            "cayley_orthogonality_error": self.bank.cayley.orthogonality_error(),
        }

    @torch.no_grad()
    def assemble_condensed_prefix(self, query_ids: torch.LongTensor) -> Tuple[torch.LongTensor, List[int]]:
        """Routes `query_ids` in hidden space and returns `(condensed_prefix, paged_landmark_ids)`."""
        device = next(self.model.parameters()).device
        query_ids = query_ids.to(device)
        paged_ids: List[int] = []
        if self.enable_landmark_paging and self.bank.landmark_pages:
            probe = query_ids[:, -min(64, query_ids.shape[1]) :]
            probe_hs = _extract_model_hidden_trajectory(self.model, probe)
            paged_ids = self.bank.route_query_hidden(probe_hs)

        parts: List[torch.LongTensor] = []
        if self.bank.sink_ids_cpu is not None:
            parts.append(self.bank.sink_ids_cpu.to(device))
        for pid in paged_ids:
            parts.append(self.bank.landmark_pages[pid].token_ids_cpu.to(device))
        if self.bank._local_ids_cpu is not None:
            parts.append(self.bank._local_ids_cpu.to(device))
        parts.append(query_ids)
        return torch.cat(parts, dim=1), paged_ids

    @torch.no_grad()
    def denoise_with_memory(
        self,
        query_ids: torch.LongTensor,
        gen_length: int = 48,
        denoising_steps: int = 24,
        logit_shift_right: Optional[bool] = None,
        custom_denoise_fn: Optional[Any] = None,
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        """
        1. Routes `query_ids` in hidden space against the ISOM-R2 Landmark Bank (1 fast probe).
        2. Assembles the condensed isometric prefix `[Sinks + Paged Landmarks + Local Tail + Query]`.
        3. Executes `S = denoising_steps` iterative denoising passes over `[condensed_prefix || canvas]`:
           - Auto-delegates continuous Gaussian block-diffusion (`Nemotron-Labs-Sigma`) to `model.generate(...)`
           - Auto-detects `logit_shift_right=True` on `Dream` (`DreamModel`) unless overridden
           - Runs confidence-guided cosine/linear bidirectional unmasking on discrete dLLMs (`LLaDA`, `Dream`).
        """
        import inspect

        device = next(self.model.parameters()).device
        steps = max(1, denoising_steps)
        condensed_prefix, paged_ids = self.assemble_condensed_prefix(query_ids)
        prefix_len = int(condensed_prefix.shape[1])

        if custom_denoise_fn is not None:
            out_ids = custom_denoise_fn(condensed_prefix)
            canvas = out_ids[:, prefix_len:] if out_ids.shape[1] > gen_length else out_ids
        elif self._is_continuous_sigma and hasattr(self.model, "generate"):
            is_phased_dmd = getattr(self.model.config, "native_family", None) == "phased_dmd"
            gen_kw: Dict[str, Any] = {
                "input_ids": condensed_prefix,
                "max_new_tokens": gen_length,
            }
            if is_phased_dmd:
                gen_kw["steps"] = None
            else:
                gen_kw.update(
                    {
                        "steps": steps,
                        "block_length": min(32, max(8, gen_length)),
                        "sampler": "ddim",
                        "time_schedule": "log_snr",
                        "score_temp": 0.3,
                        "guidance_scale": 1.0,
                    }
                )
            gen_res = self.model.generate(**gen_kw)
            full_seq = gen_res[0] if isinstance(gen_res, tuple) else gen_res
            canvas = full_seq[:, prefix_len:]
        else:
            shift_right = self._is_dream if logit_shift_right is None else bool(logit_shift_right)
            sig_params = inspect.signature(self.model.forward).parameters
            pass_use_cache = "use_cache" in sig_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            )
            canvas = torch.full((1, gen_length), int(self.mask_token_id), device=device, dtype=torch.long)

            for s in range(1, steps + 1):
                x_full = torch.cat([condensed_prefix, canvas], dim=1)
                f_kw: Dict[str, Any] = {"input_ids": x_full}
                if pass_use_cache:
                    f_kw["use_cache"] = False
                logits_all = self.model(**f_kw).logits
                if shift_right:
                    canvas_logits = logits_all[:, prefix_len - 1 : prefix_len - 1 + gen_length, :]
                else:
                    canvas_logits = logits_all[:, prefix_len : prefix_len + gen_length, :]

                probs = F.softmax(canvas_logits.float(), dim=-1)
                conf, pred_ids = probs.max(dim=-1)  # `[1, gen_length]`

                still_masked = canvas == int(self.mask_token_id)
                n_masked_now = int(still_masked.sum().item())
                if n_masked_now == 0:
                    break

                target_remaining = 0 if s == steps else int(round(gen_length * (1.0 - (float(s) / float(steps)))))
                n_to_unmask = max(1, n_masked_now - target_remaining) if n_masked_now > target_remaining else 0
                if n_to_unmask > 0:
                    masked_conf = conf.masked_fill(~still_masked, -1.0)
                    top_pos = masked_conf[0].topk(min(n_to_unmask, n_masked_now)).indices
                    canvas[0, top_pos] = pred_ids[0, top_pos]

        full_n = self.bank.total_seen_tokens + int(query_ids.shape[1])
        full_tok_steps = steps * (full_n + gen_length)
        isom_tok_steps = self.bank.total_seen_tokens + steps * (prefix_len + gen_length)
        quad_attn_ratio = ((full_n + gen_length) ** 2) / float(max(1, (prefix_len + gen_length) ** 2))

        return canvas, {
            "paged_landmark_ids": paged_ids,
            "condensed_prefix_tokens": prefix_len,
            "full_context_tokens": full_n,
            "denoising_steps": steps,
            "token_step_speedup_x": round(full_tok_steps / float(max(1, isom_tok_steps)), 2),
            "per_step_quadratic_attn_reduction_x": round(quad_attn_ratio, 2),
        }
