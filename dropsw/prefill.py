"""
DropSW Prefill Planner (A2): balanced chunk scheduling and decoupled linear/attention prefill.

Addresses two bottlenecks in `mlx-lm`'s default chunked prefill (`prefill_step_size=2048`):
  1. Ragged final chunks (e.g., 5,000 -> 2048 + 2048 + 903) where the tail falls below SW's
     crossover and runs fully native.
  2. Fixed small chunk sizes (512-2048) that cap SW below optimal `M` on long prompts.

Usage with `mlx-lm`:
    cache = dropsw.prefill(model, prompt_tokens)
    # Then pass `prompt_cache=cache` directly into `mlx_lm.generate(...)`!
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn


def plan_prefill_chunks(
    n_tokens: int,
    max_chunk: int = 4096,
    align: int = 256,
    min_chunk: int = 2048,
) -> List[int]:
    """
    Partition `n_tokens` into balanced prefill chunks that keep every chunk above SW's
    crossover whenever possible and align intermediate boundaries to `align` (256 for k=2).

    Examples:
      - `n_tokens=4999, max_chunk=8192` -> `[4999]` (A3 zero-padding handles ragged tail)
      - `n_tokens=4999, max_chunk=4096` -> `[2560, 2439]` (avoids `[4096, 903]` sub-crossover tail)
      - `n_tokens=10000, max_chunk=4096` -> `[3328, 3328, 3344]`
    """
    if n_tokens <= 0:
        return []
    if n_tokens <= max_chunk:
        return [n_tokens]

    n_chunks = math.ceil(n_tokens / max_chunk)
    base = n_tokens // n_chunks
    # Align all chunks except the last to a multiple of `align` (capped by max_chunk)
    aligned = max(align, ((base + align - 1) // align) * align)
    if aligned > max_chunk:
        aligned = (max_chunk // align) * align

    chunks: List[int] = []
    rem = n_tokens
    for _ in range(n_chunks - 1):
        c = min(aligned, rem)
        chunks.append(c)
        rem -= c
    if rem > 0:
        # If the final chunk dipped below min_chunk while chunks > 1, rebalance evenly
        if len(chunks) >= 1 and rem < min_chunk and aligned > min_chunk:
            even = n_tokens // n_chunks
            even_aligned = max(align, (even // align) * align)
            chunks = [even_aligned] * (n_chunks - 1)
            rem = n_tokens - sum(chunks)
        chunks.append(rem)
    return chunks


def _make_cache(model: nn.Module):
    if hasattr(model, "make_cache"):
        return model.make_cache()
    from mlx_lm.models.cache import make_prompt_cache
    return make_prompt_cache(model)


def _supports_glimmer_layer_major(model: nn.Module) -> bool:
    """Return True if `model` is a Muse Glimmer-style gated GQA + SWA/NoPE text backbone."""
    backbone = getattr(model, "model", None)
    if backbone is None or not hasattr(backbone, "layers") or not hasattr(backbone, "embed_tokens"):
        return False
    if not backbone.layers or not hasattr(backbone, "embed_eps") or not hasattr(backbone, "window"):
        return False
    layer0 = backbone.layers[0]
    attn = getattr(layer0, "self_attn", None)
    if attn is None:
        return False
    return (
        all(
            hasattr(attn, a)
            for a in (
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                "n_heads", "n_kv_heads", "head_dim", "scale",
                "qk_scale_factor", "eps", "is_sliding", "use_rope",
            )
        )
        and hasattr(layer0, "input_layernorm")
        and hasattr(layer0, "post_attention_layernorm")
        and hasattr(layer0, "pre_feedforward_layernorm")
        and hasattr(layer0, "post_feedforward_layernorm")
        and hasattr(layer0, "mlp")
    )


def _supports_layer_major(model: nn.Module) -> bool:
    """Return True if `model` is a standard Llama/Qwen-like text backbone safe for layer-major decoupled prefill."""
    backbone = getattr(model, "model", None)
    if backbone is None or not hasattr(backbone, "layers") or not hasattr(backbone, "embed_tokens"):
        return False
    if not backbone.layers:
        return False
    layer0 = backbone.layers[0]
    attn = getattr(layer0, "self_attn", None)
    if attn is None:
        return False
    # Exclude custom architectures (sliding window / centered norm / gated attn / qk_norm)
    if (
        hasattr(layer0, "pre_feedforward_layernorm")
        or hasattr(layer0, "post_feedforward_layernorm")
        or hasattr(attn, "gate_proj")
        or hasattr(attn, "is_sliding")
        or hasattr(attn, "q_norm")
        or hasattr(attn, "k_norm")
    ):
        return False
    return all(
        hasattr(attn, a)
        for a in ("q_proj", "k_proj", "v_proj", "o_proj", "n_heads", "n_kv_heads", "rope", "scale")
    ) and hasattr(layer0, "input_layernorm") and hasattr(layer0, "post_attention_layernorm") and hasattr(layer0, "mlp")


def prefill(
    model: nn.Module,
    tokens: Union[mx.array, Sequence[int]],
    cache=None,
    max_chunk: int = 4096,
    align: int = 256,
    min_chunk: int = 2048,
    leave_last_token: bool = True,
    layer_major: bool = False,
    attn_block_size: int = 2048,
    eval_per_chunk: bool = True,
):
    """
    Fill `cache` with `tokens` using DropSW's balanced prefill planner.

    Parameters
    ----------
    model : nn.Module
        An `mlx-lm` model (optionally patched via `dropsw.patch_model(model)`).
    tokens : mx.array or Sequence[int]
        1D `(L,)` or 2D `(1, L)` token IDs.
    cache : optional
        Existing KV cache from `make_prompt_cache(model)`. Created automatically if `None`.
    max_chunk : int
        Maximum tokens per chunk (default `4096`).
    leave_last_token : bool
        If `True` (default, matching `mlx_lm.generate`), prefills `tokens[:-1]` so the
        caller can pass `prompt_cache=cache` and `tokens[-1:]` into generation directly.
    layer_major : bool
        If `True` and supported by the model architecture, runs each layer's linear
        projections on the full prefill sequence while blocking causal attention to
        `attn_block_size` query tiles (decoupling linear `M` from attention memory).

    Returns
    -------
    cache
        The populated KV cache ready for `mlx_lm.generate(..., prompt_cache=cache)`.
    """
    if not isinstance(tokens, mx.array):
        tok = mx.array(list(tokens), dtype=mx.int32)
    else:
        tok = tokens
    if tok.ndim == 1:
        tok = tok[None, :]

    if cache is None:
        cache = _make_cache(model)

    total_len = int(tok.shape[1])
    prefill_len = total_len - 1 if (leave_last_token and total_len > 1) else total_len
    if prefill_len <= 0:
        return cache

    tok_pf = tok[:, :prefill_len]

    # Decoupled full-M linear + blocked/banded attention (only when cache is empty and supported)
    cache_empty = all(getattr(c, "offset", 0) == 0 for c in cache if c is not None)
    if layer_major and cache_empty and _supports_glimmer_layer_major(model):
        from .attention import banded_sdpa
        from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention

        B, S = tok_pf.shape
        backbone = model.model
        h = mx.fast.rms_norm(backbone.embed_tokens(tok_pf), None, backbone.embed_eps)
        swa_mask = None
        swa_block = min(attn_block_size, 256)
        for layer, c in zip(backbone.layers, cache):
            residual = h
            xn = layer.input_layernorm(h)
            attn = layer.self_attn
            if attn.is_sliding:
                if swa_mask is None:
                    swa_mask = create_attention_mask(xn, c, window_size=backbone.window)
                # Calls SWGatedAttn (which shares FlatA across q_proj + gate_proj and uses banded_sdpa)
                if hasattr(attn, "_sw_gated_call"):
                    a_out = attn(xn, mask=swa_mask, cache=c)
                else:
                    q = attn.q_proj(xn).reshape(B, S, attn.n_heads, attn.head_dim)
                    k = attn.k_proj(xn).reshape(B, S, attn.n_kv_heads, attn.head_dim)
                    v = attn.v_proj(xn).reshape(B, S, attn.n_kv_heads, attn.head_dim)
                    q = mx.fast.rms_norm(q, None, attn.eps) * attn.qk_scale_factor
                    k = mx.fast.rms_norm(k, None, attn.eps)
                    q = q.transpose(0, 2, 1, 3)
                    k = k.transpose(0, 2, 1, 3)
                    v = v.transpose(0, 2, 1, 3)
                    if attn.use_rope:
                        q = attn.rope(q, offset=0)
                        k = attn.rope(k, offset=0)
                    k, v = c.update_and_fetch(k, v)
                    out = banded_sdpa(
                        scaled_dot_product_attention, q, k, v,
                        cache=c, scale=attn.scale, mask=swa_mask, block=swa_block,
                    )
                    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
                    out = out * mx.sigmoid(attn.gate_proj(xn))
                    a_out = attn.o_proj(out)
            else:
                # Global full-causal NoPE layer: full-M linear projections + blocked causal SDPA
                pA7 = None
                q_cfg = getattr(attn.q_proj, "_cfg", None)
                if (
                    q_cfg is not None
                    and q_cfg.enabled
                    and q_cfg.shared_attn_A
                    and q_cfg.flat_k2
                    and (B * S) >= q_cfg.min_M_k2
                ):
                    from .attention import _proj_flat_k2_depth
                    K_in = xn.shape[-1]
                    if (
                        _proj_flat_k2_depth(attn.q_proj, B * S, K_in, xn.dtype, q_cfg) == 2
                        and _proj_flat_k2_depth(attn.gate_proj, B * S, K_in, xn.dtype, q_cfg) == 2
                        and (q_cfg.zero_mask_peel or (B * S) % 256 == 0)
                    ):
                        from .flat_k2 import precompute_flat_A
                        pA7 = precompute_flat_A(xn.reshape(B * S, K_in), mask_head=0)
                q = (attn.q_proj(xn, preA=pA7) if pA7 is not None else attn.q_proj(xn)).reshape(B, S, attn.n_heads, attn.head_dim)
                k = attn.k_proj(xn).reshape(B, S, attn.n_kv_heads, attn.head_dim)
                v = attn.v_proj(xn).reshape(B, S, attn.n_kv_heads, attn.head_dim)
                q = mx.fast.rms_norm(q, None, attn.eps) * attn.qk_scale_factor
                k = mx.fast.rms_norm(k, None, attn.eps)
                q = q.transpose(0, 2, 1, 3)
                k = k.transpose(0, 2, 1, 3)
                v = v.transpose(0, 2, 1, 3)
                if attn.use_rope:
                    q = attn.rope(q, offset=0)
                    k = attn.rope(k, offset=0)
                k, v = c.update_and_fetch(k, v)
                if attn_block_size < S:
                    a_outs = []
                    for s in range(0, S, attn_block_size):
                        e = min(s + attn_block_size, S)
                        a_outs.append(
                            scaled_dot_product_attention(
                                q[:, :, s:e, :], k[:, :, :e, :], v[:, :, :e, :],
                                cache=c, scale=attn.scale, mask="causal",
                            )
                        )
                    out = mx.concatenate(a_outs, axis=2)
                else:
                    out = scaled_dot_product_attention(
                        q, k, v, cache=c, scale=attn.scale, mask="causal",
                    )
                out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
                gate = attn.gate_proj(xn, preA=pA7) if pA7 is not None else attn.gate_proj(xn)
                out = out * mx.sigmoid(gate)
                a_out = attn.o_proj(out)

            h = residual + layer.post_attention_layernorm(a_out)
            residual = h
            h = residual + layer.post_feedforward_layernorm(
                layer.mlp(layer.pre_feedforward_layernorm(h))
            )
            mx.eval(h, c.state)
        return cache

    if layer_major and cache_empty and _supports_layer_major(model):
        B, S = tok_pf.shape
        backbone = model.model
        h = backbone.embed_tokens(tok_pf)
        for layer, c in zip(backbone.layers, cache):
            xn = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_proj(xn).reshape(B, S, attn.n_heads, -1).transpose(0, 2, 1, 3)
            k = attn.k_proj(xn).reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = attn.v_proj(xn).reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            q = attn.rope(q)
            k = attn.rope(k)
            k, v = c.update_and_fetch(k, v)
            if attn_block_size < S:
                a_outs = []
                for s in range(0, S, attn_block_size):
                    e = min(s + attn_block_size, S)
                    a_outs.append(
                        mx.fast.scaled_dot_product_attention(
                            q[:, :, s:e, :], k[:, :, :e, :], v[:, :, :e, :],
                            scale=attn.scale, mask="causal",
                        )
                    )
                out = mx.concatenate(a_outs, axis=2)
            else:
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")
            out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
            h = h + attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        mx.eval([c.state for c in cache])
        return cache

    chunks = plan_prefill_chunks(prefill_len, max_chunk=max_chunk, align=align, min_chunk=min_chunk)
    pos = 0
    for csz in chunks:
        _ = model.model(tok_pf[:, pos : pos + csz], cache=cache)
        if eval_per_chunk:
            mx.eval([c.state for c in cache])
        pos += csz
    if not eval_per_chunk:
        mx.eval([c.state for c in cache])
    return cache
