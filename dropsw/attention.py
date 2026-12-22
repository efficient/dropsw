"""
DropSW Attention Optimizations (P2):
  1. Exact Banded Sliding-Window Attention (`banded_sdpa`): splits queries into blocks of `block`
     rows and drops key columns that are masked for every row in the block. Exact up to FP
     summation order; avoids computing masked-out `S x S` rectangles on sliding-window layers
     (e.g., 39/52 layers in Muse Glimmer 1.5).
  2. Gated-Attention Shared `FlatA` (`q_proj` + `gate_proj`): computes `precompute_flat_A(x)` once
     for sibling `(M, d) -> (M, n_heads * head_dim)` projections sharing normalized input `x`.
"""

from __future__ import annotations

import sys
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

_plan_cache = {"mask": None, "block": None, "plan": None}


def _compute_band_plan(mask: mx.array, block: int):
    """Per query block: (s, e, c0, c1) such that mask[s:e, :c0] and mask[s:e, c1:] are all False."""
    if _plan_cache["mask"] is mask and _plan_cache["block"] == block:
        return _plan_cache["plan"]
    n_rows, k_tot = mask.shape
    plan = []
    cols = mx.arange(k_tot)
    for s in range(0, n_rows, block):
        e = min(s + block, n_rows)
        live = mx.any(mask[s:e], axis=0)
        c0 = int(mx.min(mx.where(live, cols, k_tot)).item())
        c1 = int(mx.max(mx.where(live, cols, -1)).item()) + 1
        if c0 < c1:
            plan.append((s, e, c0, c1))
        else:
            plan.append((s, e, 0, k_tot))
    _plan_cache["mask"] = mask
    _plan_cache["block"] = block
    _plan_cache["plan"] = plan
    return plan


def banded_sdpa(
    orig_sdpa,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    cache=None,
    scale: float = 1.0,
    mask=None,
    block: int = 256,
    min_rows: Optional[int] = None,
    **kwargs,
) -> mx.array:
    """
    Exact banded evaluation of 2D boolean-masked scaled dot-product attention.
    Falls back immediately to `orig_sdpa` when `mask` is not a sparse 2D boolean mask,
    during decode (`L < 2 * block`), when quantized KV cache is used, or when live area > 80%.
    """
    if min_rows is None:
        min_rows = 2 * block
    if (
        not isinstance(mask, mx.array)
        or mask.ndim != 2
        or mask.dtype != mx.bool_
        or queries.shape[2] < min_rows
        or hasattr(cache, "bits")
        or kwargs.get("sinks") is not None
    ):
        return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, **kwargs)

    plan = _compute_band_plan(mask, block)
    live_area = sum((e - s) * (c1 - c0) for s, e, c0, c1 in plan)
    if live_area > 0.8 * mask.shape[0] * mask.shape[1]:
        return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, **kwargs)

    outs = [
        orig_sdpa(
            queries[:, :, s:e],
            keys[:, :, c0:c1],
            values[:, :, c0:c1],
            cache=cache,
            scale=scale,
            mask=mask[s:e, c0:c1],
            **kwargs,
        )
        for s, e, c0, c1 in plan
    ]
    return mx.concatenate(outs, axis=2)


def make_banded_sdpa(orig_sdpa, block: int = 256, min_rows: Optional[int] = None, cfg=None):
    """Wrap `orig_sdpa` in a `cfg`-aware banded sliding-window attention function."""
    def _wrapped(queries, keys, values, cache=None, scale=1.0, mask=None, **kwargs):
        if cfg is not None and (not cfg.enabled or not cfg.banded_swa):
            return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, **kwargs)
        blk = cfg.banded_swa_block if cfg is not None else block
        return banded_sdpa(
            orig_sdpa, queries, keys, values,
            cache=cache, scale=scale, mask=mask,
            block=blk, min_rows=min_rows, **kwargs,
        )
    _wrapped._dropsw_orig_sdpa = orig_sdpa
    return _wrapped


def _is_glimmer_gated_attn(attn: nn.Module) -> bool:
    """Detect Muse Glimmer-style gated GQA attention with scaleless QK-norm."""
    return (
        all(
            hasattr(attn, a)
            for a in (
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                "n_heads", "n_kv_heads", "head_dim", "scale",
                "qk_scale_factor", "use_rope",
            )
        )
        and (hasattr(attn, "eps") or hasattr(attn, "qk_norm"))
    )


def _proj_flat_k2_depth(proj, M: int, K: int, dt, cfg) -> int:
    """Return 2 if `proj` (SWLinear or SWQuantizedLinear) qualifies for Flat k=2, else 0."""
    from .linear import SWLinear
    from .quantized import SWQuantizedLinear

    if isinstance(proj, SWQuantizedLinear):
        N = proj.weight.shape[0]
        return 2 if proj._pick_quant_depth(M, K, N, dt) == 2 else 0
    if isinstance(proj, SWLinear):
        W = proj.weight
        if W.dtype != dt:
            return 0
        return 2 if cfg.pick_depth(M, K, W.shape[0], dt) == 2 else 0
    return 0


def patch_attention_sw(model: nn.Module, cfg) -> int:
    """
    Patch attention layers in `model` for:
      1. Shared `FlatA` between `q_proj` and `gate_proj` on gated-GQA models (e.g., Muse Glimmer 1.5).
      2. Exact Banded Sliding-Window Attention (`banded_sdpa`) on sliding-window layers.

    Safe to call on both dense and quantized models; respects live `cfg.enabled`, `cfg.banded_swa`,
    and `cfg.shared_attn_A` toggles with zero overhead during `M = 1` decode.
    """
    from .linear import _get_text_backbone

    backbone = _get_text_backbone(model)
    layers = getattr(backbone, "layers", None)
    if not layers:
        return 0

    try:
        from mlx_lm.models.base import scaled_dot_product_attention as base_sdpa
    except ImportError:
        base_sdpa = None

    n_patched = 0
    patched_modules = set()

    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue

        # Path 1: Muse Glimmer gated GQA -> instance-level Shared-FlatA (q_proj + gate_proj) + optional Banded SWA
        if _is_glimmer_gated_attn(attn) and not hasattr(attn, "_sw_gated_call") and base_sdpa is not None:
            orig_attn_call = attn.__class__.__call__
            attn_mod_pkg = sys.modules.get(attn.__class__.__module__)
            muse_sdpa = getattr(attn_mod_pkg, "_attention_sdpa", None) if attn_mod_pkg is not None else None

            def _make_gated_attn_call(attn_mod, layer_cfg, orig_sdpa, orig_call, custom_sdpa):
                def _call(x: mx.array, mask=None, cache=None) -> mx.array:
                    B, L, K = x.shape
                    M = B * L
                    if not layer_cfg.enabled or M < min(layer_cfg.min_M_k2, 2 * layer_cfg.banded_swa_block):
                        return orig_call(attn_mod, x, mask=mask, cache=cache)
                    dt = x.dtype

                    # Shared FlatA between q_proj and gate_proj when both take Flat k=2
                    pA7 = None
                    if (
                        layer_cfg.shared_attn_A
                        and layer_cfg.flat_k2
                        and M >= layer_cfg.min_M_k2
                        and (dt == mx.float16 or (dt == mx.bfloat16 and layer_cfg.bf16_transient_fp16))
                        and not layer_cfg.should_row_scale(getattr(attn_mod.q_proj, "_name", "q_proj"))
                        and not layer_cfg.should_row_scale(getattr(attn_mod.gate_proj, "_name", "gate_proj"))
                    ):
                        dq = _proj_flat_k2_depth(attn_mod.q_proj, M, K, dt, layer_cfg)
                        dg = _proj_flat_k2_depth(attn_mod.gate_proj, M, K, dt, layer_cfg)
                        if dq == 2 and dg == 2:
                            q_ph, q_pr = layer_cfg.resolve_peel(getattr(attn_mod.q_proj, "_name", "q_proj"), x.shape, 2)
                            g_ph, g_pr = layer_cfg.resolve_peel(getattr(attn_mod.gate_proj, "_name", "gate_proj"), x.shape, 2)
                            q_ot = layer_cfg.get_outlier_threshold(getattr(attn_mod.q_proj, "_name", "q_proj"))
                            g_ot = layer_cfg.get_outlier_threshold(getattr(attn_mod.gate_proj, "_name", "gate_proj"))
                            if (
                                q_ph == 0 and g_ph == 0
                                and q_pr is None and g_pr is None
                                and q_ot is None and g_ot is None
                                and (layer_cfg.zero_mask_peel or M % 256 == 0)
                            ):
                                from .flat_k2 import precompute_flat_A
                                pA7 = precompute_flat_A(x.reshape(M, K), mask_head=0)

                    if pA7 is None and not layer_cfg.banded_swa:
                        return orig_call(attn_mod, x, mask=mask, cache=cache)

                    if pA7 is not None:
                        q = attn_mod.q_proj(x, preA=pA7).reshape(B, L, attn_mod.n_heads, attn_mod.head_dim)
                    else:
                        q = attn_mod.q_proj(x).reshape(B, L, attn_mod.n_heads, attn_mod.head_dim)
                    k = attn_mod.k_proj(x).reshape(B, L, attn_mod.n_kv_heads, attn_mod.head_dim)
                    v = attn_mod.v_proj(x).reshape(B, L, attn_mod.n_kv_heads, attn_mod.head_dim)

                    if hasattr(attn_mod, "qk_norm"):
                        q = attn_mod.qk_norm(q)
                        q = (q.astype(mx.float32) * attn_mod.qk_scale_factor).astype(q.dtype)
                        k = attn_mod.qk_norm(k)
                    else:
                        q = mx.fast.rms_norm(q, None, attn_mod.eps) * attn_mod.qk_scale_factor
                        k = mx.fast.rms_norm(k, None, attn_mod.eps)

                    q = q.transpose(0, 2, 1, 3)
                    k = k.transpose(0, 2, 1, 3)
                    v = v.transpose(0, 2, 1, 3)

                    if attn_mod.use_rope:
                        offset = cache.offset if cache is not None else 0
                        q = attn_mod.rope(q, offset=offset)
                        k = attn_mod.rope(k, offset=offset)

                    if cache is not None:
                        k, v = cache.update_and_fetch(k, v)

                    if layer_cfg.banded_swa:
                        out = banded_sdpa(
                            orig_sdpa, q, k, v,
                            cache=cache, scale=attn_mod.scale, mask=mask,
                            block=layer_cfg.banded_swa_block,
                        )
                    elif custom_sdpa is not None:
                        out = custom_sdpa(
                            q, k, v,
                            cache=cache,
                            scale=attn_mod.scale,
                            mask=mask,
                            sliding_window=getattr(attn_mod, "sliding_window", None),
                        )
                    else:
                        out = orig_sdpa(q, k, v, cache=cache, scale=attn_mod.scale, mask=mask)

                    out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
                    if pA7 is not None:
                        gate = attn_mod.gate_proj(x, preA=pA7)
                    else:
                        gate = attn_mod.gate_proj(x)
                    out = out * mx.sigmoid(gate)
                    return attn_mod.o_proj(out)

                return _call

            attn._sw_gated_call = _make_gated_attn_call(attn, cfg, base_sdpa, orig_attn_call, muse_sdpa)
            attn.__class__ = type(
                "SWGatedAttn",
                (attn.__class__,),
                {"__call__": lambda self, x, mask=None, cache=None: self._sw_gated_call(x, mask=mask, cache=cache)},
            )
            n_patched += 1
            continue

        # Path 2: Non-gated sliding-window models (e.g., Gemma 2/3, Mistral) -> module-level banded SDPA
        if cfg.banded_swa and (getattr(attn, "is_sliding", False) or hasattr(backbone, "window")):
            mod_name = attn.__class__.__module__
            if mod_name not in patched_modules:
                mod = sys.modules.get(mod_name)
                if mod is not None and hasattr(mod, "scaled_dot_product_attention"):
                    cur = mod.scaled_dot_product_attention
                    orig = getattr(cur, "_dropsw_orig_sdpa", cur)
                    mod.scaled_dot_product_attention = make_banded_sdpa(
                        orig, block=cfg.banded_swa_block, cfg=cfg
                    )
                    patched_modules.add(mod_name)
                    n_patched += 1

    return n_patched
