"""
Prompt-Lookup Decoding (PLD) for `mlx-lm` models on Apple Silicon (M1-M4).

Accelerates single-sequence decode without a draft model or extra weight RAM by matching
recent n-grams against the prompt and generated output so far, scoring `[last, draft_1..k]`
in one verification pass, and rolling back rejected KV-cache entries (including wrapped
`RotatingKVCache` sliding-window layers such as Muse Glimmer 1.5's 39 local attention layers).

Preserves the exact target distribution for any sampler and logits processors.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from .prefill import prefill as dropsw_prefill


# ===========================================================================
# 1. KV-Cache Rollback (KVCache + Wrapped RotatingKVCache)
# ===========================================================================

def _is_rotating_cache(c: Any) -> bool:
    return (
        hasattr(c, "max_size")
        and hasattr(c, "_idx")
        and hasattr(c, "keep")
        and hasattr(c, "keys")
        and hasattr(c, "values")
        and hasattr(c, "offset")
        and not hasattr(c, "bits")
    )


def _is_standard_kv_cache(c: Any) -> bool:
    return (
        hasattr(c, "trim")
        and hasattr(c, "is_trimmable")
        and hasattr(c, "keys")
        and hasattr(c, "values")
        and hasattr(c, "offset")
        and not hasattr(c, "bits")
        and not _is_rotating_cache(c)
    )


def can_rollback_cache(prompt_cache: Sequence[Any]) -> bool:
    """
    Return True if every layer in `prompt_cache` supports exact post-verification rollback
    (`KVCache` or unquantized `RotatingKVCache`). Returns False for quantized KV caches,
    batched caches, or recurrent/SSM caches (`ArraysCache`), causing lookup decoding to
    safely fall back to `max_draft=0`.
    """
    if not prompt_cache:
        return False
    for c in prompt_cache:
        if c is None:
            return False
        if _is_rotating_cache(c):
            continue
        if _is_standard_kv_cache(c):
            continue
        return False
    return True


def rollback_cache(prompt_cache: Sequence[Any], r: int) -> None:
    """
    Roll back the last `r` appended positions across all layers in `prompt_cache`.

    Must only be called directly after a multi-token forward pass (`S = 1 + k >= 2`) with
    `0 <= r < S`. On `RotatingKVCache`, `_update_concat` leaves `keys`/`values` in temporal
    order with `min(prev_offset, max_size - 1) + S` rows, so physically slicing off the last
    `r` rows and decrementing `offset` and `_idx` preserves full window coverage (`>= max_size`
    once past the window) and keeps temporal order intact for subsequent single- or multi-token
    updates.
    """
    if r <= 0:
        return
    for c in prompt_cache:
        if _is_rotating_cache(c):
            if c.keys is None:
                c.offset = max(0, c.offset - r)
                c._idx = max(0, c._idx - r)
                continue
            buf_len = int(c.keys.shape[2])
            if c.offset < c.max_size and c._idx == c.offset:
                # Pre-wrap: standard in-place buffer with unused capacity at tail
                c.trim(r)
            else:
                if c._idx != buf_len:
                    raise RuntimeError(
                        f"RotatingKVCache rollback requires temporal order immediately after "
                        f"_update_concat (_idx={c._idx} != keys.shape[2]={buf_len})"
                    )
                if r >= buf_len:
                    raise ValueError(f"Cannot roll back r={r} rows from buffer length {buf_len}")
                new_offset = c.offset - r
                new_len = buf_len - r
                min_needed = min(new_offset, c.max_size)
                if new_len < min_needed:
                    raise RuntimeError(
                        f"RotatingKVCache rollback would underflow window "
                        f"(new_len={new_len} < min_needed={min_needed}, r={r})"
                    )
                c.keys = c.keys[..., :-r, :]
                c.values = c.values[..., :-r, :]
                c.offset = new_offset
                c._idx = new_len
        else:
            c.trim(r)


# ===========================================================================
# 2. Incremental O(1) N-gram Lookup Index
# ===========================================================================

class NgramLookupIndex:
    """
    Incremental O(1) n-gram index mapping `tuple(seq[end - n : end]) -> end` (the most recent
    continuation start position) for `n in range(n_min, n_max + 1)`.

    Delays indexing the trailing n-gram ending at `len(seq)` until the next token arrives,
    guaranteeing a query never matches the current tail against itself.
    """

    def __init__(
        self,
        initial_tokens: Sequence[int],
        n_max: int = 4,
        n_min: int = 2,
    ):
        self.n_max = max(1, int(n_max))
        self.n_min = max(1, min(int(n_min), self.n_max))
        self.seq: List[int] = [int(t) for t in initial_tokens]
        self._tables: Dict[int, Dict[Tuple[int, ...], int]] = {
            n: {} for n in range(self.n_min, self.n_max + 1)
        }
        self._indexed_end: int = 0
        self._advance_index()

    def _advance_index(self) -> None:
        """Index all n-grams ending at positions strictly less than `len(self.seq)`."""
        target = max(0, len(self.seq) - 1)
        if target <= self._indexed_end:
            return
        seq = self.seq
        start = self._indexed_end
        for n, tbl in self._tables.items():
            # Index every end position p in [max(n, start + 1) .. target]
            p0 = max(n, start + 1)
            for p in range(p0, target + 1):
                tbl[tuple(seq[p - n : p])] = p
        self._indexed_end = target

    def extend(self, tokens: Sequence[int]) -> None:
        if not tokens:
            return
        self.seq.extend(int(t) for t in tokens)
        self._advance_index()

    def draft(
        self,
        kmax: int,
        n_min: Optional[int] = None,
        n_max: Optional[int] = None,
    ) -> List[int]:
        """Return up to `kmax` draft tokens following the longest recent n-gram match."""
        if kmax <= 0:
            return []
        seq = self.seq
        L = len(seq)
        lo = self.n_min if n_min is None else max(self.n_min, int(n_min))
        hi = self.n_max if n_max is None else min(self.n_max, int(n_max))
        for n in range(hi, lo - 1, -1):
            if L <= n:
                continue
            key = tuple(seq[L - n : L])
            pos = self._tables[n].get(key)
            if pos is not None and pos < L:
                end = min(pos + kmax, L)
                if end > pos:
                    return seq[pos:end]
        return []


# ===========================================================================
# 3. Exact Generation Loop (`lookup_generate_step`, `stream_generate`, `generate`)
# ===========================================================================

def _make_prompt_cache(model: nn.Module, max_kv_size: Optional[int] = None):
    if max_kv_size is None and hasattr(model, "make_cache"):
        return model.make_cache()
    from mlx_lm.models.cache import make_prompt_cache
    return make_prompt_cache(model, max_kv_size=max_kv_size)


def lookup_generate_step(
    prompt: Union[mx.array, Sequence[int]],
    model: nn.Module,
    *,
    max_tokens: int = 256,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None,
    max_kv_size: Optional[int] = None,
    prompt_cache: Optional[List[Any]] = None,
    prefill_step_size: int = 4096,
    use_dropsw_prefill: bool = True,
    layer_major: bool = False,
    max_draft: int = 7,
    n_max: int = 4,
    n_min: int = 2,
    adaptive: bool = True,
    lookup_tokens: Optional[Sequence[int]] = None,
    return_from_draft: bool = False,
    stats: Optional[Dict[str, Any]] = None,
) -> Generator[Tuple[Any, ...], None, None]:
    """
    Prompt-lookup token generator mirroring `mlx_lm.generate.generate_step`.

    Prefills `prompt[:-1]` (via `dropsw.prefill` when `use_dropsw_prefill=True`), then decodes
    using exact n-gram lookup drafting and verification with full `RotatingKVCache` rollback.
    Preserves the exact target distribution for greedy and arbitrary samplers/logits processors.

    Yields `(token_id, logprobs)` (or `(token_id, logprobs, from_draft)` when
    `return_from_draft=True`). If the caller breaks early (e.g., on EOS), the `finally`
    block automatically rolls back any unconsumed draft tokens from `prompt_cache`.
    """
    if isinstance(prompt, mx.array):
        prompt_list = [int(t) for t in prompt.reshape(-1).tolist()]
    else:
        prompt_list = [int(t) for t in prompt]
    if not prompt_list:
        raise ValueError("Prompt must be non-empty.")

    if prompt_cache is None:
        prompt_cache = _make_prompt_cache(model, max_kv_size=max_kv_size)

    # Prefill prompt[:-1] so the first decode pass feeds prompt[-1]
    if len(prompt_list) > 1:
        tok_arr = mx.array(prompt_list, dtype=mx.int32)
        if use_dropsw_prefill:
            dropsw_prefill(
                model,
                tok_arr,
                cache=prompt_cache,
                max_chunk=prefill_step_size,
                leave_last_token=True,
                layer_major=layer_major,
            )
        else:
            pf = tok_arr[:-1][None, :]
            for pos in range(0, int(pf.shape[1]), prefill_step_size):
                _ = model.model(pf[:, pos : pos + prefill_step_size], cache=prompt_cache)
                mx.eval([c.state for c in prompt_cache])

    rollback_ok = max_draft > 0 and can_rollback_cache(prompt_cache)
    eff_max_draft = int(max_draft) if rollback_ok else 0

    index_seed = lookup_tokens if lookup_tokens is not None else prompt_list
    index = NgramLookupIndex(index_seed, n_max=n_max, n_min=n_min)
    y = prompt_list[-1]
    generated = 0
    passes = 0
    drafted_passes = 0
    total_drafted = 0
    total_accepted = 0
    ema_acc = 1.0  # optimistic start; decays if matches are rejected

    def _update_stats():
        if stats is not None:
            stats["generated"] = generated
            stats["passes"] = passes
            stats["drafted_passes"] = drafted_passes
            stats["total_drafted"] = total_drafted
            stats["total_accepted"] = total_accepted
            stats["accepted_per_pass"] = total_accepted / max(passes, 1)
            stats["rollback_enabled"] = rollback_ok

    while max_tokens < 0 or generated < max_tokens:
        rem = (max_tokens - generated) if max_tokens >= 0 else (eff_max_draft + 1)
        # Choose adaptive draft length & minimum n-gram based on recent acceptance EMA
        d: List[int] = []
        if eff_max_draft > 0 and rem > 1:
            if adaptive:
                if ema_acc >= 0.35:
                    k_cap, cur_n_min = eff_max_draft, n_min
                elif ema_acc >= 0.15:
                    k_cap, cur_n_min = min(eff_max_draft, 3), max(n_min, 3)
                else:
                    k_cap, cur_n_min = min(eff_max_draft, 1), max(n_min, 3)
            else:
                k_cap, cur_n_min = eff_max_draft, n_min
            d = index.draft(min(k_cap, rem - 1), n_min=cur_n_min, n_max=n_max)

        inp = mx.array([[y] + d], dtype=mx.int32)
        raw_logits = model(inp, cache=prompt_cache)[0]  # (1 + len(d), V)
        passes += 1

        accepted_items: List[Tuple[int, mx.array, bool]] = []
        a = 0
        if sampler is None and not logits_processors:
            # Fast greedy path: compute all argmaxes on GPU before syncing once
            preds = mx.argmax(raw_logits, axis=-1).tolist()
            while a < len(d) and d[a] == preds[a]:
                a += 1
            n_keep = a + 1
            kept_logits = raw_logits[:n_keep]
            kept_lp = kept_logits - mx.logsumexp(kept_logits, axis=-1, keepdims=True)
            mx.eval(kept_lp)
            for i in range(n_keep):
                accepted_items.append((int(preds[i]), kept_lp[i], i < a))
        else:
            # Exact lazy sampling / logits-processor path
            mx.eval(raw_logits)
            for i in range(len(d) + 1):
                li = raw_logits[i : i + 1, :]
                if logits_processors:
                    prefix_arr = mx.array(index.seq + d[:i], dtype=mx.int32)
                    for proc in logits_processors:
                        li = proc(prefix_arr, li)
                lp = li - mx.logsumexp(li, axis=-1, keepdims=True)
                if sampler is None:
                    tok_i = int(mx.argmax(lp, axis=-1).item())
                else:
                    tok_i = int(sampler(lp).item())
                lp_1d = lp[0]
                if i < len(d) and tok_i == d[i]:
                    accepted_items.append((tok_i, lp_1d, True))
                    a += 1
                else:
                    accepted_items.append((tok_i, lp_1d, False))
                    break

        if d:
            drafted_passes += 1
            total_drafted += len(d)
            total_accepted += a
            ema_acc = 0.75 * ema_acc + 0.25 * float(a)

        # Roll back rejected drafts immediately
        r_reject = len(d) - a
        if r_reject > 0:
            rollback_cache(prompt_cache, r_reject)

        # Yield accepted tokens one-by-one; if caller breaks early (e.g., on EOS),
        # roll back any unconsumed tokens that already entered the KV cache.
        yielded_count = 0
        new_tokens = [item[0] for item in accepted_items]
        try:
            for tok_i, lp_1d, from_draft in accepted_items:
                generated += 1
                yielded_count += 1
                _update_stats()
                if return_from_draft:
                    yield tok_i, lp_1d, from_draft
                else:
                    yield tok_i, lp_1d
                if max_tokens >= 0 and generated >= max_tokens:
                    break
        finally:
            # Cache currently holds [..., y, d_0, ..., d_{a-1}] (1 + a tokens from this pass).
            # After yielding `yielded_count` tokens (1 <= yielded_count <= a + 1), the last
            # yielded token should NOT be in the cache (matching mlx-lm generate_step), so the
            # cache should hold `yielded_count` tokens from this pass -> roll back `(1 + a) - yielded_count`.
            unconsumed_in_cache = (1 + a) - yielded_count
            if unconsumed_in_cache > 0:
                rollback_cache(prompt_cache, unconsumed_in_cache)

        index.extend(new_tokens[:yielded_count])
        y = new_tokens[yielded_count - 1]


def stream_generate(
    model: nn.Module,
    tokenizer: Any,
    prompt: Union[str, List[int], mx.array],
    max_tokens: int = 256,
    **kwargs,
):
    """
    Drop-in replacement for `mlx_lm.stream_generate` combining `dropsw.prefill` and
    exact Prompt-Lookup Decoding (`lookup_generate_step`).

    Yields `mlx_lm.generate.GenerationResponse` objects.
    """
    from mlx_lm.generate import GenerationResponse
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    if max_tokens == 0:
        raise ValueError("Maximum number of tokens must be non-zero (use -1 for no limit).")

    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)

    if not isinstance(prompt, mx.array):
        if isinstance(prompt, str):
            add_special_tokens = tokenizer.bos_token is None or not prompt.startswith(
                tokenizer.bos_token
            )
            prompt = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        prompt = mx.array(prompt, dtype=mx.int32)

    detokenizer = tokenizer.detokenizer
    detokenizer.reset()

    token_generator = lookup_generate_step(
        prompt, model, max_tokens=max_tokens, return_from_draft=True, **kwargs
    )

    tic = time.perf_counter()
    prompt_tps = 0.0
    n = -1
    token = -1
    logprobs = None
    from_draft = False
    try:
        for n, (token, logprobs, from_draft) in enumerate(token_generator):
            if n == 0:
                prompt_time = max(time.perf_counter() - tic, 1e-9)
                prompt_tps = prompt.size / prompt_time
                tic = time.perf_counter()
            if token in tokenizer.eos_token_ids:
                break

            detokenizer.add_token(token)
            if max_tokens > 0 and (n + 1) == max_tokens:
                break

            yield GenerationResponse(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                from_draft=from_draft,
                prompt_tokens=prompt.size,
                prompt_tps=prompt_tps,
                generation_tokens=n + 1,
                generation_tps=(n + 1) / max(time.perf_counter() - tic, 1e-9),
                peak_memory=mx.get_peak_memory() / 1e9,
                finish_reason=None,
            )
    finally:
        token_generator.close()

    if n >= 0:
        detokenizer.finalize()
        yield GenerationResponse(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            from_draft=from_draft,
            prompt_tokens=prompt.size,
            prompt_tps=prompt_tps,
            generation_tokens=n + 1,
            generation_tps=(n + 1) / max(time.perf_counter() - tic, 1e-9),
            peak_memory=mx.get_peak_memory() / 1e9,
            finish_reason="stop" if token in tokenizer.eos_token_ids else "length",
        )


def generate(
    model: nn.Module,
    tokenizer: Any,
    prompt: Union[str, List[int], mx.array],
    verbose: bool = False,
    **kwargs,
) -> str:
    """
    Drop-in replacement for `mlx_lm.generate` using `dropsw.prefill` + Prompt-Lookup Decoding.
    """
    if verbose:
        print("=" * 10)

    text = ""
    response = None
    for response in stream_generate(model, tokenizer, prompt, **kwargs):
        if verbose:
            print(response.text, end="", flush=True)
        text += response.text

    if verbose:
        print()
        print("=" * 10)
        if response is None:
            print("No text generated for this prompt")
            return text
        print(
            f"Prompt: {response.prompt_tokens} tokens, "
            f"{response.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"Generation: {response.generation_tokens} tokens, "
            f"{response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {response.peak_memory:.3f} GB")
    return text
