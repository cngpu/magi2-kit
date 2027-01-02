"""MAGI-2 Dynamic Block-Sparse Attention (BSA) with exact sink folding and chunked top-k routing.

Designed for MTT S5000 (``mp_31``) 20s-30s ultra-long video inference (up to ``S ~ 700,000`` tokens):
  - Memory-safe chunked Q-block top-k routing: caps routing score scratch to ``<= 64 MiB`` instead of
    materializing the full ``[H_q, N_q, N_k]`` score matrix (which would take ``1.8+ GiB`` at 30s).
  - Multimodal & local window protection: always preserves local neighborhood blocks plus head/tail
    boundary blocks (text, audio, and reference/first-frame conditioning segments).
  - Exact attention sink folding via natural-log FP32 LSE from ``bsa_mp31``:
    ``out.mul_(torch.sigmoid(lse - sinks).to(out.dtype).unsqueeze(-1))``.
  - Step-scheduled RainFusion-style hybrid dispatch: dense (FA3 or SageAttention) on boundary steps,
    BSA on middle steps, with automatic short-schedule adaptation for ``infer_steps <= 6``.
"""

from __future__ import annotations

import math
import warnings
from contextlib import ExitStack, contextmanager
from typing import Optional, Tuple
from unittest.mock import patch

import torch

from ...integrations.lightx2v.sparse import (
    DEFAULT_MAX_SCORE_CHUNK_BYTES as _DEFAULT_MAX_SCORE_CHUNK_BYTES,
    SPARSE_MODES,
    SparseAttnConfig,
    effective_dense_steps,
    normalize_sparse_mode,
    parse_dense_steps,
)
from ...kernels.bsa_mp31 import block_sparse_attention, bsa_available, parse_block_size

_PROTECTED_SENTINEL = 1e9
_SCORE_CLAMP = 1e8

_WARNED_UNAVAILABLE = False


class SparseStepState:
    """Tracks denoising step index & total steps cleanly across requests and progressive stages."""

    def __init__(self):
        self.current_step: Optional[int] = None
        self.total_steps: Optional[int] = None
        self.stage: str = "main"

    def reset(self) -> None:
        self.current_step = None
        self.total_steps = None
        self.stage = "main"

    def begin_denoise(self, total_steps: Optional[int] = None, *, stage: str = "main") -> None:
        self.current_step = None
        self.total_steps = int(total_steps) if total_steps is not None else None
        self.stage = stage

    def set_step(self, step_idx: int, total_steps: Optional[int] = None) -> None:
        self.current_step = int(step_idx)
        if total_steps is not None and int(total_steps) > 0:
            self.total_steps = int(total_steps)

    def should_use_sparse(self, config: SparseAttnConfig) -> bool:
        if not config.enabled:
            return False
        if config.is_full:
            return True
        if self.current_step is None:
            return True
        total = self.total_steps
        if total is None or total <= 0:
            return self.current_step >= config.dense_first_steps
        first, last = effective_dense_steps(
            total,
            config.dense_first_steps,
            config.dense_last_steps,
            auto_adapt_short=config.auto_adapt_short,
        )
        return first <= self.current_step < (total - last)

    @contextmanager
    def observe(self, runner_cls, scheduler_cls):
        """Observe LightX2V ``Magi2Runner`` + ``Magi2EulerScheduler`` step lifecycle safely."""
        state = self

        def _infer_total_steps(runner, scheduler=None) -> Optional[int]:
            if scheduler is not None:
                timesteps = getattr(scheduler, "timesteps", None)
                if timesteps is not None:
                    try:
                        n = len(timesteps)
                        if n > 0:
                            return int(n)
                    except TypeError:
                        pass
                n_sched = getattr(scheduler, "infer_steps", None)
                if isinstance(n_sched, int) and n_sched > 0:
                    return n_sched
            if runner is not None:
                info = getattr(runner, "input_info", None)
                n_info = getattr(info, "infer_steps", None)
                if isinstance(n_info, int) and n_info > 0:
                    return n_info
                cfg = getattr(runner, "config", None)
                if isinstance(cfg, dict) and isinstance(cfg.get("infer_steps"), int):
                    return int(cfg["infer_steps"])
            return None

        with ExitStack() as stack:
            if runner_cls is not None and hasattr(runner_cls, "_denoise"):
                orig_denoise = runner_cls._denoise

                def wrapped_denoise(instance, *args, **kwargs):
                    progressive = getattr(
                        getattr(instance, "input_info", None), "progressive_resolution", False
                    )
                    stage = "draft" if progressive else "main"
                    if kwargs.get("start_step", 0):
                        stage = "refinement"
                    total = _infer_total_steps(instance, getattr(instance, "scheduler", None))
                    state.begin_denoise(total, stage=stage)
                    try:
                        return orig_denoise(instance, *args, **kwargs)
                    finally:
                        state.reset()

                stack.enter_context(patch.object(runner_cls, "_denoise", wrapped_denoise))

            if runner_cls is not None and hasattr(runner_cls, "run_request"):
                orig_run_request = runner_cls.run_request

                def wrapped_run_request(instance, *args, **kwargs):
                    state.reset()
                    try:
                        return orig_run_request(instance, *args, **kwargs)
                    finally:
                        state.reset()

                stack.enter_context(patch.object(runner_cls, "run_request", wrapped_run_request))

            if scheduler_cls is not None and hasattr(scheduler_cls, "prepare_step"):
                orig_prepare = scheduler_cls.prepare_step

                def wrapped_prepare(instance, step_idx, *args, **kwargs):
                    total = _infer_total_steps(None, instance)
                    state.set_step(step_idx, total_steps=total)
                    return orig_prepare(instance, step_idx, *args, **kwargs)

                stack.enter_context(patch.object(scheduler_cls, "prepare_step", wrapped_prepare))

            stack.callback(state.reset)
            yield state


@torch.no_grad()
def _pool_blocks(x_bhsd: torch.Tensor, block_size: int, chunk_blocks: int = 256) -> torch.Tensor:
    """Mean-pool ``[B, H, S, D]`` along ``S`` into ``[B, H, ceil(S/block_size), D]`` FP32.

    Avoids padding/copying the full sequence tensor and handles partial tail blocks without
    zero-padding dilution.
    """
    B, H, S, D = x_bhsd.shape
    n_full = S // block_size
    rem = S - n_full * block_size
    n_blk = n_full + (1 if rem > 0 else 0)
    pooled = torch.empty((B, H, n_blk, D), device=x_bhsd.device, dtype=torch.float32)

    if n_full > 0:
        step = max(1, int(chunk_blocks))
        for b0 in range(0, n_full, step):
            b1 = min(b0 + step, n_full)
            s0 = b0 * block_size
            s1 = b1 * block_size
            view = x_bhsd[:, :, s0:s1, :].reshape(B, H, b1 - b0, block_size, D)
            pooled[:, :, b0:b1, :] = view.mean(dim=3, dtype=torch.float32)

    if rem > 0:
        tail = x_bhsd[:, :, n_full * block_size :, :]
        pooled[:, :, n_full, :] = tail.mean(dim=2, dtype=torch.float32)

    return pooled


@torch.no_grad()
def build_full_routing(
    B: int,
    H_q: int,
    N_q: int,
    N_k: int,
    device: torch.device,
) -> Tuple[torch.Tensor, None]:
    """Dense all-blocks routing table ``q2k_block_index`` ``[B, H_q, N_q, N_k]`` int32."""
    q2k = (
        torch.arange(N_k, device=device, dtype=torch.int32)
        .view(1, 1, 1, N_k)
        .expand(B, H_q, N_q, N_k)
        .contiguous()
    )
    return q2k, None


@torch.no_grad()
def build_topk_routing(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    *,
    block_size: Tuple[int, int] = (128, 64),
    keep_ratio: float = 0.25,
    softmax_scale: Optional[float] = None,
    local_window_blocks: int = 4,
    protected_head_blocks: int = 4,
    protected_tail_blocks: int = 4,
    q_chunk_blocks: int = 256,
    max_score_chunk_bytes: int = _DEFAULT_MAX_SCORE_CHUNK_BYTES,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Chunked, memory-bounded Q-block top-k routing with multimodal & local protection.

    Guarantees:
      - Peak block-score scratch <= ``max_score_chunk_bytes`` (default 64 MiB), safe for 30s (S=680K).
      - All head, tail, and local-window KV blocks are unconditionally selected.
      - Strictly unique, ascending-sorted int32 KV block indices per ``(b, h, qb)``.
      - Zero INT32 overflow (all offset/span arithmetic uses ``int64``).
    """
    bm, bn = parse_block_size(block_size)
    B, H_q, S_q, D = q_bhsd.shape
    _, H_kv, S_kv, _ = k_bhsd.shape
    dev = q_bhsd.device
    N_q = (S_q + bm - 1) // bm
    N_k = (S_kv + bn - 1) // bn
    if N_q == 0 or N_k == 0:
        return (
            torch.empty((B, H_q, N_q, 0), device=dev, dtype=torch.int32),
            torch.zeros((B, H_q, N_q), device=dev, dtype=torch.int32),
        )

    head_n = min(max(0, protected_head_blocks), N_k)
    tail_n = min(max(0, protected_tail_blocks), N_k)
    local_w = max(0, local_window_blocks)
    overlap_span = max(1, (bm + bn - 1) // bn)
    max_protected = min(N_k, head_n + tail_n + overlap_span + 2 * local_w)
    k_sel = max(1, min(N_k, max(int(math.ceil(N_k * keep_ratio)), max_protected)))

    if k_sel >= N_k:
        return build_full_routing(B, H_q, N_q, N_k, dev)

    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
    q_pooled = _pool_blocks(q_bhsd, bm, chunk_blocks=q_chunk_blocks)  # [B, H_q, N_q, D] fp32
    k_pooled = _pool_blocks(k_bhsd, bn, chunk_blocks=q_chunk_blocks)  # [B, H_kv, N_k, D] fp32
    k_pooled_t = k_pooled.transpose(-1, -2).contiguous()  # [B, H_kv, D, N_k]

    bytes_per_q_block = max(1, B * H_q * N_k * 4)
    chunk = max(1, min(int(q_chunk_blocks), max(1, int(max_score_chunk_bytes) // bytes_per_q_block)))

    q2k_block_index = torch.empty((B, H_q, N_q, k_sel), device=dev, dtype=torch.int32)
    q2k_block_num = torch.full((B, H_q, N_q), k_sel, device=dev, dtype=torch.int32)

    rep = H_q // H_kv
    k_arange = torch.arange(N_k, device=dev, dtype=torch.int64)[None, :]  # [1, N_k]
    tail_start = max(0, N_k - tail_n)

    for q0 in range(0, N_q, chunk):
        q1 = min(q0 + chunk, N_q)
        c = q1 - q0

        # GQA-native matmul without expanding K along head dimension.
        q_c = q_pooled[:, :, q0:q1, :]  # [B, H_q, c, D]
        if rep > 1:
            scores = torch.matmul(q_c.reshape(B, H_kv, rep * c, D), k_pooled_t).reshape(B, H_q, c, N_k)
        else:
            scores = torch.matmul(q_c, k_pooled_t)
        scores.mul_(scale)
        torch.nan_to_num_(scores, nan=-_SCORE_CLAMP, posinf=_SCORE_CLAMP, neginf=-_SCORE_CLAMP)
        scores.clamp_(-_SCORE_CLAMP, _SCORE_CLAMP)

        # Force-protect head & tail multimodal boundary blocks.
        if head_n > 0:
            scores[:, :, :, :head_n] = _PROTECTED_SENTINEL
        if tail_n > 0:
            scores[:, :, :, tail_start:] = _PROTECTED_SENTINEL

        # Force-protect local diagonal neighborhood blocks using int64 token spans.
        q_ids = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        tok_lo = q_ids * bm
        tok_hi = torch.clamp((q_ids + 1) * bm, max=S_kv) - 1
        tok_lo = torch.clamp(tok_lo, max=max(0, S_kv - 1))
        tok_hi = torch.clamp(tok_hi, min=0)
        loc_lo = (tok_lo // bn - local_w).clamp_min(0)[:, None]  # [c, 1]
        loc_hi = (tok_hi // bn + local_w).clamp_max(N_k - 1)[:, None]  # [c, 1]
        local_mask = (k_arange >= loc_lo) & (k_arange <= loc_hi)  # [c, N_k] bool
        scores.masked_fill_(local_mask[None, None, :, :], _PROTECTED_SENTINEL)

        top_idx = torch.topk(scores, k=k_sel, dim=-1, largest=True, sorted=False).indices
        top_idx = top_idx.sort(dim=-1).values.to(torch.int32)
        q2k_block_index[:, :, q0:q1, :] = top_idx
        del scores, top_idx, local_mask

    del q_pooled, k_pooled, k_pooled_t
    return q2k_block_index, q2k_block_num


def fold_attention_sinks_(
    out_bhsd: torch.Tensor,
    lse_bhs: torch.Tensor,
    sinks: Optional[torch.Tensor],
) -> torch.Tensor:
    """Fold per-head attention sink logits into ``out_bhsd`` in-place using natural-log ``lse_bhs``.

    ``out_bhsd``: ``[1, H_q, S, D]`` BF16/FP16.
    ``lse_bhs``:  ``[1, H_q, S]`` FP32 natural-log LSE (``-inf`` on empty rows -> factor 0).
    ``sinks``:    ``[H_q]`` FP32/BF16 per-head sink logit (or ``None``).
    """
    if sinks is None:
        return out_bhsd
    sink_col = sinks.to(device=lse_bhs.device, dtype=torch.float32).reshape(-1, 1)
    factor = torch.sigmoid(lse_bhs[0] - sink_col)
    out_bhsd[0].mul_(factor.to(out_bhsd.dtype).unsqueeze(-1))
    return out_bhsd


@torch.no_grad()
def bsa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    used_tokens: int,
    softmax_scale: Optional[float],
    *,
    config: Optional[SparseAttnConfig] = None,
    step_state: Optional[SparseStepState] = None,
    bsa_fn=None,
) -> Optional[torch.Tensor]:
    """MAGI-2 ``_flash_with_sinks`` drop-in adapter backed by MP31 BSA (or CPU reference).

    Args:
        q: ``[S_padded, H_q, 128]`` BF16/FP16.
        k, v: ``[S_padded, H_kv, 128]`` BF16/FP16 (GQA ``H_q % H_kv == 0``).
        sinks: ``[H_q]`` FP32/BF16 per-head sink logits or ``None``.
        used_tokens: Valid prefix token count ``<= S_padded`` (non-aligned supported).
        softmax_scale: Attention logit scale (defaults to ``1 / sqrt(128)``).
        config: ``SparseAttnConfig`` controlling full vs top-k mode, keep ratio, protection, etc.
        step_state: Optional ``SparseStepState``; returns ``None`` on dense schedule steps so
            the caller runs dense FA3 or SageAttention.
        bsa_fn: Optional custom BSA callable for testing; defaults to ``block_sparse_attention``.

    Returns:
        ``[S_padded, H_q, 128]`` tensor with exact sink folding and zeroed padding tail, or
        ``None`` when dense fallback should be used.
    """
    global _WARNED_UNAVAILABLE

    cfg = config if config is not None else SparseAttnConfig(mode="bsa")
    if not cfg.enabled:
        return None
    if step_state is not None and not step_state.should_use_sparse(cfg):
        return None

    used = int(used_tokens) if 0 < int(used_tokens) <= len(q) else len(q)
    if (
        not used
        or q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or q.shape[-1] != 128
        or k.shape != v.shape
        or k.shape[-1] != 128
        or q.dtype not in (torch.bfloat16, torch.float16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.shape[1] % k.shape[1] != 0
    ):
        return None

    if bsa_fn is None:
        if not bsa_available(q.device):
            if not _WARNED_UNAVAILABLE:
                _WARNED_UNAVAILABLE = True
                warnings.warn(
                    f"bsa_mp31 unavailable on {q.device}; falling back to dense/Sage attention",
                    RuntimeWarning,
                )
            return None
        bsa_fn = block_sparse_attention

    scale = (128 ** -0.5) if softmax_scale is None else float(softmax_scale)
    bm, bn = cfg.block_size
    H_q = q.shape[1]
    N_q = (used + bm - 1) // bm
    N_k = (used + bn - 1) // bn

    q_bhsd = q[:used].transpose(0, 1).unsqueeze(0).contiguous()
    k_bhsd = k[:used].transpose(0, 1).unsqueeze(0).contiguous()
    v_bhsd = v[:used].transpose(0, 1).unsqueeze(0).contiguous()

    if cfg.is_full or used <= cfg.min_tokens_for_sparse:
        q2k_idx, q2k_num = build_full_routing(1, H_q, N_q, N_k, q.device)
    else:
        q2k_idx, q2k_num = build_topk_routing(
            q_bhsd,
            k_bhsd,
            block_size=cfg.block_size,
            keep_ratio=cfg.keep_ratio,
            softmax_scale=scale,
            local_window_blocks=cfg.local_window_blocks,
            protected_head_blocks=cfg.protected_head_blocks,
            protected_tail_blocks=cfg.protected_tail_blocks,
            q_chunk_blocks=cfg.q_chunk_blocks,
            max_score_chunk_bytes=cfg.max_score_chunk_bytes,
        )

    out_bhsd, lse_bhs = bsa_fn(
        q_bhsd,
        k_bhsd,
        v_bhsd,
        q2k_block_index=q2k_idx,
        q2k_block_num=q2k_num,
        block_size=cfg.block_size,
        causal=False,
        softmax_scale=scale,
        return_lse=True,
    )
    del q_bhsd, k_bhsd, v_bhsd, q2k_idx, q2k_num

    fold_attention_sinks_(out_bhsd, lse_bhs, sinks)
    del lse_bhs

    out_shd = out_bhsd[0].transpose(0, 1).contiguous()
    del out_bhsd

    if used == len(q):
        return out_shd
    result = torch.zeros_like(q)
    result[:used] = out_shd
    return result


__all__ = [
    "SPARSE_MODES",
    "SparseAttnConfig",
    "SparseStepState",
    "bsa_attention",
    "build_full_routing",
    "build_topk_routing",
    "effective_dense_steps",
    "fold_attention_sinks_",
    "normalize_sparse_mode",
    "parse_dense_steps",
]
