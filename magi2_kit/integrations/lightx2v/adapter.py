"""Packed-bank adapter for LightX2V ddc71f14. One model per worker."""

from bisect import bisect_left
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
import os
from unittest.mock import patch

import torch
from safetensors import safe_open

from ...quantize.policy import EXPERT
from .decode import DecodeGuard, decode_hooks
from .moe_profiler import MoeProfiler, env_profile_path
from .streaming import Bank, ExpertStream, Layer

_W13_BUDGET_BYTES = 2**30
_PADDED_ALIGN = {"fp4_g32": 256, "int4_g128": 128}


def _interleave(x):
    return x.unflatten(1, (2, -1)).transpose(1, 2).flatten(1, 2).contiguous()


def _kind(recipe, layer, projection):
    if (
        layer in recipe["layers"]
        or len(recipe["hot"].get(str(layer), [])) == recipe["heads"] * recipe["experts"]
    ):
        return "fp8_channel"
    return recipe.get("projections", {}).get(projection, recipe["format"])


def logical_shapes(shapes, recipe):
    shapes = shapes.copy()
    for key, shape in shapes.items():
        match = EXPERT.fullmatch(key)
        if match and _kind(recipe, int(match[1]), "W_" + match[2]) in ("int4_g128", "fp4_g32"):
            rows = shape[0] + shapes.get(key + "_fp8", (0,))[0]
            shapes[key] = (rows, shape[1], shape[2] * 2)
    return shapes


class ResidentAdapter:
    """Serve native dense leaves plus private packed banks to stream_magi2_units."""

    def __init__(self, recipe, row_range, device, registry, stream=None):
        self.recipe = recipe
        self.rows = row_range or (0, recipe["heads"] * recipe["experts"])
        self.device = device
        self.registry = registry
        self.pending = {}
        self.stream = stream

    def prepare(self, units, unit_names, ep_suffixes, stack):
        start, end = self.rows
        for unit in unit_names:
            raw = {}
            layer = unit.split(".")[-1]
            hot = self.recipe["hot"].get(layer, [])
            a, b = bisect_left(hot, start), bisect_left(hot, end)
            split = bool(hot) and len(hot) < self.recipe["heads"] * self.recipe["experts"]
            self.local_hot = [i - start for i in hot[a:b]] if split else []
            for path, pairs in units[unit].items():
                with safe_open(path, framework="pt", device="cpu") as f:
                    for src, dst in pairs:
                        root = src.removesuffix("_scale")
                        if EXPERT.fullmatch(root.removesuffix("_fp8").removesuffix("_channel")):
                            lo, hi = (start, end)
                            if split:
                                lo, hi = (a, b) if root.endswith("_fp8") else (start - a, end - b)
                            if hi > lo:
                                self.pending[src.rsplit(".", 1)[1]] = f.get_slice(src)[lo:hi]
                        elif dst.endswith(ep_suffixes):
                            raw[dst] = f.get_slice(src)[start:end]
                        else:
                            raw[dst] = f.get_tensor(src)
            yield raw

    def pack(self, block_idx, raw):
        if not self.pending:
            return None
        streamed = self.stream is not None and block_idx >= self.stream.first

        def store(t):
            return self.stream.host_tensor(t) if streamed else t.to(self.device)

        banks = []
        for suffix in ("", "_fp8"):
            if "W_gate_up" + suffix not in self.pending:
                continue

            up, down = (
                ("fp8_channel", "fp8_channel")
                if suffix
                else (
                    _kind(self.recipe, block_idx, "W_gate_up"),
                    _kind(self.recipe, block_idx, "W_down"),
                )
            )

            def pair(key, kind, suffix=suffix):
                q = self.pending.pop(key + suffix)
                s = self.pending.pop(key + suffix + "_scale")
                if kind == "fp8_channel" and key == "W_gate_up":
                    q, s = _interleave(q), _interleave(s)
                s = store(s)
                if kind == "fp4_g32":
                    s = (s, store(self.pending.pop(key + "_channel_scale")))
                return store(q), s

            banks.append(Bank(up, down, *pair("W_gate_up", up), *pair("W_down", down)))
        if self.pending or not banks or sum(len(x.up) for x in banks) != self.rows[1] - self.rows[0]:
            raise ValueError(f"inconsistent packed expert rows at layer {block_idx}")
        layer = Layer(
            banks,
            self.local_hot,
            self.recipe["rotation"],
            block_idx,
            self.rows[0] // self.recipe["experts"],
        )
        w13, w2 = self.stream.register(layer) if streamed else (banks[0].up, banks[0].down)
        self.registry[layer.key()] = layer
        prefix = f"blocks.{block_idx}.mlp.moe_mlp.experts."
        return {prefix + "w13_weight": w13, prefix + "w2": w2}


def _has_padded_bank(layer) -> bool:
    return any(b.up_kind in _PADDED_ALIGN or b.down_kind in _PADDED_ALIGN for b in layer.banks)


def _plan_moe_chunks(num_tokens: int, num_heads: int, up_width: int, padded: bool) -> tuple[int, int]:
    """Choose (head_group, token_chunk) within the W13 BF16 output budget.

    For padded expert formats (fp4_g32 align=256, int4_g128 align=128), slicing
    heads before tokens keeps rows per expert high across 1/2/4/8-GPU EP.
    """
    if num_tokens <= 0 or num_heads <= 0:
        return max(1, num_heads), max(1, num_tokens)
    max_th = max(1, _W13_BUDGET_BYTES // (8 * up_width * 2))
    if not padded or num_heads == 1:
        return num_heads, max(1, max_th // num_heads)
    head_group = min(num_heads, max(1, max_th // num_tokens))
    max_t = max(1, max_th // head_group)
    if num_tokens <= max_t:
        return head_group, num_tokens
    n_chunks = (num_tokens + max_t - 1) // max_t
    token_chunk = (num_tokens + n_chunks - 1) // n_chunks
    return head_group, token_chunk


def _slice_scale(scale, lo: int, hi: int):
    if scale is None:
        return None
    if isinstance(scale, tuple):
        return tuple(s[lo:hi] for s in scale)
    return scale[lo:hi]


def _slice_bank(bank: Bank, lo: int, hi: int) -> Bank:
    return Bank(
        bank.up_kind,
        bank.down_kind,
        bank.up[lo:hi],
        _slice_scale(bank.up_scale, lo, hi),
        bank.down[lo:hi],
        _slice_scale(bank.down_scale, lo, hi),
    )


def _slice_layer_heads(layer: Layer, h0: int, h1: int, num_experts: int) -> Layer:
    lo_e = h0 * num_experts
    hi_e = h1 * num_experts
    if len(layer.banks) == 1:
        return replace(layer, banks=[_slice_bank(layer.banks[0], lo_e, hi_e)], hot=[])
    if len(layer.banks) == 2:
        hot = layer.hot
        if any(hot[i] > hot[i + 1] for i in range(len(hot) - 1)):
            hot = sorted(hot)
        a = bisect_left(hot, lo_e)
        b = bisect_left(hot, hi_e)
        cold_lo, cold_hi = lo_e - a, hi_e - b
        banks = []
        if cold_hi > cold_lo:
            banks.append(_slice_bank(layer.banks[0], cold_lo, cold_hi))
        if b > a:
            banks.append(_slice_bank(layer.banks[1], a, b))
        sub_hot = [idx - lo_e for idx in hot[a:b]] if len(banks) == 2 else []
        return replace(layer, banks=banks, hot=sub_hot)
    raise ValueError(f"unsupported bank count {len(layer.banks)}")


def _padded_rows(counts: torch.Tensor, kind: str) -> int:
    align = _PADDED_ALIGN.get(kind, 1)
    if align <= 1:
        return int(counts.sum().item())
    return int((((counts + align - 1) // align) * align).sum().item())


def _routed(
    tokens,
    gate,
    bias,
    layer,
    backend,
    a8,
    stats=None,
    *,
    profiler=None,
    head_start=0,
    total_heads=None,
):
    t, h, d = tokens.shape
    if not t:
        return torch.empty_like(tokens)
    e = gate.numel() // (h * d)
    t0 = profiler.begin(tokens.device) if profiler is not None else 0.0
    ids, weights = backend.route(
        tokens, gate.reshape(h, e, d), None if bias is None else bias.reshape(h, e)
    )
    if profiler is not None:
        profiler.end("route", t0, tokens.device)
        t0 = profiler.begin(tokens.device)
    local_ids = ids if stats is not None else None
    if h == 1:
        ids = ids.flatten()
    else:
        ids = (ids + torch.arange(h, device=tokens.device)[:, None, None] * e).flatten()
    x = tokens.transpose(0, 1).reshape(h * t, d)
    if len(layer.banks) == 2:
        indices = torch.arange(h * e, device=x.device)
        mask = torch.zeros(h * e, dtype=torch.bool, device=x.device)
        mask[layer.hot] = True
        indices = torch.cat([indices[~mask], indices[mask]])
        inverse = torch.empty_like(indices)
        inverse[indices] = torch.arange(len(indices), device=x.device)
        ids = inverse[ids]
    sorted_ids, order = ids.sort()
    counts = torch.bincount(sorted_ids, minlength=h * e).int()
    if profiler is not None:
        profiler.end("layout", t0, tokens.device)
    if stats is not None:
        original_counts = counts[inverse] if len(layer.banks) == 2 else counts
        stats.record(
            layer,
            local_ids,
            weights,
            e,
            original_counts,
            head_start=head_start,
            total_heads=total_heads,
        )
    if a8 and len(layer.banks) == 1 and hasattr(backend, "try_fused"):
        if profiler is not None:
            result = backend.try_fused(
                x, counts, order, weights, layer.banks[0], layer.rotation, profiler=profiler
            )
        else:
            result = backend.try_fused(x, counts, order, weights, layer.banks[0], layer.rotation)
        if result is not None:
            return result.view(h, t, d).transpose(0, 1).to(tokens.dtype).contiguous()
    rows = order // 8
    y = x.new_empty((len(rows), d))
    offset = base = 0
    m_pad_w13 = m_pad_w2 = 0
    for bank in layer.banks:
        lens = counts[base : base + len(bank.up)]
        stop = len(rows) if len(layer.banks) == 1 else offset + int(lens.sum())
        if profiler is not None:
            m_pad_w13 += _padded_rows(lens, bank.up_kind)
            m_pad_w2 += _padded_rows(lens, bank.down_kind)
        if stop > offset:

            def mm(activation, q, s, kind, lens=lens):
                return backend.grouped_mm(
                    activation,
                    q,
                    s,
                    lens,
                    kind,
                    rotation=layer.rotation if kind in ("fp4_g32", "int4_g128") else 0,
                    a8=a8 or kind.startswith("fp"),
                )

            t0 = profiler.begin(x.device) if profiler is not None else 0.0
            gathered = x.index_select(0, rows[offset:stop])
            if profiler is not None:
                profiler.end("gather_w13", t0, x.device)
                t0 = profiler.begin(x.device)
            gu = mm(gathered, bank.up, bank.up_scale, bank.up_kind)
            del gathered
            if profiler is not None:
                profiler.end("w13_gemm", t0, x.device)
                t0 = profiler.begin(x.device)
            if bank.up_kind != "fp8_channel":
                gu = _interleave(gu)
            act = backend.swiglu7(gu)
            del gu
            if profiler is not None:
                profiler.end("swiglu_w2", t0, x.device)
                t0 = profiler.begin(x.device)
            down_out = mm(act, bank.down, bank.down_scale, bank.down_kind).to(y.dtype)
            del act
            if profiler is not None:
                profiler.end("w2_gemm", t0, x.device)
                t0 = profiler.begin(x.device)
            y[order[offset:stop]] = down_out
            if profiler is not None:
                profiler.end("combine", t0, x.device)
        base += len(bank.up)
        offset = stop
    if profiler is not None:
        profiler.record_rows(len(rows), m_pad_w13, m_pad_w2)
        t0 = profiler.begin(x.device)
    out = (y.view(h, t, 8, d).float() * weights.unsqueeze(-1)).sum(2)
    out = out.transpose(0, 1).to(tokens.dtype).contiguous()
    if profiler is not None:
        profiler.end("combine", t0, x.device)
    return out


@contextmanager
def hooks(
    model,
    io,
    modules,
    recipe,
    backend,
    a8,
    *,
    sage=False,
    resident=None,
    runner_cls=None,
    stats=None,
    profiler=None,
):
    """Scoped changes to the current torchrun worker, restored on all exit paths."""
    registry = {}
    guard = DecodeGuard(registry)
    stream = None
    channel_layer = None
    env_profile_out = None
    active_profiler = profiler
    if active_profiler is None:
        env_profile_out = env_profile_path()
        if env_profile_out is not None:
            active_profiler = MoeProfiler()
    kernels = modules[0]
    original_flash = getattr(kernels, "_flash_with_sinks", None)
    original_route = getattr(kernels, "_route_tokens_torch", None)

    def route(
        tokens,
        gate,
        bias,
        top_k,
        route_scale,
        route_norm,
        score_func,
        num_heads,
        num_experts,
        reference_precision=False,
    ):
        if (
            top_k != 8
            or not route_norm
            or score_func != "sigmoid"
            or abs(route_scale - 5.16) > 1e-5
            or reference_precision
        ):
            return original_route(
                tokens,
                gate,
                bias,
                top_k,
                route_scale,
                route_norm,
                score_func,
                num_heads,
                num_experts,
                reference_precision,
            )
        result = backend.route(
            tokens, gate.view(num_heads, num_experts, -1), bias.view(num_heads, num_experts)
        )

        if stats is not None and channel_layer is not None:
            stats.record(channel_layer, *result, num_experts)
        return result

    def flash(q, k, v, sinks, used_tokens, softmax_scale):
        from mate import sage_attn_quantized

        from ...backends.musa_mp31 import sage_attention

        out = sage_attention(sage_attn_quantized, q, k, v, sinks, used_tokens, softmax_scale)
        return original_flash(q, k, v, sinks, used_tokens, softmax_scale) if out is None else out

    original_ops = [mod.magi2_mh_moe_ranked_op for mod in modules]

    def adapter(instance):
        nonlocal stream
        if instance.config.get("cpu_offload") or instance.config.get("use_compile"):
            raise ValueError("kit packed banks require eager DiT without upstream offload")
        if resident is not None:
            if stream is not None:
                raise RuntimeError("one streaming model per worker")
            stream = ExpertStream(instance.device, resident)
            guard.stream = stream
        return ResidentAdapter(recipe, instance.shard.row_range, instance.device, registry, stream)

    def ranked(
        tokens,
        gate3,
        gate_fp32,
        expert_bias,
        w13,
        w2,
        top_k,
        route_scale,
        route_norm,
        score_func,
        num_heads,
        num_experts,
        w13_scale=None,
        w2_scale=None,
        activation_qmax=None,
        reference_precision=False,
    ):
        nonlocal channel_layer
        layer = registry[w13.data_ptr()]
        first = layer.banks[0]
        if (
            len(layer.banks) == 1
            and first.up_kind == "fp8_channel"
            and tokens.device.type == "musa"
            and getattr(backend, "name", "") != "torch"
        ):
            channel_layer = layer
            try:
                return original_ops[0](
                    tokens,
                    gate3,
                    gate_fp32,
                    expert_bias,
                    w13,
                    w2,
                    top_k,
                    route_scale,
                    route_norm,
                    score_func,
                    num_heads,
                    num_experts,
                    first.up_scale,
                    first.down_scale,
                    activation_qmax,
                    reference_precision,
                )
            finally:
                channel_layer = None
        if (top_k, route_norm, score_func) != (8, True, "sigmoid") or abs(route_scale - 5.16) > 1e-5:
            raise ValueError("unsupported routing parameters")
        num_tokens = tokens.shape[0]
        if not num_tokens:
            return torch.empty_like(tokens)
        head_group, token_chunk = _plan_moe_chunks(
            num_tokens, num_heads, first.up.shape[1], _has_padded_bank(layer)
        )
        if active_profiler is not None:
            num_h_chunks = (num_heads + head_group - 1) // head_group
            num_t_chunks = (num_tokens + token_chunk - 1) // token_chunk
            active_profiler.record_call(
                layer_index=layer.index,
                num_tokens=num_tokens,
                num_heads=num_heads,
                head_group=head_group,
                token_chunk=token_chunk,
                num_chunks=num_h_chunks * num_t_chunks,
                up_kind=first.up_kind,
                down_kind=first.down_kind,
            )
        out = torch.empty_like(tokens)
        with stream.acquire(layer) if stream is not None else nullcontext(layer) as active:
            if head_group >= num_heads:
                for dst, x in zip(out.split(token_chunk), tokens.split(token_chunk)):
                    dst.copy_(
                        _routed(
                            x,
                            gate_fp32,
                            expert_bias,
                            active,
                            backend,
                            a8,
                            stats,
                            profiler=active_profiler,
                        )
                    )
            else:
                d = tokens.shape[2]
                gate_heads = gate_fp32.reshape(num_heads, num_experts, d)
                bias_heads = (
                    None if expert_bias is None else expert_bias.reshape(num_heads, num_experts)
                )
                for h0 in range(0, num_heads, head_group):
                    h1 = min(h0 + head_group, num_heads)
                    sub_layer = _slice_layer_heads(active, h0, h1, num_experts)
                    gate_h = gate_heads[h0:h1]
                    bias_h = None if bias_heads is None else bias_heads[h0:h1]
                    tok_h = tokens[:, h0:h1]
                    out_h = out[:, h0:h1]
                    for dst, x in zip(out_h.split(token_chunk), tok_h.split(token_chunk)):
                        dst.copy_(
                            _routed(
                                x,
                                gate_h,
                                bias_h,
                                sub_layer,
                                backend,
                                a8,
                                stats,
                                profiler=active_profiler,
                                head_start=h0,
                                total_heads=num_heads,
                            )
                        )
        return out

    with ExitStack() as stack:
        stack.callback(registry.clear)
        if env_profile_out is not None and active_profiler is not None:
            rank = int(os.environ.get("RANK", "0"))
            stack.callback(lambda: active_profiler.save_single(env_profile_out, rank=rank))
        if resident is not None:
            transformer = modules[1].Magi2TransformerInfer
            original_block = transformer.run_block

            def block(self, block_idx, *args, **kwargs):
                stream.before_block(block_idx)
                return original_block(self, block_idx, *args, **kwargs)

            stack.enter_context(patch.object(transformer, "run_block", block))
            stack.callback(lambda: stream.close() if stream is not None else None)
        if sage:
            if original_flash is None:
                raise RuntimeError("LightX2V sink attention ABI changed")
            stack.enter_context(patch.object(kernels, "_flash_with_sinks", flash))
        if original_route is not None:
            stack.enter_context(patch.object(kernels, "_route_tokens_torch", route))
        if runner_cls is not None:
            stack.enter_context(decode_hooks(runner_cls, guard))
        original_shapes = io.checkpoint_shapes
        stack.enter_context(
            patch.object(
                io, "checkpoint_shapes", lambda path: logical_shapes(original_shapes(path), recipe)
            )
        )
        stack.enter_context(patch.object(model, "_checkpoint_adapter", adapter, create=True))
        for mod in modules:
            stack.enter_context(patch.object(mod, "magi2_mh_moe_ranked_op", ranked))
        yield


def _chunked_per_token_quant_fp8(orig, max_elems=16_777_216):
    def wrapped(input_tensor, qmax=448.0, eps=1e-12, output=None):
        if input_tensor.ndim != 2 or input_tensor.numel() <= max_elems:
            return orig(input_tensor, qmax=qmax, eps=eps, output=output)
        rows, cols = input_tensor.shape
        chunk = max(1, max_elems // max(cols, 1))
        out = (
            torch.empty((rows, cols), device=input_tensor.device, dtype=torch.float8_e4m3fn)
            if output is None
            else output
        )
        scales = torch.empty((rows, 1), device=input_tensor.device, dtype=torch.float32)
        for start in range(0, rows, chunk):
            end = min(start + chunk, rows)
            _, s_part = orig(input_tensor[start:end], qmax=qmax, eps=eps, output=out[start:end])
            scales[start:end].copy_(s_part)
        return out, scales

    return wrapped


@contextmanager
def fp8_backbone(moe_cls):
    """Keep upstream shared FP8 projections but let the kit own all routed scales."""
    init = moe_cls.__init__

    def build(self, prefix, *, create_cuda_buffer=False, fp8=False, online_quantization=False):
        if not fp8 or online_quantization:
            raise ValueError("FP4 with FP8 backbone requires offline fp8-triton projections")
        init(self, prefix, create_cuda_buffer=create_cuda_buffer, fp8=False, online_quantization=False)
        # _infer_moe_mlp selects shared MMWeight scales via fp8 and routed leaves via has_scales.
        self.fp8 = True

    with ExitStack() as stack:
        stack.enter_context(patch.object(moe_cls, "__init__", build))
        try:
            import importlib

            fp8_mod = importlib.import_module("lightx2v_platform.ops.mm.mthreads_musa.fp8_scaled_mm")
            w8a8_mod = importlib.import_module("lightx2v_platform.ops.mm.mthreads_musa.w8a8")

            wrapped = _chunked_per_token_quant_fp8(fp8_mod.per_token_quant_fp8)
            stack.enter_context(patch.object(fp8_mod, "per_token_quant_fp8", wrapped))
            stack.enter_context(patch.object(w8a8_mod, "per_token_quant_fp8", wrapped))
        except ImportError:
            pass
        yield
