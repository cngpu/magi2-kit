"""Packed-bank adapter for LightX2V ddc71f14. One model per worker."""

from bisect import bisect_left
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch

import torch
from safetensors import safe_open

from ...quantize.policy import EXPERT
from .decode import DecodeGuard, decode_hooks
from .streaming import Bank, ExpertStream, Layer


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


def _is_ep_sharded(dst, ep_suffixes):
    return dst.removesuffix("_scale").endswith(ep_suffixes)


def _merge_unit_lora(lora, raw, src_to_dst, unit):
    targets = [src for src in src_to_dst if lora.has_target(src)]
    if not targets:
        return
    with lora.session():
        for src in targets:
            dst = src_to_dst[src]
            weight = raw[dst]
            if weight.dtype == torch.float8_e4m3fn:
                scale_src = src + "_scale"
                if scale_src not in src_to_dst:
                    raise ValueError(
                        f"FP8 LoRA target {src} is missing scale tensor {scale_src} in unit {unit}"
                    )
                scale_dst = src_to_dst[scale_src]
                raw[dst], raw[scale_dst] = lora.apply_to_fp8_channel(src, weight, raw[scale_dst])
            elif weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
                if src + "_scale" in src_to_dst:
                    raise ValueError(
                        f"unexpected scale tensor for non-FP8 LoRA target {src} in unit {unit}"
                    )
                raw[dst] = lora.apply_to_bf16(src, weight)
            else:
                raise ValueError(
                    f"unsupported base weight dtype {weight.dtype} for LoRA target {src}"
                )


class LoraOnlyAdapter:
    """Dense-only LoRA merge adapter when routed experts use native LightX2V loading."""

    def __init__(self, row_range, lora):
        self.rows = row_range
        self.lora = lora

    def prepare(self, units, unit_names, ep_suffixes, stack):
        unit_names = list(unit_names)
        self.lora.reset()
        if not unit_names:
            self.lora.verify_all_applied()
            return
        last_idx = len(unit_names) - 1
        for idx, unit in enumerate(unit_names):
            raw = {}
            src_to_dst = {}
            for path, pairs in units[unit].items():
                with safe_open(path, framework="pt", device="cpu") as f:
                    for src, dst in pairs:
                        if _is_ep_sharded(dst, ep_suffixes) and self.rows is not None:
                            if self.lora.tracks_key(src):
                                raise ValueError(f"cannot apply LoRA to EP-sharded tensor {src}")
                            start, end = self.rows
                            raw[dst] = f.get_slice(src)[start:end]
                        else:
                            raw[dst] = f.get_tensor(src)
                            if self.lora.tracks_key(src):
                                src_to_dst[src] = dst
            _merge_unit_lora(self.lora, raw, src_to_dst, unit)
            if idx == last_idx:
                self.lora.verify_all_applied()
            yield raw

    def pack(self, block_idx, raw):
        return None


class ResidentAdapter:
    """Serve native dense leaves plus private packed banks to stream_magi2_units."""

    def __init__(self, recipe, row_range, device, registry, stream=None, lora=None):
        self.recipe = recipe
        self.rows = row_range or (0, recipe["heads"] * recipe["experts"])
        self.device = device
        self.registry = registry
        self.pending = {}
        self.stream = stream
        self.lora = lora

    def prepare(self, units, unit_names, ep_suffixes, stack):
        unit_names = list(unit_names)
        if self.lora is not None:
            self.lora.reset()
            if not unit_names:
                self.lora.verify_all_applied()
                return
        start, end = self.rows
        last_idx = len(unit_names) - 1
        for idx, unit in enumerate(unit_names):
            raw = {}
            src_to_dst = {}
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
                        elif _is_ep_sharded(dst, ep_suffixes):
                            if self.lora is not None and self.lora.tracks_key(src):
                                raise ValueError(f"cannot apply LoRA to EP-sharded tensor {src}")
                            raw[dst] = f.get_slice(src)[start:end]
                        else:
                            raw[dst] = f.get_tensor(src)
                            if self.lora is not None and self.lora.tracks_key(src):
                                src_to_dst[src] = dst
            if self.lora is not None:
                _merge_unit_lora(self.lora, raw, src_to_dst, unit)
                if idx == last_idx:
                    self.lora.verify_all_applied()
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


def _routed(tokens, gate, bias, layer, backend, a8, stats=None):
    t, h, d = tokens.shape
    if not t:
        return torch.empty_like(tokens)
    e = gate.numel() // (h * d)
    ids, weights = backend.route(tokens, gate.reshape(h, e, d), bias.reshape(h, e))
    local_ids = ids if stats is not None else None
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
    if stats is not None:
        original_counts = counts[inverse] if len(layer.banks) == 2 else counts
        stats.record(layer, local_ids, weights, e, original_counts)
    if a8 and len(layer.banks) == 1 and hasattr(backend, "try_fused"):
        result = backend.try_fused(x, counts, order, weights, layer.banks[0], layer.rotation)
        if result is not None:
            return result.view(h, t, d).transpose(0, 1).to(tokens.dtype).contiguous()
    rows = order // 8
    y = x.new_empty((len(rows), d))
    offset = base = 0
    for bank in layer.banks:
        lens = counts[base : base + len(bank.up)]
        stop = len(rows) if len(layer.banks) == 1 else offset + int(lens.sum())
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

            gu = mm(x.index_select(0, rows[offset:stop]), bank.up, bank.up_scale, bank.up_kind)
            if bank.up_kind != "fp8_channel":
                gu = _interleave(gu)
            act = backend.swiglu7(gu)
            del gu
            y[order[offset:stop]] = mm(act, bank.down, bank.down_scale, bank.down_kind).to(y.dtype)
        base += len(bank.up)
        offset = stop
    out = (y.view(h, t, 8, d).float() * weights.unsqueeze(-1)).sum(2)
    return out.transpose(0, 1).to(tokens.dtype).contiguous()


@contextmanager
def lora_hooks(model, lora):
    """Install a dense-only LoRA merge adapter on LightX2V's native loader."""

    def adapter(instance):
        return LoraOnlyAdapter(instance.shard.row_range, lora)

    with patch.object(model, "_checkpoint_adapter", adapter, create=True):
        yield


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
    lora=None,
):
    """Scoped changes to the current torchrun worker, restored on all exit paths."""
    registry = {}
    guard = DecodeGuard(registry)
    stream = None
    channel_layer = None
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
        return ResidentAdapter(
            recipe, instance.shard.row_range, instance.device, registry, stream, lora=lora
        )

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
        chunk = max(1, 2**30 // (num_heads * 8 * first.up.shape[1] * 2))
        out = torch.empty_like(tokens)
        with stream.acquire(layer) if stream is not None else nullcontext(layer) as active:
            for dst, x in zip(out.split(chunk), tokens.split(chunk)):
                dst.copy_(_routed(x, gate_fp32, expert_bias, active, backend, a8, stats))
        return out

    with ExitStack() as stack:
        stack.callback(registry.clear)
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
