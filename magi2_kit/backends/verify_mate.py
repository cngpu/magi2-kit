"""Single-card MATE smoke test with deterministic synthetic operands and a CPU oracle."""

import json
import math

import torch

from ..quantize.formats import quantize_fp4, quantize_tensor
from .musa_mp31 import mate_route, sage_attention
from .torch_ref import TorchBackend


def _check(name, actual, expected, tolerance):
    ref = expected.float().cpu()
    err = float((actual.float().cpu() - ref).norm() / ref.norm().clamp_min(1e-12))
    if not math.isfinite(err) or err > tolerance:
        raise RuntimeError(f"{name} relative L2 {err} exceeds {tolerance}")
    return err


def check_gemms(backend, device):
    gen = torch.Generator().manual_seed(42)
    counts = torch.tensor([0, 37, 0, 150], dtype=torch.int32)
    oracle = TorchBackend(mate_layout=True)
    report = {}
    for projection, n, k in [("w13", 4096, 512), ("w2", 512, 2048)]:
        x = torch.randn(187, k, generator=gen).bfloat16()
        w = (torch.randn(4, n, k, generator=gen) / math.sqrt(k)).bfloat16()
        for kind in ["fp8_block128", "int4_g128", "fp4_g32"]:
            if kind == "fp4_g32":
                q, e, c = quantize_fp4(w)
                scale = e, c
                gpu_scale = e.to(device), c.to(device)
            else:
                q, scale = quantize_tensor(w, kind)
                gpu_scale = scale.to(device)
            expected = oracle.grouped_mm(x, q, scale, counts, kind, a8=True)
            actual = backend.grouped_mm(
                x.to(device), q.to(device), gpu_scale, counts.to(device), kind, a8=True
            )
            name = f"{projection}.{kind}"
            report[name] = _check(name, actual, expected, 0.01)
    return report


def check_gate_and_sinks(gate_fn, sage_fn, device):
    gen = torch.Generator().manual_seed(79)
    x = torch.randn(128, 2, 512, generator=gen).bfloat16().to(device)
    gate = (torch.randn(2, 256, 512, generator=gen) / math.sqrt(512)).to(device)
    bias = (torch.randn(2, 256, generator=gen) * 0.1).to(device)
    ids, w = mate_route(gate_fn, x, gate, bias)
    ref_ids, ref_w = TorchBackend().route(x, gate, bias)
    ids, order = ids.sort()
    ref_ids, ref_order = ref_ids.sort()
    if not torch.equal(ids, ref_ids):
        raise RuntimeError("MATE router top-8 differs from Torch")
    route_err = _check("gate", w.gather(-1, order), ref_w.gather(-1, ref_order), 1e-5)

    q, k, v = (torch.randn(256, h, 128, generator=gen).bfloat16() for h in (8, 1, 1))
    sinks = torch.linspace(3.0, 8.0, 8)
    scale = 1 / math.sqrt(128)
    scores = torch.einsum("thd,sd->hts", q.float(), k[:, 0].float()) * scale
    prob = torch.cat((scores, sinks[:, None, None].expand(-1, 256, 1)), dim=-1).softmax(-1)
    expected = torch.einsum("hts,sd->thd", prob[:, :, :-1], v[:, 0].float())
    actual = sage_attention(
        sage_fn, q.to(device), k.to(device), v.to(device), sinks.to(device), 256, scale
    )
    return {"gate": route_err, "sage_sinks": _check("sage_sinks", actual, expected, 0.1)}


def _time(fn, device, repeats):
    import time

    sync = getattr(torch, device).synchronize if device != "cpu" else lambda: None
    fn()
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync()
    return (time.perf_counter() - start) * 1000 / repeats


def _compare_quant(name, actual, ref):
    q, s = (x.cpu() for x in actual)
    rq, rs = ref
    if q.dtype != rq.dtype or q.shape != rq.shape or s.shape != rs.shape or s.dtype != rs.dtype:
        raise RuntimeError(f"invalid {name} quantized output layout")

    def decoded(data, scale):
        return data.float().unflatten(1, (scale.shape[1], -1)) * scale.unsqueeze(-1)

    return dict(
        relative_l2=_check(name, decoded(q, s), decoded(rq, rs), 0.01),
        scale_relative_l2=_check(name, s, rs, 2e-5),
        scale_max_abs=float((s - rs).abs().max()),
        byte_match=float((q.view(torch.uint8) == rq.view(torch.uint8)).float().mean()),
    )


def _cases(device, rows, ops, native=None):
    from ..quantize.hadamard import fwht
    from .base import quantize_activations_fp8
    from .torch_ref import reference_swiglu7

    gen = torch.Generator().manual_seed(503)
    # Generate on CPU so both sides see the same BF16 inputs.
    x = torch.randn(rows // 8, 512, generator=gen).bfloat16().to(device)
    order = torch.randperm(rows, generator=gen).to(device)
    tok = order // 8
    pad = torch.arange(rows, device=device) + 32
    inv = order.argsort()
    p = torch.rand(rows, generator=gen).to(device)
    ps = p[order]
    padded = rows + 64

    def gather_ref(rot, block):
        a = x.index_select(0, tok).float()
        a = fwht(a, rot) if rot else a
        if not block:
            a = a.new_zeros((padded, 512)).index_copy_(0, pad, a)
        return quantize_activations_fp8(a, block_k=128 if block else None)

    def gather(rot, block):
        if native is not None:
            return native.gather(x, tok, None if block else pad, rows if block else padded, rot, block)
        if block:
            return ops.fused_gather_fp8_block128(x, tok)
        return ops.fused_gather_fwht_pad_fp8_token(x, tok, pad, padded, rot)

    for block, rot in [(True, 0), (False, 0), (False, 128), (False, 256)]:
        suffix = "block128" if block else f"token_h{rot}"
        yield f"gather.{suffix}", lambda: gather_ref(rot, block), lambda: gather(rot, block)
    gu = torch.randn(rows, 4096, generator=gen, dtype=torch.bfloat16).to(device)

    def act_ref(rot, block):
        g, u = gu.float().chunk(2, -1)
        a = reference_swiglu7(torch.stack((g, u), -1).flatten(1))
        return quantize_activations_fp8(fwht(a, rot) if rot else a, block_k=128 if block else None)

    def act(rot, block):
        if native is not None:
            return native.swiglu(gu, block, rot, None, None, rows)
        if block:
            return ops.fused_swiglu7_fp8_block128(gu, interleaved=False)
        return ops.fused_swiglu7_fwht_fp8_token(gu, rot, interleaved=False)

    for block, rot in [(True, 0), (False, 0), (False, 128), (False, 256)]:
        suffix = "block128" if block else f"token_h{rot}"
        yield f"swiglu.{suffix}", lambda: act_ref(rot, block), lambda: act(rot, block)
    y = torch.randn(padded, 512, generator=gen).bfloat16().to(device)
    direct = pad[inv]

    def combine_ref():
        return (y[direct].float().view(-1, 8, 512) * p.view(-1, 8, 1)).sum(1).bfloat16()

    def combine():
        if native is not None:
            return native.combine(y, direct, p)
        return ops.fused_unpad_weighted_combine(y, pad, tok, ps, rows // 8, order_inv=inv)

    yield "combine", combine_ref, combine


@torch.inference_mode()
def verify_fused(device="musa", *, rows=8192, repeats=5, require_native=False, skip_triton=False):
    from ..kernels.musa_mp31 import native_ops
    from .musa_mp31 import fused_ops

    if rows <= 0 or rows % 32 or repeats < 1:
        raise ValueError("use a positive multiple of 32 rows and at least one repeat")
    probe = torch.empty(1, 512, dtype=torch.bfloat16, device=device)
    native = native_ops(probe)
    if require_native and native is None:
        raise RuntimeError("mp_31 mcc library unavailable")
    implementations = {}
    if native is not None:
        implementations["mcc"] = native
    if fused_ops._triton(probe) and not skip_triton:
        implementations["triton"] = None
    if not implementations:
        if skip_triton and device != "cpu" and fused_ops._triton(probe):
            raise RuntimeError("no native kernel and Triton explicitly disabled")
        implementations["torch"] = None
    result = {}
    for impl, api in implementations.items():
        oracle = _cases("cpu", 128, fused_ops)
        small = _cases(device, 128, fused_ops, api)
        bench = _cases(device, rows, fused_ops, api)
        for (name, ref, _), (_, _, test), (_, eager, fast) in zip(oracle, small, bench):
            key = f"{impl}.{name}"
            expected, actual = ref(), test()
            score = (
                _compare_quant(key, actual, expected)
                if isinstance(expected, tuple)
                else dict(relative_l2=_check(key, actual, expected, 0.005))
            )
            ms = _time(fast, device, repeats)
            baseline = _time(eager, device, repeats)
            result[key] = {**score, "ms": ms, "eager_ms": baseline, "speedup": baseline / ms}
    return dict(rows=rows, implementations=list(implementations), results=result)


@torch.inference_mode()
def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "musa"], default="musa")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--skip-triton", action="store_true")
    args = parser.parse_args()
    report = {"device": args.device}
    if args.device == "musa":
        import torch_musa  # noqa: F401

        from .musa_mp31 import MusaMp31Backend

        if not torch.musa.is_available():
            raise RuntimeError("MUSA device required")
        import mate
        from mate import gemm

        for op in ("ragged_m_moe_gemm_8bit", "ragged_moe_gemm_mixed_dtype"):
            if not callable(getattr(gemm, op, None)):
                raise RuntimeError(f"missing mate.gemm.{op}")
        result = check_gemms(MusaMp31Backend(allow_fallback=False), "musa")
        result.update(check_gate_and_sinks(mate.moe_fused_gate, mate.sage_attn_quantized, "musa"))
        report.update(device=torch.musa.get_device_name(0), relative_l2=result)
    report["fused"] = verify_fused(**vars(args))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
