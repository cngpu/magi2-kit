import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from magi2_kit.kernels import musa_mp31 as jit


def test_jit_atomic_hashed_build(tmp_path, monkeypatch):
    source = tmp_path / "test.mu"
    source.write_bytes(b"test1")
    cache = tmp_path / "cache"
    calls = []

    def compile(argv, **options):
        assert "--offload-arch=mp_31" in argv and "-shared" in argv
        calls.append(argv)
        Path(argv[argv.index("-o") + 1]).write_bytes(b"mock")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(jit.subprocess, "run", compile)
    args = (source, sys.executable, cache)
    a = jit.build(*args)
    assert a == jit.build(*args) and len(calls) == 1
    source.write_bytes(b"test2")
    assert jit.build(*args) != a and len(calls) == 2
    assert a.read_bytes() == b"mock" and len(list(cache.glob("*.so"))) == 2


def test_no_compiler_no_jit(monkeypatch):
    jit.load_library.cache_clear()
    monkeypatch.setattr(jit.shutil, "which", lambda _: None)
    assert jit.load_library() is None
    assert jit.native_ops(torch.ones(2, 512)) is None
    jit.load_library.cache_clear()


def test_jit_launch_types_and_errors():
    class Fun:
        def __call__(self, *args):
            return 7

    lib = SimpleNamespace(
        launch_gather_fp8_d512=Fun(),
        launch_swiglu7_fp8_h2048=Fun(),
        launch_unpad_weighted_combine_d512_k8=Fun(),
    )
    jit.bind(lib)
    assert [len(f.argtypes) for f in vars(lib).values()] == [10, 7, 6]
    with pytest.raises(RuntimeError, match="7"):
        jit.checked(lib.launch_swiglu7_fp8_h2048)


def test_native_package_in_bundle(tmp_path):
    from magi2_kit.bundle import export

    path = export("s5000-8x-balanced", tmp_path / "out")
    source = path / "magi2_kit/kernels/musa_mp31/magi2_mp31_ops.mu"
    assert source.read_bytes() == jit.SOURCE.read_bytes()


def test_native_epilogues_via_cpu_abi(monkeypatch):
    import ctypes as ct

    from magi2_kit.backends.musa_mp31 import fused_ops
    from magi2_kit.backends.verify_mate import verify_fused

    def view(addr, dtype, *shape):
        size = torch.Size(shape).numel() * dtype.itemsize
        return torch.frombuffer((ct.c_ubyte * size).from_address(addr), dtype=dtype).view(shape)

    def copy(q, s, output):
        data, scale = output
        view(q, torch.uint8, *data.shape).copy_(data.view(torch.uint8))
        view(s, torch.float32, *scale.shape).copy_(scale)
        return 0

    class Lib:
        def launch_gather_fp8_d512(self, x, tok, pad, q, s, n, rot, block, has_pad, stream):
            assert stream == 123
            idx = view(tok, torch.int64, n)
            tokens = view(x, torch.bfloat16, int(idx.max()) + 1, 512)
            if block:
                assert not rot and not has_pad
                return copy(q, s, fused_ops.fused_gather_fp8_block128(tokens, idx))
            assert has_pad
            dest = view(pad, torch.int64, n)
            if rot:
                assert torch.equal(idx, torch.arange(n)) and torch.equal(idx, dest)
            return copy(
                q,
                s,
                fused_ops.fused_gather_fwht_pad_fp8_token(tokens, idx, dest, int(dest.max()) + 1, rot),
            )

        def launch_swiglu7_fp8_h2048(self, gu, q, s, n, rot, block, stream):
            assert stream == 123
            a = view(gu, torch.bfloat16, n, 4096)
            if block:
                return copy(q, s, fused_ops.fused_swiglu7_fp8_block128(a, interleaved=False))
            return copy(q, s, fused_ops.fused_swiglu7_fwht_fp8_token(a, rot, interleaved=False))

        def launch_unpad_weighted_combine_d512_k8(self, y, rows, p, out, n, stream):
            assert stream == 123
            idx = view(rows, torch.int64, n * 8)
            a = view(y, torch.bfloat16, int(idx.max()) + 1, 512)
            ref = (a[idx].float().view(n, 8, 512) * view(p, torch.float32, n, 8, 1)).sum(1)
            view(out, torch.bfloat16, n, 512).copy_(ref)
            return 0

    monkeypatch.setattr(jit, "native_ops", lambda probe: jit.NativeOps(Lib()))
    monkeypatch.setattr(jit, "_stream", lambda x: 123)
    report = verify_fused("cpu", rows=64, repeats=1, require_native=True)
    assert report["implementations"] == ["mcc"]
    assert max(k["relative_l2"] for k in report["results"].values()) == 0


def test_jit_failure_uses_fallback(tmp_path, monkeypatch):
    jit.load_library.cache_clear()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(jit.shutil, "which", lambda _: sys.executable)
    monkeypatch.setattr(
        jit.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout="simulated failure")
    )
    with pytest.warns(RuntimeWarning, match="simulated failure"):
        assert jit.load_library() is None
    assert not list(tmp_path.rglob("*.so"))
    jit.load_library.cache_clear()
