"""CPU unit tests for bundled bsa_mp31, dynamic sparse attention, step schedules, TurboVAE guard and 30s profile."""

from __future__ import annotations

import ctypes
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from magi2_kit.backends.musa_mp31.sparse_attn import (
    SparseAttnConfig,
    SparseStepState,
    bsa_attention,
    build_full_routing,
    build_topk_routing,
    effective_dense_steps,
    fold_attention_sinks_,
    parse_dense_steps,
    protected_kv_blocks_from_segments,
)
from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v import deployment, load_profile, sparse as sparse_cfg_mod
from magi2_kit.integrations.lightx2v.adapter import (
    _SWIGLU_INT32_ELEM_LIMIT,
    _chunked_swiglu7_interleaved,
    hooks,
)
from magi2_kit.integrations.lightx2v.decode import (
    HEADROOM,
    MUSA_TURBOVAE_MAX_CHUNK,
    DecodeGuard,
    decode_hooks,
    musa_turbovae_guard,
)
from magi2_kit.kernels import bsa_mp31, bsa_spec
from magi2_kit.kernels.bsa_mp31 import jit_build


def _dense_attn_with_sinks_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32 dense GQA oracle matching LightX2V _flash_with_sinks."""
    used = used_tokens if 0 < used_tokens <= len(q) else len(q)
    scale = (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
    H_q, H_kv = q.shape[1], k.shape[1]
    rep = H_q // H_kv
    qf = q[:used].transpose(0, 1).float()  # [H_q, S, D]
    kf = k[:used].transpose(0, 1).float().repeat_interleave(rep, dim=0)
    vf = v[:used].transpose(0, 1).float().repeat_interleave(rep, dim=0)

    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # [H_q, S, S]
    if sinks is not None:
        sink_col = sinks.float().reshape(H_q, 1, 1).expand(H_q, used, 1)
        probs = torch.cat([scores, sink_col], dim=-1).softmax(dim=-1)[..., :-1]
    else:
        probs = scores.softmax(dim=-1)
    out = torch.matmul(probs, vf).transpose(0, 1).to(q.dtype)  # [S, H_q, D]
    if used == len(q):
        return out
    res = torch.zeros_like(q)
    res[:used] = out
    return res


@pytest.mark.parametrize("used_tokens", [256, 307, 409, 517])
@pytest.mark.parametrize("with_sinks", [True, False])
@pytest.mark.parametrize("block_size", [(128, 64), (128, 128), (64, 64)])
def test_bsa_full_matches_dense_with_sinks_cpu(used_tokens, with_sinks, block_size):
    torch.manual_seed(42 + used_tokens)
    s_padded = used_tokens + 29
    q = (torch.randn(s_padded, 8, 128) * 0.4).bfloat16()
    k = (torch.randn(s_padded, 1, 128) * 0.4).bfloat16()
    v = (torch.randn(s_padded, 1, 128) * 0.4).bfloat16()
    sinks = torch.linspace(-1.5, 2.0, 8, dtype=torch.float32) if with_sinks else None
    scale = 128**-0.5

    cfg = SparseAttnConfig(mode="bsa-full", block_size=block_size)
    got = bsa_attention(q, k, v, sinks, used_tokens, scale, config=cfg)
    ref = _dense_attn_with_sinks_fp32(q, k, v, sinks, used_tokens, scale)

    assert got is not None and got.shape == q.shape and got.dtype == q.dtype
    assert not got[used_tokens:].any(), "padded tail must be zero"

    g = got[:used_tokens].float().flatten()
    r = ref[:used_tokens].float().flatten()
    cos = F.cosine_similarity(g, r, dim=0).item()
    rel_l2 = (g - r).norm().item() / max(r.norm().item(), 1e-8)
    max_diff = (g - r).abs().max().item()
    assert cos > 0.9999, f"cos={cos}"
    assert rel_l2 < 1e-2, f"rel_l2={rel_l2}"
    assert max_diff < 2e-2, f"max_diff={max_diff}"


def test_bsa_empty_row_and_sink_folding_no_nan():
    B, H_q, H_kv, S, D = 1, 8, 1, 192, 128
    q = torch.randn(B, H_q, S, D, dtype=torch.bfloat16)
    k = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)
    v = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)
    N_q, N_k = (S + 127) // 128, (S + 63) // 64
    q2k_idx = torch.zeros(B, H_q, N_q, 1, dtype=torch.int32)
    q2k_num = torch.ones(B, H_q, N_q, dtype=torch.int32)
    q2k_num[0, 3, 1] = 0  # completely empty query block

    out, lse = bsa_mp31.block_sparse_attention(
        q, k, v, q2k_block_index=q2k_idx, q2k_block_num=q2k_num, block_size=(128, 64), return_lse=True
    )
    assert torch.isneginf(lse[0, 3, 128:]).all()
    assert not out[0, 3, 128:].any()

    fold_attention_sinks_(out, lse, torch.randn(H_q))
    assert torch.isfinite(out).all()
    assert not out[0, 3, 128:].any()


def test_bsa_csr_and_valid_bits_match_dense_table():
    torch.manual_seed(7)
    B, H_q, H_kv, S, D = 1, 4, 2, 211, 128
    bm, bn = 64, 64
    N_q = (S + bm - 1) // bm
    N_k = (S + bn - 1) // bn
    q = torch.randn(B, H_q, S, D, dtype=torch.bfloat16)
    k = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)
    v = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)

    bmask = torch.zeros(B, H_q, N_q, N_k, dtype=torch.bool)
    bmask[:, :, :, 0] = True
    bmask[:, :, 1:, -1] = True
    indptr, indices, _ = bsa_mp31.build_csr_from_mask(bmask)

    valid = torch.ones(B, S, dtype=torch.bool)
    valid[0, 17:29] = False
    bits = bsa_mp31.pack_valid_bits(valid)

    out_mask, lse_mask = bsa_mp31.block_sparse_attention(
        q, k, v, block_mask=bmask, block_size=(bm, bn), kv_valid_bits=bits, return_lse=True
    )
    out_csr, lse_csr = bsa_mp31.block_sparse_attention(
        q,
        k,
        v,
        q2k_indptr=indptr,
        q2k_indices=indices,
        block_size=(bm, bn),
        kv_valid_bits=bits,
        return_lse=True,
    )
    assert torch.equal(out_mask, out_csr)
    assert torch.equal(lse_mask, lse_csr)


def test_chunked_topk_routing_protection_uniqueness_and_chunk_invariance():
    torch.manual_seed(99)
    B, H_q, H_kv, S, D = 1, 8, 1, 3077, 128  # N_q=25, N_k=49 (unaligned tail!)
    bm, bn = 128, 64
    N_q = (S + bm - 1) // bm
    N_k = (S + bn - 1) // bn
    q = torch.randn(B, H_q, S, D, dtype=torch.bfloat16)
    k = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)

    head_n, tail_n, local_w = 3, 2, 2
    keep_ratio = 0.25

    idx_full_chunk, num_full_chunk = build_topk_routing(
        q,
        k,
        block_size=(bm, bn),
        keep_ratio=keep_ratio,
        local_window_blocks=local_w,
        protected_head_blocks=head_n,
        protected_tail_blocks=tail_n,
        q_chunk_blocks=1024,
    )
    idx_small_chunk, num_small_chunk = build_topk_routing(
        q,
        k,
        block_size=(bm, bn),
        keep_ratio=keep_ratio,
        local_window_blocks=local_w,
        protected_head_blocks=head_n,
        protected_tail_blocks=tail_n,
        q_chunk_blocks=4,
        max_score_chunk_bytes=4096,  # force tiny chunks!
    )
    assert torch.equal(idx_full_chunk, idx_small_chunk)
    assert torch.equal(num_full_chunk, num_small_chunk)
    assert idx_full_chunk.dtype == torch.int32

    k_sel = idx_full_chunk.shape[-1]
    assert k_sel < N_k, "routing should actually sparsify"
    assert (num_full_chunk == k_sel).all()

    for h in range(H_q):
        for qb in range(N_q):
            row = idx_full_chunk[0, h, qb].tolist()
            # Strictly unique and sorted ascending
            assert row == sorted(set(row)), f"duplicate or unsorted indices at h={h}, qb={qb}: {row}"
            assert 0 <= row[0] and row[-1] < N_k
            row_set = set(row)
            # Head & tail protected blocks always included
            for kb in range(head_n):
                assert kb in row_set
            for kb in range(N_k - tail_n, N_k):
                assert kb in row_set
            # Local neighborhood blocks always included
            tok_lo = min(qb * bm, S - 1)
            tok_hi = min((qb + 1) * bm, S) - 1
            loc_lo = max(0, tok_lo // bn - local_w)
            loc_hi = min(N_k - 1, tok_hi // bn + local_w)
            for kb in range(loc_lo, loc_hi + 1):
                assert kb in row_set, f"missing local block {kb} for qb={qb}"


def test_bsa_topk_end_to_end_cpu_and_high_keep_ratio_matches_dense():
    torch.manual_seed(17)
    used_tokens = 1600
    s_padded = 1664
    q = (torch.randn(s_padded, 8, 128) * 0.35).bfloat16()
    k = (torch.randn(s_padded, 1, 128) * 0.35).bfloat16()
    v = (torch.randn(s_padded, 1, 128) * 0.35).bfloat16()
    sinks = torch.linspace(-0.5, 0.5, 8)

    # keep_ratio=0.5 runs chunked top-k and produces finite, non-zero output with zero padded tail
    cfg_sparse = SparseAttnConfig(mode="bsa", keep_ratio=0.5, q_chunk_blocks=3, local_window_blocks=1, protected_head_blocks=1, protected_tail_blocks=1)
    out_sparse = bsa_attention(q, k, v, sinks, used_tokens, 128**-0.5, config=cfg_sparse)
    assert out_sparse is not None and torch.isfinite(out_sparse).all()
    assert not out_sparse[used_tokens:].any()

    # keep_ratio=1.0 short-circuits to full routing and matches dense oracle
    cfg_all = SparseAttnConfig(mode="bsa", keep_ratio=1.0)
    out_all = bsa_attention(q, k, v, sinks, used_tokens, 128**-0.5, config=cfg_all)
    ref = _dense_attn_with_sinks_fp32(q, k, v, sinks, used_tokens, 128**-0.5)
    cos = F.cosine_similarity(out_all[:used_tokens].float().flatten(), ref[:used_tokens].float().flatten(), dim=0).item()
    assert cos > 0.9999


def test_step_schedule_16_and_6_steps_and_batch_reset():
    cfg = SparseAttnConfig(mode="bsa", dense_first_steps=2, dense_last_steps=2)
    state = SparseStepState()

    # 16-step schedule: dense on 0,1,14,15; sparse on 2..13
    assert effective_dense_steps(16, 2, 2) == (2, 2)
    state.begin_denoise(16)
    got_16 = []
    for s in range(16):
        state.set_step(s)
        got_16.append(state.should_use_sparse(cfg))
    assert got_16 == [False, False] + [True] * 12 + [False, False]

    # 6-step schedule: auto-adapted to (1, 1) -> dense on 0, 5; sparse on 1..4
    assert effective_dense_steps(6, 2, 2) == (1, 1)
    state.begin_denoise(6)
    got_6 = []
    for s in range(6):
        state.set_step(s)
        got_6.append(state.should_use_sparse(cfg))
    assert got_6 == [False, True, True, True, True, False]

    # bsa-full runs BSA on every step
    cfg_full = SparseAttnConfig(mode="bsa-full", dense_first_steps=2, dense_last_steps=2)
    for s in range(6):
        state.set_step(s)
        assert state.should_use_sparse(cfg_full) is True

    # Observe Runner + Scheduler lifecycle across two requests and an exception
    class Scheduler:
        def __init__(self, n):
            self.timesteps = list(range(n))

        def prepare_step(self, step_idx):
            return step_idx

    class Runner:
        def __init__(self, steps):
            self.scheduler = Scheduler(steps)
            self.input_info = SimpleNamespace(infer_steps=steps, progressive_resolution=False)
            self.config = {"infer_steps": steps}
            self.trace = []

        def _denoise(self, *, fail_at=None):
            for s in range(len(self.scheduler.timesteps)):
                self.scheduler.prepare_step(s)
                if fail_at == s:
                    raise RuntimeError("boom")
                self.trace.append((state.current_step, state.should_use_sparse(cfg)))

        def run_request(self, fail_at=None):
            self._denoise(fail_at=fail_at)

    with state.observe(Runner, Scheduler):
        r1 = Runner(6)
        r1.run_request()
        assert [flag for _, flag in r1.trace] == [False, True, True, True, True, False]
        assert state.current_step is None and state.total_steps is None

        # Second request with different step count starts clean
        r2 = Runner(16)
        with pytest.raises(RuntimeError, match="boom"):
            r2.run_request(fail_at=3)
        assert [flag for _, flag in r2.trace] == [False, False, True]
        assert state.current_step is None and state.total_steps is None


def test_hooks_hybrid_sage_dense_and_bsa_sparse(monkeypatch):
    calls = []

    def orig_flash(q, k, v, sinks, used_tokens, softmax_scale):
        calls.append("orig")
        return torch.full_like(q, 1.0)

    def fake_sage(q, k, v, qs, ks, vs, **kw):
        calls.append("sage")
        return torch.full_like(q, 2.0, dtype=torch.bfloat16), torch.zeros(1, q.shape[2], q.shape[1])

    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(sage_attn_quantized=fake_sage))

    class Scheduler:
        def __init__(self, n):
            self.timesteps = list(range(n))

        def prepare_step(self, step_idx):
            return step_idx

    class Runner:
        is_main_process = False
        device = "cpu"

        def __init__(self):
            self.scheduler = Scheduler(6)
            self.input_info = SimpleNamespace(infer_steps=6, progressive_resolution=False)
            self.config = {"infer_steps": 6}

        def _decode_video(self):
            return None

        def _encode_refinement(self):
            return None

        def _run_generation(self):
            return None

        def _denoise(self, kernels_mod):
            q = torch.randn(128, 8, 128, dtype=torch.bfloat16)
            k = torch.randn(128, 1, 128, dtype=torch.bfloat16)
            v = torch.randn(128, 1, 128, dtype=torch.bfloat16)
            for s in range(6):
                self.scheduler.prepare_step(s)
                out = kernels_mod._flash_with_sinks(q, k, v, None, 128, 128**-0.5)
                if out[0, 0, 0].item() != 2.0:
                    calls.append("bsa")

    class Model:
        pass

    kernels_mod = SimpleNamespace(_flash_with_sinks=orig_flash, magi2_mh_moe_ranked_op=object())
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})
    recipe = {"heads": 8, "experts": 256, "layers": [], "hot": {}, "format": "fp4_g32", "rotation": 128}
    cfg = SparseAttnConfig(mode="bsa", dense_first_steps=2, dense_last_steps=2)

    with hooks(
        Model,
        io,
        [kernels_mod],
        recipe,
        None,
        True,
        sage=True,
        sparse_attn=cfg,
        runner_cls=Runner,
        scheduler_cls=Scheduler,
    ):
        Runner()._denoise(kernels_mod)

    # 6-step schedule adapts (2,2)->(1,1): step 0=sage, steps 1..4=bsa, step 5=sage
    assert calls == ["sage", "bsa", "bsa", "bsa", "bsa", "sage"]
    assert kernels_mod._flash_with_sinks is orig_flash


def test_musa_turbovae_window_clamping_and_collect_frames_guard():
    seen = {}

    class FakeTurboVAE:
        def __init__(self, first_chunk_size=7, step_size=7):
            self.first_chunk_size = first_chunk_size
            self.step_size = step_size

        def decode(self, latents, first_chunk_size=7, step_size=7):
            seen["attr"] = (self.first_chunk_size, self.step_size)
            seen["arg"] = (first_chunk_size, step_size)
            return latents

        def _collect_frames(self, frames):
            seen["devices"] = [f.device.type for f in frames]
            return torch.cat(frames, dim=0)

    vae = FakeTurboVAE(first_chunk_size=7, step_size=7)
    runner = SimpleNamespace(device="musa:0", vae_decoder=vae)

    with musa_turbovae_guard(runner):
        assert vae.first_chunk_size == MUSA_TURBOVAE_MAX_CHUNK == 4
        assert vae.step_size == MUSA_TURBOVAE_MAX_CHUNK == 4
        vae.decode(torch.zeros(1), first_chunk_size=9, step_size=6)
        assert seen["attr"] == (4, 4)
        assert seen["arg"] == (4, 4)
        # Smaller explicit values <= 4 must be preserved
        vae.decode(torch.zeros(1), first_chunk_size=2, step_size=3)
        assert seen["arg"] == (2, 3)

    # Restored cleanly on exit
    assert vae.first_chunk_size == 7 and vae.step_size == 7

    # Already PR #1916-safe values (<= 4) remain untouched
    vae_safe = FakeTurboVAE(first_chunk_size=3, step_size=4)
    runner_safe = SimpleNamespace(device="musa:0", vae_decoder=vae_safe)
    with musa_turbovae_guard(runner_safe):
        assert vae_safe.first_chunk_size == 3 and vae_safe.step_size == 4
        vae_safe.decode(torch.zeros(1), first_chunk_size=3, step_size=4)
        assert seen["arg"] == (3, 4)

    # CUDA device is untouched
    runner_cuda = SimpleNamespace(device="cuda:0", vae_decoder=vae)
    with musa_turbovae_guard(runner_cuda):
        assert vae.first_chunk_size == 7 and vae.step_size == 7

    # _collect_frames stages oversized non-CPU frame lists to CPU
    class FakeGpuTensor:
        def __init__(self, t):
            self._t = t
            self.device = SimpleNamespace(type="musa")

        def numel(self):
            return self._t.numel()

        def element_size(self):
            return self._t.element_size()

        def detach(self):
            return self

        def to(self, dev):
            assert dev == "cpu"
            return self._t

    # Verify _collect_frames stages oversized non-CPU frame lists to CPU, while leaving small/CPU lists alone
    class FakeMusaChunk:
        def __init__(self, t):
            self._t = t
            self.device = SimpleNamespace(type="musa")

        def numel(self):
            return self._t.numel()

        def element_size(self):
            return self._t.element_size()

        def detach(self):
            return self

        def to(self, dev):
            assert dev == "cpu"
            return self._t

    frames_cpu = [torch.ones(2, 4), torch.ones(2, 4)]
    frames_musa = [FakeMusaChunk(torch.ones(2, 4)), FakeMusaChunk(torch.ones(2, 4))]
    with musa_turbovae_guard(runner, max_gpu_cat_bytes=32):
        # CPU tensors pass through unchanged
        cat = vae._collect_frames(frames_cpu)
        assert cat.shape == (4, 4) and seen["devices"] == ["cpu", "cpu"]
        # Oversized MUSA chunks (2 * 8 * 4 = 64B > 32B) get staged to CPU before cat
        cat_staged = vae._collect_frames(frames_musa)
        assert cat_staged.shape == (4, 4) and seen["devices"] == ["cpu", "cpu"]

    # Also verify decode_hooks wraps _decode_video with musa_turbovae_guard
    class MusaRunner:
        is_main_process = False
        device = "musa:0"

        def __init__(self):
            self.vae_decoder = FakeTurboVAE(7, 7)

        def _decode_video(self):
            return (self.vae_decoder.first_chunk_size, self.vae_decoder.step_size)

        def _encode_refinement(self):
            return None

        def _run_generation(self):
            return None

    r = MusaRunner()
    guard = DecodeGuard({}, headroom=32 * 2**30)
    assert guard.headroom == 32 * 2**30 and HEADROOM == 24 * 2**30
    with decode_hooks(MusaRunner, guard):
        assert r._decode_video() == (4, 4)
    assert r.vae_decoder.first_chunk_size == 7


def test_bsa_jit_build_and_bundle_export(tmp_path, monkeypatch):
    src = tmp_path / "dummy.mu"
    hdr = tmp_path / "dummy.muh"
    src.write_bytes(b"v1")
    hdr.write_bytes(b"h1")
    cache = tmp_path / "cache"
    calls = []

    def fake_run(argv, **kw):
        assert "--offload-arch=mp_31" in argv and "-shared" in argv
        calls.append(argv)
        Path(argv[argv.index("-o") + 1]).write_bytes(b"mock-bsa-so")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(jit_build.subprocess, "run", fake_run)
    so1 = jit_build.build("bsa_test", [src], sys.executable, cache, headers=[hdr], use_mutlass=False)
    so2 = jit_build.build("bsa_test", [src], sys.executable, cache, headers=[hdr], use_mutlass=False)
    assert so1 == so2 and len(calls) == 1
    hdr.write_bytes(b"h2")
    so3 = jit_build.build("bsa_test", [src], sys.executable, cache, headers=[hdr], use_mutlass=False)
    assert so3 != so1 and len(calls) == 2

    # Bundle export includes .mu, .muh, and NOTICE (no BWD files or symbols)
    from magi2_kit.bundle import export

    out = export("s5000-8x-ultralong", tmp_path / "bundle")
    csrc = out / "magi2_kit/kernels/bsa_mp31/csrc"
    assert (csrc / "bsa_common.muh").read_bytes() == bsa_mp31.COMMON_HEADER.read_bytes()
    assert (csrc / "bsa_fwd_mp31.mu").read_bytes() == bsa_mp31.FWD_SOURCE.read_bytes()
    assert (csrc / "bsa_meta.mu").read_bytes() == bsa_mp31.META_SOURCE.read_bytes()
    assert not list(csrc.glob("*bwd*"))
    notice = out / "magi2_kit/kernels/bsa_mp31/NOTICE"
    assert notice.is_file()
    notice_text = notice.read_text()
    assert "cngpu/s5000-infra" in notice_text and "Apache" in notice_text
    assert "bsa_meta.mu" in notice_text


def test_ultralong_profile_and_cli_sparse_options(capsys):
    profile = load_profile("s5000-8x-ultralong")
    assert profile["world_size"] == 8
    assert profile["policy"] == "experts-fp4-e2m1-g32-backbone-fp8"
    assert profile["dense_weight_sharding"] is True
    assert profile["sage"] is True
    assert profile["sparse_attn"] == "bsa"
    assert profile["sparse_keep_ratio"] == 0.25
    assert profile["sparse_dense_steps"] == [2, 2]
    assert profile["token_chunk_size"] == 32768
    assert profile["decode_headroom_gib"] == 32

    # infer --dry-run inherits ultralong defaults cleanly
    assert main(["infer", "--profile", "s5000-8x-ultralong", "--dry-run"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["profile"]["sage"] is True
    assert rep["profile"]["sparse_attn"] == "bsa"
    assert rep["profile"]["sparse_keep_ratio"] == 0.25
    assert rep["profile"]["sparse_dense_steps"] == [2, 2]
    assert rep["config"]["dit_quant_scheme"] == "fp8-triton"
    assert rep["config"]["dense_weight_sharding"] is True
    assert rep["config"]["token_chunk_size"] == 32768
    assert rep["config"]["sparse_attn"] == {
        "mode": "bsa",
        "keep_ratio": 0.25,
        "dense_steps": [2, 2],
    }

    # serve --dry-run supports all --sparse-* flags too
    assert (
        main(
            [
                "serve",
                "--profile",
                "s5000-8x-ultralong",
                "--sparse-attn",
                "bsa-full",
                "--sparse-keep-ratio",
                "0.4",
                "--sparse-dense-steps",
                "1,1",
                "--dry-run",
            ]
        )
        == 0
    )
    rep_srv = json.loads(capsys.readouterr().out)
    assert rep_srv["profile"]["sparse_attn"] == "bsa-full"
    assert rep_srv["profile"]["sparse_keep_ratio"] == 0.4
    assert rep_srv["profile"]["sparse_dense_steps"] == [1, 1]
    assert rep_srv["config"]["sparse_attn"]["mode"] == "bsa-full"

    # Explicit --sparse-attn off and --no-sage disable both on ultralong profile for a true FA3 baseline
    assert (
        main(
            [
                "infer",
                "--profile",
                "s5000-8x-ultralong",
                "--sparse-attn",
                "off",
                "--no-sage",
                "--dry-run",
            ]
        )
        == 0
    )
    rep_off = json.loads(capsys.readouterr().out)
    assert rep_off["profile"]["sparse_attn"] == "off"
    assert rep_off["profile"]["sage"] is False
    assert "sparse_attn" not in rep_off["config"]

    assert main(["serve", "--profile", "s5000-8x-ultralong", "--no-sage", "--dry-run"]) == 0
    rep_srv_nosage = json.loads(capsys.readouterr().out)
    assert rep_srv_nosage["profile"]["sage"] is False

    # Validation errors
    with pytest.raises(ValueError, match="MUSA"):
        main(["infer", "--profile", "cuda-8x", "--sparse-attn", "bsa", "--dry-run"])
    with pytest.raises(ValueError, match="full-fp8-channel"):
        main(
            [
                "infer",
                "--profile",
                "s5000-8x-quality",
                "--variant",
                "full-fp8-channel",
                "--sparse-attn",
                "bsa",
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="sparse_keep_ratio"):
        main(
            [
                "infer",
                "--profile",
                "s5000-8x-ultralong",
                "--sparse-keep-ratio",
                "0.0",
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="sparse-dense-steps"):
        main(
            [
                "infer",
                "--profile",
                "s5000-8x-ultralong",
                "--sparse-dense-steps",
                "bad",
                "--dry-run",
            ]
        )
    assert parse_dense_steps("3,1") == (3, 1)


def _cpp_extern_c_param_count(source_text: str, fn_name: str) -> int:
    cleaned = re.sub(r"//[^\n]*", "", source_text)
    m = re.search(rf"\bint\s+{re.escape(fn_name)}\s*\(([^)]*)\)", cleaned, re.DOTALL)
    assert m is not None, f"Could not find extern C declaration for {fn_name}"
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    return len(params)


def test_bsa_abi_bindings_and_external_fallback(monkeypatch):
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    seen = {}

    def _make_cb(name, argtypes):
        cfunc_t = ctypes.CFUNCTYPE(i32, *argtypes)

        def impl(*args):
            seen[name] = len(args)
            return 0

        return cfunc_t(impl)

    fwd_sig = [vp] * 6 + [vp, vp, vp, i32, vp, vp, vp] + [i32] * 7 + [f32, i32, i32, vp]
    fwd = SimpleNamespace(bsa_fwd_mp31_launch=_make_cb("bsa_fwd_mp31_launch", fwd_sig))
    bsa_mp31._bind_fwd(fwd)
    assert len(fwd.bsa_fwd_mp31_launch.argtypes) == 24
    assert (
        fwd.bsa_fwd_mp31_launch(
            *([vp(0)] * 9),
            i32(4),
            *([vp(0)] * 3),
            *([i32(1)] * 7),
            f32(0.125),
            i32(0),
            i32(0),
            vp(0),
        )
        == 0
    )
    assert seen["bsa_fwd_mp31_launch"] == 24

    meta_sigs = {
        "bsa_pack_valid_bits": [vp, vp, i32, i32, vp],
        "bsa_block_sizes_to_bits": [vp, vp, i32, i32, i32, i32, vp],
        "bsa_mask_count_and_scan": [vp] * 8 + [i32, i32, i32, vp],
        "bsa_mask_fill_csr_csc": [vp] * 5 + [i32, i32, i32, vp],
    }
    meta = SimpleNamespace(**{k: _make_cb(k, v) for k, v in meta_sigs.items()})
    bsa_mp31._bind_meta(meta)
    assert [len(getattr(meta, k).argtypes) for k in meta_sigs] == [5, 7, 12, 9]

    # Real CFUNCTYPE invocation for bsa_mask_count_and_scan with 12 args succeeds and 11 args fails
    assert meta.bsa_mask_count_and_scan(*([vp(0)] * 8), i32(8), i32(4), i32(4), vp(0)) == 0
    assert seen["bsa_mask_count_and_scan"] == 12
    with pytest.raises((TypeError, ctypes.ArgumentError)):
        meta.bsa_mask_count_and_scan(*([vp(0)] * 7), i32(8), i32(4), i32(4), vp(0))

    # Cross-check all 5 bound ctypes signatures against exact extern "C" C++ source declarations
    fwd_src = bsa_mp31.FWD_SOURCE.read_text()
    meta_src = bsa_mp31.META_SOURCE.read_text()
    assert len(fwd.bsa_fwd_mp31_launch.argtypes) == _cpp_extern_c_param_count(fwd_src, "bsa_fwd_mp31_launch")
    for fn_name in meta_sigs:
        assert len(getattr(meta, fn_name).argtypes) == _cpp_extern_c_param_count(meta_src, fn_name)

    # Verify external bsa_mp31 fallback detection on simulated MP31 device
    bsa_mp31.load_fwd_lib.cache_clear()
    bsa_mp31._load_external_bsa.cache_clear()
    monkeypatch.setattr(bsa_mp31, "_is_mp31_device", lambda dev: True)
    monkeypatch.setattr(bsa_mp31, "load_fwd_lib", lambda: None)
    monkeypatch.setitem(sys.modules, "bsa_mp31", SimpleNamespace(block_sparse_attention=lambda *a, **kw: None))
    assert bsa_mp31.bsa_available(SimpleNamespace(type="musa")) is True
    assert bsa_mp31.bsa_available("musa:0") is True
    bsa_mp31._load_external_bsa.cache_clear()


def test_bsa_ref_padding_slot_does_not_overwrite_valid_slot():
    B, H_q, H_kv, S, D = 1, 2, 1, 128, 128
    q = torch.zeros(B, H_q, S, D, dtype=torch.bfloat16)
    k = torch.zeros(B, H_kv, S, D, dtype=torch.bfloat16)
    v = torch.ones(B, H_kv, S, D, dtype=torch.bfloat16)
    cnt = torch.ones(B, H_q, 1, dtype=torch.int32)

    idx_single = torch.tensor([[[[0]]]], dtype=torch.int32).expand(B, H_q, 1, 1).contiguous()
    idx_dup_zero = torch.tensor([[[[0, 0]]]], dtype=torch.int32).expand(B, H_q, 1, 2).contiguous()
    idx_neg_pad = torch.tensor([[[[0, -1]]]], dtype=torch.int32).expand(B, H_q, 1, 2).contiguous()

    out0, lse0 = bsa_mp31.block_sparse_attention(
        q, k, v, q2k_block_index=idx_single, q2k_block_num=cnt, block_size=(128, 64), return_lse=True
    )
    out1, lse1 = bsa_mp31.block_sparse_attention(
        q, k, v, q2k_block_index=idx_dup_zero, q2k_block_num=cnt, block_size=(128, 64), return_lse=True
    )
    out2, lse2 = bsa_mp31.block_sparse_attention(
        q, k, v, q2k_block_index=idx_neg_pad, q2k_block_num=cnt, block_size=(128, 64), return_lse=True
    )

    for out, lse in ((out0, lse0), (out1, lse1), (out2, lse2)):
        assert torch.allclose(out.float(), torch.ones_like(out.float()))
        assert torch.isfinite(lse).all()
        assert torch.allclose(lse, torch.full_like(lse, math.log(64.0)), atol=1e-4)
    assert torch.equal(out0, out1) and torch.equal(out0, out2)
    assert torch.equal(lse0, lse1) and torch.equal(lse0, lse2)


def test_bsa_strict_input_validation_and_scan_limit_fallback(monkeypatch):
    B, H_q, H_kv, S, D = 1, 4, 1, 128, 128
    q = torch.randn(B, H_q, S, D, dtype=torch.bfloat16)
    k = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)
    v = torch.randn(B, H_kv, S, D, dtype=torch.bfloat16)
    q2k = torch.zeros(B, H_q, 1, 2, dtype=torch.int32)
    q2k_num = torch.ones(B, H_q, 1, dtype=torch.int32)

    # Batch mismatch
    with pytest.raises(ValueError, match="batch"):
        bsa_mp31.block_sparse_attention(
            q,
            torch.randn(2, H_kv, S, D, dtype=torch.bfloat16),
            torch.randn(2, H_kv, S, D, dtype=torch.bfloat16),
            q2k_block_index=q2k,
        )

    # Dtype mismatch
    with pytest.raises(ValueError, match="dtypes"):
        bsa_mp31.block_sparse_attention(q, k.half(), v.half(), q2k_block_index=q2k)

    # Device mismatch (cpu vs meta)
    with pytest.raises(ValueError, match="devices"):
        bsa_mp31.block_sparse_attention(
            q, k.to("meta"), v.to("meta"), q2k_block_index=q2k
        )
    with pytest.raises(ValueError, match="q2k_block_index device"):
        bsa_mp31.block_sparse_attention(q, k, v, q2k_block_index=q2k.to("meta"))

    # Routing table shape & count > max_sel / count < 0
    with pytest.raises(ValueError, match="q2k_block_index shape"):
        bsa_mp31.block_sparse_attention(q, k, v, q2k_block_index=torch.zeros(B, H_q, 2, 2, dtype=torch.int32))
    with pytest.raises(ValueError, match="q2k_block_num"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_block_index=q2k, q2k_block_num=torch.full((B, H_q, 1), 3, dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="q2k_block_num"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_block_index=q2k, q2k_block_num=torch.full((B, H_q, 1), -1, dtype=torch.int32)
        )

    # CSR validation: non-zero start, non-monotonic, endpoint out of range, col_idx OOB
    good_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="q2k_indptr\\[0\\]"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_indptr=torch.tensor([1, 1, 2, 3, 4], dtype=torch.int32), q2k_indices=good_indices
        )
    with pytest.raises(ValueError, match="monotonically"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_indptr=torch.tensor([0, 2, 1, 3, 4], dtype=torch.int32), q2k_indices=good_indices
        )
    with pytest.raises(ValueError, match="exceeds q2k_indices length"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_indptr=torch.tensor([0, 1, 2, 3, 5], dtype=torch.int32), q2k_indices=good_indices
        )
    with pytest.raises(ValueError, match="q2k_indices entries"):
        bsa_mp31.block_sparse_attention(
            q,
            k,
            v,
            q2k_indptr=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
            q2k_indices=torch.tensor([0, 1, 2, 0], dtype=torch.int32),  # N_kv=2 so 2 is OOB
        )

    # valid_bits and work_order shape / bounds checks
    with pytest.raises(ValueError, match="q_valid_bits shape"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_block_index=q2k, q_valid_bits=torch.zeros(B, 1, 2, dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="kv_valid_bits shape"):
        bsa_mp31.block_sparse_attention(
            q, k, v, q2k_block_index=q2k, kv_valid_bits=torch.zeros(B, 3, 2, dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="q_work_order values"):
        bsa_mp31.block_sparse_attention(
            q,
            k,
            v,
            q2k_block_index=q2k,
            q2k_block_num=q2k_num,
            q_work_order=torch.tensor([0, 1, 2, 99], dtype=torch.int32),
        )

    # int32 B * H_q * N_q upper bound check (zero-memory meta tensors)
    q_meta = torch.empty((1024, 64, 1, 128), device="meta", dtype=torch.bfloat16)
    k_meta = torch.empty((1024, 8, 128, 128), device="meta", dtype=torch.bfloat16)
    v_meta = torch.empty((1024, 8, 128, 128), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="int32"):
        bsa_mp31._validate_bsa_inputs(
            q_meta,
            k_meta,
            v_meta,
            B=1024,
            H_q=64,
            H_kv=8,
            S_q=4_194_304,
            S_kv=128,
            N_q=32_768,  # 1024 * 64 * 32768 = 2**31 > _INT32_MAX
            N_kv=2,
            q2k_block_index=None,
            q2k_block_num=None,
            q2k_indptr=None,
            q2k_indices=None,
            block_mask=None,
            q_valid_bits=None,
            kv_valid_bits=None,
            q_work_order=None,
        )

    # Two-level scan limit (> 262,144 items) and int32 nnz limit (BH*N_q*N_kv <= 2**31 - 1)
    assert bsa_mp31._META_SCAN_MAX_ITEMS == 262_144
    musa_dev = SimpleNamespace(type="musa")
    assert bsa_mp31._can_use_native_meta_scan(musa_dev, 8, 32_768, 8_191) is True  # BH*Nq=262,144, nnz<=INT32_MAX
    assert bsa_mp31._can_use_native_meta_scan(musa_dev, 8, 32_768, 8_192) is False  # nnz = 2**31 > INT32_MAX
    assert bsa_mp31._can_use_native_meta_scan(musa_dev, 8, 24_576, 24_576) is False  # nnz = 4.83B overflows int32
    assert bsa_mp31._can_use_native_meta_scan(musa_dev, 8, 32_769, 4) is False  # total_q = 262,152 > 262,144
    assert bsa_mp31._can_use_native_meta_scan(musa_dev, 8, 4, 32_769) is False  # total_k = 262,152 > 262,144
    assert bsa_mp31._can_use_native_meta_scan(SimpleNamespace(type="cpu"), 1, 4, 4) is False

    # B2.2: q_work_order must be a permutation (reject duplicates like [0, 0], accept [1, 0])
    q2 = torch.zeros(1, 1, 256, 128, dtype=torch.bfloat16)
    k2 = torch.zeros(1, 1, 128, 128, dtype=torch.bfloat16)
    v2 = torch.ones(1, 1, 128, 128, dtype=torch.bfloat16)
    idx2 = torch.tensor([[[[0], [1]]]], dtype=torch.int32)
    with pytest.raises(ValueError, match="permutation"):
        bsa_mp31.block_sparse_attention(
            q2, k2, v2, q2k_block_index=idx2, q_work_order=torch.tensor([0, 0], dtype=torch.int32)
        )
    out_perm = bsa_mp31.block_sparse_attention(
        q2, k2, v2, q2k_block_index=idx2, q_work_order=torch.tensor([1, 0], dtype=torch.int32)
    )
    assert torch.allclose(out_perm.float(), torch.ones_like(out_perm.float()))

    # B2.3: int64 q2k_block_index out-of-range (e.g. 2**32) must be rejected instead of silently truncating to 0
    idx_overflow = torch.tensor([[[[1 << 32], [0]]]], dtype=torch.int64)
    with pytest.raises(ValueError, match="out-of-range|truncate|q2k_block_index"):
        bsa_mp31.block_sparse_attention(q2, k2, v2, q2k_block_index=idx_overflow)
    with pytest.raises(ValueError, match="out-of-range|truncate|q2k_block_index"):
        bsa_mp31.block_sparse_attention(
            q2, k2, v2, q2k_block_index=idx_overflow, q2k_block_num=torch.ones(1, 1, 2, dtype=torch.int32)
        )
    with pytest.raises(TypeError, match="torch.int32"):
        bsa_mp31.block_sparse_attention(
            q2, k2, v2, q2k_block_index=torch.zeros(1, 1, 2, 1, dtype=torch.int64), validate_values=False
        )
    # Valid -1 padding in active slots remains accepted
    idx_pad = torch.tensor([[[[0, -1], [-1, 1]]]], dtype=torch.int64)
    out_pad = bsa_mp31.block_sparse_attention(q2, k2, v2, q2k_block_index=idx_pad)
    assert torch.allclose(out_pad.float(), torch.ones_like(out_pad.float()))

    # Even if load_meta_lib were present on a MUSA-typed device, exceeding limit never calls native meta
    monkeypatch.setattr(bsa_mp31, "_META_SCAN_MAX_ITEMS", 4)
    monkeypatch.setattr(bsa_mp31, "_device_type", lambda d: "musa")
    called_native = []
    monkeypatch.setattr(bsa_mp31, "load_meta_lib", lambda: called_native.append(True) or object())

    bmask = torch.zeros(1, 2, 3, 2, dtype=torch.bool)  # BH*N_q = 6 > 4
    bmask[0, 0, 1, 1] = True
    bmask[0, 1, 2, 0] = True
    indptr, indices, work_order = bsa_mp31.build_csr_from_mask(bmask)
    assert not called_native
    assert indptr.tolist() == [0, 0, 1, 1, 1, 1, 2]
    assert indices.tolist() == [1, 0]
    assert work_order is not None and work_order.shape == (6,)


def test_multimodal_segment_lengths_protection_and_pre_infer_hook():
    # 1. Exact 720p/30s scale block coverage check (S=678,128, Hq=8, Hkv=1, keep=0.20)
    V, A, L, ref_a, ref_i = 660_000, 14_400, 512, 1_216, 2_000
    S_30s = V + A + L + ref_a + ref_i
    assert S_30s == 678_128
    bn = 64
    N_k_30s = (S_30s + bn - 1) // bn
    prot_30s = protected_kv_blocks_from_segments((V, A, L, ref_a, ref_i), N_k_30s, bn, protected_head_blocks=4)
    prot_set = set(prot_30s)
    assert {0, 1, 2, 3}.issubset(prot_set)
    expected_non_video = set(range(V // bn, (S_30s + bn - 1) // bn))
    assert expected_non_video.issubset(prot_set)
    assert len(expected_non_video) == (10_596 - (660_000 // 64))
    assert math.ceil(N_k_30s * 0.20) > len(prot_30s)

    # 2. Scaled routing test with strongly negative scores on audio/text/ref tokens
    B, H_q, H_kv, D = 1, 8, 1, 128
    v_tok, a_tok, l_tok, ref_tok = 2560, 320, 192, 256  # total = 3328 -> N_k = 52 (bn=64), non-video blocks 40..51
    S = v_tok + a_tok + l_tok + ref_tok
    segs = (v_tok, a_tok, l_tok, ref_tok)
    q = torch.ones(B, H_q, S, D, dtype=torch.bfloat16)
    k = torch.full((B, H_kv, S, D), 2.0, dtype=torch.bfloat16)
    k[:, :, v_tok:, :] = -50.0  # Strongly negative scores on audio, text, and ref tokens!

    q2k_idx, q2k_num = build_topk_routing(
        q,
        k,
        block_size=(128, 64),
        keep_ratio=0.10,  # Only 6 blocks by ratio, MUST expand to preserve all 12 non-video + head + local blocks!
        local_window_blocks=1,
        protected_head_blocks=2,
        segment_lengths=segs,
    )
    non_video_blocks = set(range(v_tok // 64, (S + 63) // 64))
    assert non_video_blocks == set(range(40, 52))
    assert q2k_idx.shape[-1] >= len(non_video_blocks) + 2 + 4
    for h in range(H_q):
        for qb in range(q2k_idx.shape[2]):
            row = set(q2k_idx[0, h, qb].tolist())
            assert non_video_blocks.issubset(row), f"Dropped multimodal blocks at h={h}, qb={qb}"
            assert {0, 1}.issubset(row)

    # 3. End-to-end Magi2PreInfer.infer hook propagation + cleanup across requests
    captured_indices = []

    def spy_bsa(q_in, k_in, v_in, *, q2k_block_index=None, **kw):
        captured_indices.append(q2k_block_index.clone())
        return bsa_mp31.block_sparse_attention(q_in, k_in, v_in, q2k_block_index=q2k_block_index, **kw)

    class FakePreInfer:
        def infer(self, segs_to_emit):
            return SimpleNamespace(segment_lengths=segs_to_emit, valid=sum(segs_to_emit))

    class FakeScheduler:
        def __init__(self):
            self.infer_steps = 16
            self.num_steps = 16

        def prepare_step(self, step_idx):
            return step_idx

    class FakeRunner:
        is_main_process = False
        device = "cpu"

        def __init__(self):
            self.scheduler = FakeScheduler()
            self.pre_infer = FakePreInfer()
            self.input_info = SimpleNamespace(infer_steps=16, progressive_resolution=False)
            self.config = {"infer_steps": 16}

        def _decode_video(self):
            return None

        def _encode_refinement(self):
            return None

        def _run_generation(self):
            return None

        def run_request(self, segs_to_emit):
            self._denoise(segs_to_emit)

        def _denoise(self, segs_to_emit):
            seq = self.pre_infer.infer(segs_to_emit)
            self.scheduler.prepare_step(3)
            q_s = torch.ones(seq.valid, 4, 128, dtype=torch.bfloat16)
            k_s = torch.full((seq.valid, 1, 128), 2.0, dtype=torch.bfloat16)
            k_s[segs_to_emit[0] :] = -50.0
            v_s = torch.ones(seq.valid, 1, 128, dtype=torch.bfloat16)
            bsa_attention(
                q_s,
                k_s,
                v_s,
                None,
                seq.valid,
                128**-0.5,
                config=SparseAttnConfig(mode="bsa", keep_ratio=0.20, local_window_blocks=1),
                step_state=state,
                bsa_fn=spy_bsa,
            )

    state = SparseStepState()
    with state.observe(FakeRunner, FakeScheduler, FakePreInfer):
        runner = FakeRunner()
        runner.run_request((1280, 256, 128, 128))  # valid=1792, non-video blocks 20..27
        assert state.segment_lengths is None  # cleaned up after request
    assert len(captured_indices) == 1
    expected_tail = set(range(1280 // 64, 1792 // 64))
    for qb in range(captured_indices[0].shape[2]):
        assert expected_tail.issubset(set(captured_indices[0][0, 0, qb].tolist()))


def test_reused_scheduler_dynamic_num_steps_16_to_6_to_16():
    cfg = SparseAttnConfig(mode="bsa", dense_first_steps=2, dense_last_steps=2)
    state = SparseStepState()

    class ReusedScheduler:
        def __init__(self):
            # Upstream keeps initial default in infer_steps while updating num_steps per request.
            self.infer_steps = 16
            self.num_steps = 16
            self.timesteps = list(range(16))

        def prepare_step(self, step_idx):
            return step_idx

    class ReusedRunner:
        def __init__(self):
            self.scheduler = ReusedScheduler()
            self.input_info = SimpleNamespace(infer_steps=16, progressive_resolution=False)
            self.config = {"infer_steps": 16}

        def run_request(self, steps):
            self.scheduler.num_steps = steps
            return self._denoise(steps)

        def _denoise(self, steps):
            sparse_steps = set()
            flags = []
            for s in range(steps):
                self.scheduler.prepare_step(s)
                flag = state.should_use_sparse(cfg)
                flags.append(flag)
                if flag:
                    sparse_steps.add(s)
            return sparse_steps, flags

    runner = ReusedRunner()
    with state.observe(ReusedRunner, ReusedScheduler):
        s16_a, _ = runner.run_request(16)
        s6, flags_6 = runner.run_request(6)
        s16_b, _ = runner.run_request(16)

    assert s16_a == set(range(2, 14))
    assert s6 == set(range(1, 5))
    assert flags_6[0] is False and flags_6[5] is False  # Step 0 and step 5 of 6-step MUST be dense!
    assert s16_b == set(range(2, 14))
    assert state.current_step is None and state.total_steps is None


def test_hooks_missing_sage_falls_back_to_original_flash(monkeypatch):
    calls = []

    def orig_flash(q, k, v, sinks, used_tokens, softmax_scale):
        calls.append("orig_flash")
        return torch.full_like(q, 3.0)

    # Simulate mate installed WITHOUT sage_attn_quantized (raises ImportError on `from mate import sage_attn_quantized`)
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace())

    class Scheduler:
        def __init__(self):
            self.num_steps = 6
            self.infer_steps = 16

        def prepare_step(self, step_idx):
            return step_idx

    class Runner:
        is_main_process = False
        device = "cpu"

        def __init__(self):
            self.scheduler = Scheduler()
            self.input_info = SimpleNamespace(infer_steps=6, progressive_resolution=False)
            self.config = {"infer_steps": 6}

        def _decode_video(self):
            return None

        def _encode_refinement(self):
            return None

        def _run_generation(self):
            return None

        def _denoise(self, kernels_mod):
            q = torch.randn(128, 8, 128, dtype=torch.bfloat16)
            k = torch.randn(128, 1, 128, dtype=torch.bfloat16)
            v = torch.randn(128, 1, 128, dtype=torch.bfloat16)
            for s in (0, 2, 5):
                self.scheduler.prepare_step(s)
                out = kernels_mod._flash_with_sinks(q, k, v, None, 128, 128**-0.5)
                if out[0, 0, 0].item() != 3.0:
                    calls.append("bsa")

    class Model:
        pass

    kernels_mod = SimpleNamespace(_flash_with_sinks=orig_flash, magi2_mh_moe_ranked_op=object())
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})
    recipe = {"heads": 8, "experts": 256, "layers": [], "hot": {}, "format": "fp4_g32", "rotation": 128}
    cfg = SparseAttnConfig(mode="bsa", dense_first_steps=2, dense_last_steps=2)

    with pytest.warns(RuntimeWarning, match="sage_attn_quantized unavailable"):
        with hooks(
            Model,
            io,
            [kernels_mod],
            recipe,
            None,
            True,
            sage=True,
            sparse_attn=cfg,
            runner_cls=Runner,
            scheduler_cls=Scheduler,
        ):
            Runner()._denoise(kernels_mod)

    assert calls == ["orig_flash", "bsa", "orig_flash"]


def test_csrc_is_strictly_forward_only_and_notice_packaged():
    forbidden = ("bwd_preprocess_delta", "bsa_bwd_", "dq_fp32_to_out", "bsa_dq_")
    csrc_files = list(jit_build.CSRC_DIR.iterdir())
    assert csrc_files
    for path in csrc_files:
        text = path.read_text()
        for sym in forbidden:
            assert sym not in text, f"Forbidden backward symbol {sym!r} found in {path.name}"

    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert '"kernels/bsa_mp31/NOTICE"' in pyproject
    assert (Path(__file__).resolve().parents[1] / "magi2_kit/kernels/bsa_mp31/NOTICE").is_file()


def test_swiglu_int32_overflow_guard_passthrough_and_chunking():
    assert _SWIGLU_INT32_ELEM_LIMIT == 2**31
    seen_shapes = []

    def fake_swiglu(x):
        seen_shapes.append(tuple(x.shape))
        # Interleaved SwiGLU reference: split even/odd pairs
        a, b = x[..., 0::2], x[..., 1::2]
        return F.silu(a) * b

    guarded = _chunked_swiglu7_interleaved(fake_swiglu, max_elems=1024)

    # Small tensor (< limit) goes straight through in 1 call
    small = torch.randn(16, 32)  # 512 elems < 1024
    out_small = guarded(small)
    assert seen_shapes == [(16, 32)]
    assert torch.equal(out_small, fake_swiglu(small))

    # Oversized 2D tensor (>= limit) chunks along dim=0 strictly below max_elems and matches exact output
    seen_shapes.clear()
    big = torch.randn(70, 32)  # 2240 elems >= 1024; max_rows = 1023 // 32 = 31 -> 31, 31, 8
    out_big = guarded(big)
    assert seen_shapes == [(31, 32), (31, 32), (8, 32)]
    assert all(r * c < 1024 for r, c in seen_shapes)
    assert torch.equal(out_big, fake_swiglu(big))

    # Oversized 3D tensor with B=1 also chunks cleanly
    seen_shapes.clear()
    big3d = torch.randn(1, 70, 32)
    out_big3d = guarded(big3d)
    assert out_big3d.shape == (1, 70, 16)
    assert all(r * c < 1024 for r, c in seen_shapes)
    assert torch.equal(out_big3d, fake_swiglu(big3d))

    # Verify hooks() wraps and restores magi2_swiglu7_interleaved_op on modules
    class Model:
        pass

    kernels_mod = SimpleNamespace(
        _flash_with_sinks=lambda *a, **kw: None,
        magi2_mh_moe_ranked_op=object(),
        magi2_swiglu7_interleaved_op=fake_swiglu,
    )
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})
    recipe = {"heads": 8, "experts": 256, "layers": [], "hot": {}, "format": "fp4_g32", "rotation": 128}
    with hooks(Model, io, [kernels_mod], recipe, None, True):
        assert kernels_mod.magi2_swiglu7_interleaved_op is not fake_swiglu
        assert torch.equal(kernels_mod.magi2_swiglu7_interleaved_op(small), fake_swiglu(small))
    assert kernels_mod.magi2_swiglu7_interleaved_op is fake_swiglu


def test_musa_turbovae_guard_no_closure_late_binding_across_two_signatures():
    seen = {}

    class InnerModel:
        def decode(self, z, tile_mode, step_size=8, first_chunk_size=9):
            seen["inner"] = (tile_mode, step_size, first_chunk_size)
            return z

    class OuterVAE:
        def __init__(self):
            self.model = InnerModel()

        def decode(self, latents, first_chunk_size=7, step_size=6):
            seen["outer"] = (first_chunk_size, step_size)
            return latents

    outer = OuterVAE()
    runner = SimpleNamespace(device="musa:0", vae_decoder=outer)
    with musa_turbovae_guard(runner):
        # Call BOTH with positional arguments — if `sig` had late-bound to InnerModel.decode,
        # OuterVAE.decode would mis-bind positional args!
        outer.decode(torch.zeros(1), 7, 6)
        outer.model.decode(torch.zeros(1), "tiled", 8, 9)
    assert seen["outer"] == (4, 4)
    assert seen["inner"] == ("tiled", 4, 4)


def test_jit_build_mutlass_header_hash_and_corrupt_so_recovery(tmp_path, monkeypatch):
    src = tmp_path / "dummy.mu"
    src.write_bytes(b"kernel v1")
    inc = tmp_path / "mutlass_inc"
    (inc / "mutlass").mkdir(parents=True)
    (inc / "mute" / "arch").mkdir(parents=True)
    ver_h = inc / "mutlass" / "version.h"
    ver_h.write_bytes(b"#define MUTLASS_VERSION 1\n")
    (inc / "mute" / "arch" / "mma_mp31_sqmma.hpp").write_bytes(b"// sqmma v1\n")
    cache = tmp_path / "cache"
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        Path(argv[argv.index("-o") + 1]).write_bytes(b"good-so-" + str(len(calls)).encode())
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(jit_build.subprocess, "run", fake_run)
    so1 = jit_build.build("bsa_mutlass", [src], sys.executable, cache, headers=(), use_mutlass=True, mutlass_include=inc)
    assert len(calls) == 1

    # Updating MUTLASS header content at the SAME path must invalidate the cache key and rebuild
    ver_h.write_bytes(b"#define MUTLASS_VERSION 2\n")
    so2 = jit_build.build("bsa_mutlass", [src], sys.executable, cache, headers=(), use_mutlass=True, mutlass_include=inc)
    assert so2 != so1 and len(calls) == 2

    # Corrupt .so recovery in compile_and_load: first CDLL raises OSError -> rebuilds once -> succeeds
    monkeypatch.setattr(jit_build, "find_mcc", lambda: sys.executable)
    monkeypatch.setattr(jit_build, "get_cache_dir", lambda: cache)
    monkeypatch.setattr(jit_build, "find_mutlass_include", lambda: inc)
    so2.write_bytes(b"CORRUPT")
    cdll_attempts = []

    def fake_cdll(path):
        data = Path(path).read_bytes()
        cdll_attempts.append(data)
        if data == b"CORRUPT":
            raise OSError("invalid ELF header")
        return SimpleNamespace(loaded_from=path, data=data)

    monkeypatch.setattr(jit_build.ctypes, "CDLL", fake_cdll)
    lib = jit_build.compile_and_load("bsa_mutlass", [src], headers=(), use_mutlass=True)
    assert len(cdll_attempts) == 2
    assert cdll_attempts[0] == b"CORRUPT"
    assert lib.data.startswith(b"good-so-")
    assert len(calls) == 3


def test_shared_block_size_spec_and_score_chunk_budget():
    assert bsa_mp31.validate_block_size is bsa_spec.validate_block_size
    assert sparse_cfg_mod.validate_block_size is bsa_spec.validate_block_size
    assert sparse_cfg_mod.DEFAULT_MAX_SCORE_CHUNK_BYTES == 32 * 1024 * 1024
    assert bsa_spec.validate_block_size(64) == (64, 64)
    assert bsa_spec.validate_block_size((128, 64)) == (128, 64)
    with pytest.raises(ValueError):
        bsa_spec.validate_block_size(True)
    with pytest.raises(ValueError):
        bsa_spec.validate_block_size((64, 128))


def test_sparse_step_state_captures_segment_lengths_from_pre_infer_seq_kwarg():
    """Upstream Magi2PreInfer.infer takes `seq=` and returns Magi2PreInferOut without segment_lengths."""

    class UpstreamStylePreInfer:
        def infer(self, weights, *, seq, video_tokens=None):
            return SimpleNamespace(streams=None, rope=None, used_tokens=sum(seq.segment_lengths))

    state = SparseStepState()
    pre = UpstreamStylePreInfer()
    seq_a = SimpleNamespace(segment_lengths=(676000, 1344, 512, 272))
    seq_b = SimpleNamespace(segment_lengths=(29000, 640, 128))

    with state.observe(runner_cls=None, scheduler_cls=None, pre_infer_cls=UpstreamStylePreInfer):
        out_a = pre.infer(None, seq=seq_a)
        assert out_a.used_tokens == sum(seq_a.segment_lengths)
        assert state.segment_lengths == seq_a.segment_lengths
        out_b = pre.infer(None, seq=seq_b)
        assert out_b.used_tokens == sum(seq_b.segment_lengths)
        assert state.segment_lengths == seq_b.segment_lengths

    assert state.segment_lengths is None


