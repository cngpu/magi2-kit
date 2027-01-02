"""CPU unit tests for bundled bsa_mp31, dynamic sparse attention, step schedules, TurboVAE guard and 30s profile."""

from __future__ import annotations

import json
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
)
from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v import deployment, load_profile
from magi2_kit.integrations.lightx2v.adapter import hooks
from magi2_kit.integrations.lightx2v.decode import (
    HEADROOM,
    MUSA_TURBOVAE_MAX_CHUNK,
    DecodeGuard,
    decode_hooks,
    musa_turbovae_guard,
)
from magi2_kit.kernels import bsa_mp31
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

    # Bundle export includes .mu and .muh forward-only BSA sources (no BWD files)
    from magi2_kit.bundle import export

    out = export("s5000-8x-ultralong", tmp_path / "bundle")
    csrc = out / "magi2_kit/kernels/bsa_mp31/csrc"
    assert (csrc / "bsa_common.muh").read_bytes() == bsa_mp31.COMMON_HEADER.read_bytes()
    assert (csrc / "bsa_fwd_mp31.mu").read_bytes() == bsa_mp31.FWD_SOURCE.read_bytes()
    assert (csrc / "bsa_meta.mu").read_bytes() == bsa_mp31.META_SOURCE.read_bytes()
    assert not list(csrc.glob("*bwd*"))


def test_ultralong_profile_and_cli_sparse_options(capsys):
    profile = load_profile("s5000-8x-ultralong")
    assert profile["world_size"] == 8
    assert profile["policy"] == "experts-fp4-e2m1-g32-backbone-fp8"
    assert profile["dense_weight_sharding"] is True
    assert profile["sage"] is True
    assert profile["sparse_attn"] == "bsa"
    assert profile["sparse_keep_ratio"] == 0.25
    assert profile["sparse_dense_steps"] == [2, 2]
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

    # Explicit --sparse-attn off disables sparse attention on ultralong profile
    assert main(["infer", "--profile", "s5000-8x-ultralong", "--sparse-attn", "off", "--dry-run"]) == 0
    rep_off = json.loads(capsys.readouterr().out)
    assert rep_off["profile"]["sparse_attn"] == "off"
    assert "sparse_attn" not in rep_off["config"]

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


def test_bsa_abi_bindings_and_external_fallback(monkeypatch):
    class Stub:
        def __call__(self, *args):
            return 0

    fwd = SimpleNamespace(bsa_fwd_mp31_launch=Stub())
    bsa_mp31._bind_fwd(fwd)
    assert len(fwd.bsa_fwd_mp31_launch.argtypes) == 24

    meta = SimpleNamespace(
        bsa_pack_valid_bits=Stub(),
        bsa_block_sizes_to_bits=Stub(),
        bsa_mask_count_and_scan=Stub(),
        bsa_mask_fill_csr_csc=Stub(),
    )
    bsa_mp31._bind_meta(meta)
    assert [len(f.argtypes) for f in vars(meta).values()] == [5, 7, 11, 9]

    # Verify external bsa_mp31 fallback detection on simulated MP31 device
    bsa_mp31.load_fwd_lib.cache_clear()
    bsa_mp31._load_external_bsa.cache_clear()
    monkeypatch.setattr(bsa_mp31, "_is_mp31_device", lambda dev: True)
    monkeypatch.setattr(bsa_mp31, "load_fwd_lib", lambda: None)
    monkeypatch.setitem(sys.modules, "bsa_mp31", SimpleNamespace(block_sparse_attention=lambda *a, **kw: None))
    assert bsa_mp31.bsa_available(SimpleNamespace(type="musa")) is True
    assert bsa_mp31.bsa_available("musa:0") is True
    bsa_mp31._load_external_bsa.cache_clear()

