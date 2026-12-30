import weakref
from types import SimpleNamespace

import pytest
import torch

from magi2_kit.integrations.lightx2v import dense
from magi2_kit.integrations.lightx2v.decode import HEADROOM, DecodeGuard, decode_hooks
from magi2_kit.integrations.lightx2v.streaming import Bank, Layer


def test_pack_releases_old_blocks_and_bounds_workspace(monkeypatch):
    def plan():
        leaves = []
        for _ in range(3):
            local = torch.ones(8)
            full = torch.empty(16)
            leaves.append((SimpleNamespace(weight=local), local, local.view(-1), full, full))
        return leaves

    plans = {i: plan() for i in range(40)}
    refs = [[weakref.ref(x[1]) for x in p] for p in plans.values()]
    calls = 0
    cat = torch.cat

    def check(*args, **kwargs):
        nonlocal calls
        if calls:
            assert all(ref() is None for ref in refs[calls - 1][:2])
        calls += 1
        return cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", check)
    blocks = dense._pack(plans, 128)
    assert calls == 40 and not plans
    for a, b in blocks.values():
        assert a.scratch_bytes == 128 and b.scratch_bytes == 0
        assert a.src.data_ptr() == a.entries[0][1].data_ptr()


class _Weight:
    def __init__(self, pointer):
        self.device = torch.device("cuda")
        self.ptr = pointer

    def data_ptr(self):
        return self.ptr

    @property
    def data(self):
        return self

    @data.setter
    def data(self, device):
        self.device = torch.device(device)
        self.ptr += 10

    def to(self, device):
        return device


@pytest.mark.parametrize("fail", [None, "video", "audio", "resize"])
def test_decode_park_across_both_vaes_and_refinement(monkeypatch, fail):
    assert HEADROOM == 24 * 2**30
    a, b = _Weight(1), _Weight(2)
    layer = Layer([Bank("fp4_g32", "fp4_g32", a, None, b, None)], [], 128, 2)
    host = Layer(
        [Bank("fp4_g32", "fp4_g32", torch.zeros(2), None, torch.zeros(2), None)],
        [],
        128,
        3,
        handle=torch.zeros(1),
    )
    registry = {x.key(): x for x in [host, layer]}
    history = []
    rt = SimpleNamespace(
        empty_cache=lambda: None,
        mem_get_info=lambda: ((25 if a.device.type == "cpu" else 22) * 2**30, 80 * 2**30),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: rt)
    guard = DecodeGuard(registry, SimpleNamespace(release_slots=lambda: history.append("slots")))

    def check(stage):
        assert a.device.type == b.device.type == "cpu"
        history.append(stage)
        if stage == fail:
            raise RuntimeError(stage)

    class Runner:
        is_main_process = True
        device = "cuda"

        def _decode_video(self, kind):
            check(kind)
            return 11

        def _encode_refinement(self):
            self._decode_video("draft")
            check("resize")

        def _run_generation(self):
            self._encode_refinement()
            assert a.device.type == b.device.type == "cuda"
            assert registry[a.data_ptr()] is layer
            assert self._decode_video("video") == 11
            check("audio")
            return 5

    original = Runner._decode_video
    with decode_hooks(Runner, guard):
        if fail:
            with pytest.raises(RuntimeError, match=fail):
                Runner()._run_generation()
        else:
            assert Runner()._run_generation() == 5
            assert history == ["slots", "draft", "resize", "slots", "video", "audio"]
        assert registry[a.data_ptr()] is layer and registry[host.handle.data_ptr()] is host
        assert len(registry) == 2 and 1 not in registry
        assert a.device.type == b.device.type == "cuda"
        assert not guard.parked and guard.runtime is None
    assert Runner._decode_video is original


def test_only_main_rank_and_only_under_threshold(monkeypatch):
    calls = []
    rt = SimpleNamespace(
        empty_cache=lambda: calls.append(1), mem_get_info=lambda: (HEADROOM, 80 * 2**30)
    )
    monkeypatch.setattr(torch, "get_device_module", lambda d: rt)
    guard = DecodeGuard({0: object()})
    guard.prepare(SimpleNamespace(is_main_process=False))
    assert not calls
    guard.prepare(SimpleNamespace(is_main_process=True, device="cuda"))
    assert calls == [1] and not guard.parked
    guard.restore()
