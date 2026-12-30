import gc
import json
import weakref
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from test_convert import DOWN, UP

from magi2_kit.backends import TorchBackend
from magi2_kit.integrations.lightx2v.adapter import hooks
from magi2_kit.integrations.lightx2v.router_stats import RoutingCounters, merge_stats
from magi2_kit.integrations.lightx2v.streaming import Bank, ExpertStream, Layer
from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.policy import Policy


def small_layer(i):
    q = torch.full((2, 4, 16), i, dtype=torch.int8)
    sc = (torch.full((2, 4, 1), i, dtype=torch.uint8), torch.full((2, 4), float(i)))
    return Layer([Bank("fp4_g32", "fp4_g32", q, sc, q.clone(), sc)], [], 128, i)


def test_slot_reuse_events_and_cleanup():
    events = []

    class Event:
        def record(self, stream):
            events.append(("record", stream.name, self))

        def synchronize(self):
            events.append(("sync", self))

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, e):
            events.append(("wait", self.name, e))

        def synchronize(self):
            events.append(("sync", self.name))

    engine = ExpertStream("cpu", 0)
    compute = Stream("compute")
    engine.runtime = SimpleNamespace(
        stream=lambda stream: nullcontext(), Event=Event, current_stream=lambda _: compute
    )
    engine.transfer = Stream("h2d")
    layers = [small_layer(i) for i in range(2, 7)]
    for layer in layers:
        engine.register(layer)
    engine.before_block(1)
    slot = engine.slots[0]
    assert slot.index == 2 and len(engine.slots) == 1
    engine.before_block(2)
    assert engine.slots[1].index == 3
    ready = engine.slots[1].ready
    for _ in range(2):
        with engine.acquire(layers[0]) as active:
            assert torch.equal(active.banks[0].up, layers[0].banks[0].up)
    engine.before_block(3)
    assert events == [
        ("record", "h2d", slot.ready),
        ("record", "h2d", ready),
        ("wait", "compute", slot.ready),
        ("record", "compute", slot.consumed),
        ("wait", "compute", slot.ready),
        ("record", "compute", slot.consumed),
        ("wait", "h2d", slot.consumed),
        ("record", "h2d", slot.ready),
    ]
    refs = [weakref.ref(s.bank.up) for s in engine.slots.values()]
    pointers = [s.bank.up.data_ptr() for s in engine.slots.values()]
    for _ in range(20):
        for layer in layers:
            engine.before_block(layer.index)
            with engine.acquire(layer) as active:
                for t, ref in zip(active.banks[0].tensors(), layer.banks[0].tensors(), strict=True):
                    assert t.data_ptr() != ref.data_ptr() and torch.equal(t, ref)
            assert [s.bank.up.data_ptr() for s in engine.slots.values()] == pointers
    del active, slot, t
    engine.release_slots()
    gc.collect()
    assert all(r() is None for r in refs)
    assert not engine.slots and engine.host
    engine.before_block(2)
    engine.close()
    assert not engine.slots and not engine.host


def test_page_lock_failure_uses_owned_memory(monkeypatch):
    engine = ExpertStream("cpu", 0)
    engine.pin = True

    def deny(self):
        raise RuntimeError("ulimit -l")

    monkeypatch.setattr(torch.Tensor, "pin_memory", deny)
    data = torch.arange(32)
    with pytest.warns(RuntimeWarning, match="ulimit"):
        t = engine.host_tensor(data[:4])
    assert not engine.pin
    data.zero_()
    assert t.tolist() == list(range(4)) and t.untyped_storage().nbytes() == t.nbytes


def _run_shard(rank, root, resident, tokens, gate):
    class Model:
        device = "cpu"
        shard = SimpleNamespace(row_range=(rank * 16, (rank + 1) * 16))

        def __init__(self):
            self.config = {}

    class Transformer:
        def run_block(self, block_idx, block):
            return block()

    layers = range(2, 7)
    mod = SimpleNamespace(Magi2TransformerInfer=Transformer, magi2_mh_moe_ranked_op=None)
    kernels = SimpleNamespace(magi2_mh_moe_ranked_op=None)
    io = SimpleNamespace(checkpoint_shapes=lambda p: {})
    recipe = json.loads((root / "manifest.json").read_text())["recipe"]
    keys = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    path = str(root / "model.safetensors")
    stats = RoutingCounters() if resident is not None else None
    outputs = []
    original = Transformer.run_block
    with hooks(Model, io, [kernels, mod], recipe, TorchBackend(), True, resident=resident, stats=stats):
        loader = Model()._checkpoint_adapter()
        weights = {}
        for i in layers:
            unit = f"blocks.{i}"
            pairs = [(k, k) for k in keys if k.startswith(f"block.layers.{i}.")]
            raw = next(loader.prepare({unit: {path: pairs}}, [unit], ("router.weight",), None))
            up, down = loader.pack(i, raw).values()
            weights[i] = (up, down)
            if resident is not None and i >= 2 + resident:
                assert up.nbytes == down.nbytes == 1
                assert loader.registry[up.data_ptr()].handle is up
            else:
                assert up.shape[0] == down.shape[0] == 16
        transformer = Transformer()
        if stats is not None:
            assert set(loader.stream.host) == {3, 4, 5, 6}
        first_ptrs = None
        for request in range(3):
            for step in range(2):
                if stats is not None:
                    stats.step = step
                for i in layers:

                    def run(i=i, step=step):
                        if stats is not None and i < 6:
                            assert loader.stream.slots[(i + 1) % 2].index == i + 1
                        return mod.magi2_mh_moe_ranked_op(
                            tokens + step,
                            None,
                            gate,
                            torch.zeros(16),
                            *weights[i],
                            8,
                            5.16,
                            True,
                            "sigmoid",
                            1,
                            16,
                        )

                    outputs.append(transformer.run_block(i, run))
            if stats is not None:
                pointers = [s.bank.up.data_ptr() for s in loader.stream.slots.values()]
                if request == 0:
                    first_ptrs = pointers
                assert len(pointers) == 2 and first_ptrs == pointers
                assert len(loader.registry) == 5 and len(stats.data) == 10
        if stats is not None:
            stats.save(root, rank, 2)
    assert not loader.registry and original is Transformer.run_block
    if resident is not None:
        assert not loader.stream.host and not loader.stream.slots
    return torch.stack(outputs)


def _gloo(rank, root):
    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=(root / "gloo").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(rank + 710)
        src = torch.randn(4, 2, 128).bfloat16()
        owned = torch.empty_like(src)
        dist.all_to_all_single(owned, src)
        tokens = owned.reshape(8, 1, 128)
        gate = torch.randn(16, 128) * 0.05
        full = _run_shard(rank, root, None, tokens, gate)
        streamed = _run_shard(rank, root, 1, tokens, gate)
        result = torch.empty_like(streamed)
        ref = torch.empty_like(full)
        dist.all_to_all_single(result, streamed)
        dist.all_to_all_single(ref, full)
        assert torch.equal(streamed, full) and torch.equal(result, ref)
        assert torch.isfinite(result).all() and result.abs().max() > 0
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_ranks_streamed_fp4_vs_resident_bit_exact(tmp_path):
    torch.manual_seed(73)
    data = {}
    for i in range(2, 7):
        data[UP.replace(".2.", f".{i}.")] = torch.randn(32, 256, 128).bfloat16() * 0.04
        data[DOWN.replace(".2.", f".{i}.")] = torch.randn(32, 128, 128).bfloat16() * 0.04
    save_file(data, tmp_path / "model.safetensors")
    policy = Policy("experts-fp4-e2m1-g32", heads=2, experts=16, ep=2, rotation=128)
    (root,) = convert(tmp_path, tmp_path / "out", [policy])
    torch.multiprocessing.spawn(_gloo, args=(str(root),), nprocs=2, join=True)
    output = tmp_path / "stats.json"
    merge_stats(root, 2, output, 3)
    report = json.loads(output.read_text())
    assert report["requests"] == 3 and len(report["layers"]) == 5
    for layer in report["layers"].values():
        assert layer["selections"] == 2 * 8 * 8 * 3 * 2
        assert 0.5 <= layer["top_half_weight_fraction"] <= 1
        assert len(layer["heads"]) == 2
        for row in layer["steps"].values():
            for head in range(2):
                assert sum(row["counts"][head]) == 8 * 3 * 8
                assert sum(row["weight_mass"][head]) == pytest.approx(8 * 3 * 5.16, rel=1e-5)
