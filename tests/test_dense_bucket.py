from types import SimpleNamespace

import pytest
import torch

from magi2_kit.integrations.lightx2v.dense import bucketed_dense


def test_bucketed_gather_rank_order_transpose_and_lifetime(monkeypatch):
    values = [
        torch.arange(12).reshape(4, 3).bfloat16(),
        torch.arange(10, 18).reshape(4, 2).bfloat16(),
        torch.arange(6.0).reshape(2, 3),
    ]
    plan = []
    for i, x in enumerate(values):
        full = torch.empty_like(x)
        shard = x.chunk(2)[1].clone()
        local = shard.T if i == 1 else shard
        leaf = SimpleNamespace(weight=local)
        plan.append(
            (
                leaf,
                local,
                shard.view(torch.uint8).flatten(),
                full.view(torch.uint8).flatten(),
                full.T if i == 1 else full,
            )
        )
    calls = []

    def gather(dst, src, group):
        calls.append(src.dtype)
        assert group == "sp" and src.is_contiguous() and dst.is_contiguous()
        packed = [
            torch.cat([x.chunk(2)[r].flatten() for x in values if x.dtype == src.dtype]) for r in [0, 1]
        ]
        assert torch.equal(src, packed[1])
        dst.copy_(torch.cat(packed))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)

    class Sharded:
        sp_group = "sp"

        def init_offload_managers(self, block_weights, device):
            self._dense_plans = {2: list(plan)}

        def run_block(self, idx, block, *args):
            assert not self._dense_plans.get(idx)
            return block()

        def close(self):
            self._dense_plans.clear()

    instance = Sharded()
    original = Sharded.run_block

    def run():
        for i, (leaf, *_) in enumerate(plan):
            assert torch.equal(leaf.weight, values[i].T if i == 1 else values[i])
        return 42

    with bucketed_dense(Sharded):
        instance.init_offload_managers(None, "cpu")
        assert instance.run_block(2, run) == 42
        assert calls == [torch.bfloat16, torch.float32]
        assert instance.run_block(0, lambda: 10) == 10
        with pytest.raises(RuntimeError):
            instance.run_block(2, lambda: (_ for _ in ()).throw(RuntimeError()))
        for leaf, local, *_ in plan:
            assert torch.equal(leaf.weight, local)
        instance.close()
        assert not instance._kit_buckets
    assert Sharded.run_block is original


def _gloo_worker(rank, path):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=path, timeout=timedelta(seconds=25)
    )
    try:

        class Sharded:
            sp_group = dist.group.WORLD

            def init_offload_managers(self, block_weights, device):
                self._dense_plans = {0: block_weights}

            def run_block(self, idx, block):
                return block()

            def close(self):
                self._dense_plans.clear()

        plan = []
        values = []
        for width in (16, 32, 128):
            w = torch.arange(width * 8).bfloat16().view(8, width)
            part = w.chunk(2)[rank].clone()
            full = torch.empty_like(w)
            local = part.T
            leaf = SimpleNamespace(weight=local)
            plan.append((leaf, local, part.flatten(), full.flatten(), full.T))
            values.append(w.T)

        def verify():
            for (leaf, *_), w in zip(plan, values):
                torch.testing.assert_close(leaf.weight, w)

        with bucketed_dense(Sharded):
            obj = Sharded()
            obj.init_offload_managers(plan, "cpu")
            obj.run_block(0, verify)
            obj.run_block(0, verify)
            for leaf, local, *_ in plan:
                assert torch.equal(leaf.weight, local)
            obj.close()
    finally:
        dist.destroy_process_group()


def test_two_ranks_gloo(tmp_path):
    torch.multiprocessing.spawn(_gloo_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2, join=True)
