"""Bucket LightX2V dense shards with bounded rank-major workspace."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class _Bucket:
    src: torch.Tensor
    world: int
    entries: list

    @property
    def scratch_bytes(self):
        return 0 if len(self.entries) == 1 else self.src.nbytes * self.world

    def gather(self, scratch, group):
        if len(self.entries) == 1:
            leaf, _, _, dst, full = self.entries[0]
            dist.all_gather_into_tensor(dst, self.src, group=group)
            leaf.weight = full
            return
        dst = scratch[: self.scratch_bytes].view(self.src.dtype)
        dist.all_gather_into_tensor(dst, self.src, group=group)
        ranked = dst.view(self.world, -1)
        for leaf, _, offset, storage, full in self.entries:
            width = storage.numel() // self.world
            storage.view(self.world, width).copy_(ranked[:, offset : offset + width])
            leaf.weight = full

    def restore(self):
        for leaf, local, *_ in self.entries:
            leaf.weight = local


def _bucket(entries):
    packed = torch.cat([x[2] for x in entries]) if len(entries) > 1 else entries[0][2]
    world = entries[0][3].numel() // entries[0][2].numel()
    bucket = _Bucket(packed, world, [])
    offset = 0
    for leaf, local, src, dst, full in entries:
        n = src.numel()
        if dst.numel() != world * n or local.numel() != n:
            raise ValueError("inconsistent dense shard dimensions")
        view = packed[offset : offset + n].as_strided(local.shape, local.stride())
        leaf.weight = view
        bucket.entries.append((leaf, view, offset, dst, full))
        offset += n
    return bucket


def _pack_block(plan, limit):
    groups = defaultdict(list)
    for leaf, local, src, dst, full in plan:
        dtype = local.dtype
        groups[dtype].append((leaf, local, src.view(dtype).view(-1), dst.view(dtype).view(-1), full))
    buckets = []
    for entries in groups.values():
        start = size = 0
        for i, entry in enumerate(entries):
            n = entry[3].nbytes
            if size and size + n > limit:
                buckets.append(_bucket(entries[start:i]))
                start, size = i, 0
            size += n
        buckets.append(_bucket(entries[start:]))
    return buckets


def _pack(plans, limit):
    blocks = {}
    for index in list(plans):
        # No plan or local shard survives into the next block's allocation.
        blocks[index] = _pack_block(plans.pop(index), limit)
    return blocks


@contextmanager
def bucketed_dense(sharded, *, scratch_limit=768 * 2**20):
    """One capped byte workspace per worker. Large single leaves gather directly."""
    init, run, close = sharded.init_offload_managers, sharded.run_block, sharded.close

    def setup(self, block_weights, device):
        init(self, block_weights, device)
        self._kit_buckets = _pack(self._dense_plans, scratch_limit)
        size = max((b.scratch_bytes for group in self._kit_buckets.values() for b in group), default=0)
        self._kit_scratch = torch.empty(size, dtype=torch.uint8, device=device) if size else None

    def run_block(self, block_idx, block, *args):
        buckets = self._kit_buckets.get(block_idx, ())
        try:
            for bucket in buckets:
                bucket.gather(self._kit_scratch, self.sp_group)
            return run(self, block_idx, block, *args)
        finally:
            for bucket in buckets:
                bucket.restore()

    def release(self):
        try:
            close(self)
        finally:
            getattr(self, "_kit_buckets", {}).clear()
            self._kit_scratch = None

    try:
        sharded.init_offload_managers = setup
        sharded.run_block = run_block
        sharded.close = release
        yield
    finally:
        sharded.init_offload_managers = init
        sharded.run_block = run
        sharded.close = close
