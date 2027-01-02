"""Aggregate EP-local router decisions across chunks and requests, without retaining tokens."""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ...checkpoint.manifest import atomic_text


class RoutingCounters:
    def __init__(self):
        self.data = {}
        self.step = None
        self.stage = "main"

    @contextmanager
    def observe(self, runner, scheduler):
        denoise, prepare = runner._denoise, scheduler.prepare_step

        def mark_stage(instance, *args, **kwargs):
            progressive = getattr(getattr(instance, "input_info", None), "progressive_resolution", False)
            self.stage = "draft" if progressive else "main"
            if kwargs.get("start_step", 0):
                self.stage = "refinement"
            return denoise(instance, *args, **kwargs)

        def mark_step(instance, step_idx):
            self.step = step_idx
            return prepare(instance, step_idx)

        with (
            patch.object(runner, "_denoise", mark_stage),
            patch.object(scheduler, "prepare_step", mark_step),
        ):
            yield

    def record(
        self,
        layer,
        ids,
        weights,
        experts,
        counts=None,
        *,
        head_start=0,
        total_heads=None,
    ):
        import torch

        if self.step is None:
            raise RuntimeError("routing outside a scheduler step")
        heads = ids.shape[0]
        full_heads = heads if total_heads is None else total_heads
        key = (layer.index, self.stage, self.step, layer.head_offset)
        if key not in self.data:
            shape = (full_heads, experts)
            self.data[key] = (
                torch.zeros(shape, dtype=torch.int64, device=ids.device),
                torch.zeros(shape, dtype=torch.float32, device=ids.device),
            )
        hits, mass = self.data[key]
        if hits.shape[0] != full_heads:
            raise ValueError("inconsistent local head count for router stats")
        hits_slice = hits[head_start : head_start + heads]
        mass_slice = mass[head_start : head_start + heads]
        local = ids.reshape(heads, -1).long()
        if counts is None:
            hits_slice.scatter_add_(1, local, torch.ones_like(local))
        else:
            hits_slice.add_(counts.view_as(hits_slice))
        mass_slice.scatter_add_(1, local, weights.detach().reshape(heads, -1).float())

    def save(self, root, rank, heads):
        if not self.data:
            raise RuntimeError("no router decisions captured")
        keys = sorted(self.data)
        import torch

        counts, mass = (torch.stack(items).cpu().numpy() for items in zip(*(self.data[k] for k in keys)))
        np.savez(Path(root) / f"routes-{rank}.npz", keys=keys, counts=counts, mass=mass, heads=heads)
        self.data.clear()


def _summary(counts, mass):
    half = mass.shape[-1] // 2
    top = np.sort(mass, axis=-1)[..., -half:].sum()
    total = mass.sum()
    # An expert is cold below 10% of its own head's mean selection frequency.
    cold = counts < 0.1 * counts.mean(axis=-1, keepdims=True)
    return {
        "active_fraction": float((counts > 0).mean()),
        "never_selected": int((counts == 0).sum()),
        "cold_experts": int(cold.sum()),
        "selections": int(counts.sum()),
        "top_half_weight_fraction": float(top / total) if total else 0.0,
        "cold_weight_fraction": float(mass[cold].sum() / total) if total else 0.0,
    }


def merge_stats(root, world, output, requests):
    """Ranks own disjoint contiguous heads. Reject incomplete or overlapping rank files."""
    layers = {}
    expected = None
    offset = 0
    for rank in range(world):
        with np.load(Path(root) / f"routes-{rank}.npz", allow_pickle=False) as part:
            keys, counts, masses, heads = part["keys"], part["counts"], part["mass"], int(part["heads"])
        signature = (keys[:, :3].tolist(), counts.shape, heads)
        if expected is None:
            expected = signature
        if (
            expected != signature
            or counts.shape != masses.shape
            or heads != world * counts.shape[1]
            or not np.all(keys[:, 3].astype(int) == offset)
            or not np.isfinite(masses).all()
        ):
            raise ValueError("inconsistent router rank data")
        for (layer, stage, step, _), hits, mass in zip(keys, counts, masses, strict=True):
            record = layers.setdefault(str(layer), {"steps": {}})
            key = f"{stage}/{step}"
            entry = record["steps"].setdefault(key, {"counts": [], "weight_mass": []})
            entry["counts"].extend(hits.tolist())
            entry["weight_mass"].extend(mass.tolist())
        offset += counts.shape[1]

    for layer in layers.values():
        steps = list(layer["steps"].values())
        counts = sum(np.asarray(row["counts"]) for row in steps)
        mass = sum(np.asarray(row["weight_mass"]) for row in steps)
        layer.update(_summary(counts, mass))
        layer["heads"] = [_summary(c, m) for c, m in zip(counts, mass)]
        for row in steps:
            row.update(_summary(np.asarray(row["counts"]), np.asarray(row["weight_mass"])))
    report = {"requests": requests, "world_size": world, "layers": layers}
    atomic_text(output, json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
