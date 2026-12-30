"""Calibration takes routed (not combined) outputs on the same teacher input."""

import json
from collections import defaultdict
from pathlib import Path

import torch


class RouterStats:
    def __init__(self, num_experts=256, *, head_offset=0):
        self.head_offset = head_offset
        self.experts = num_experts
        self._rows = {}
        self._tokens = defaultdict(int)

    @torch.no_grad()
    def update(self, layer, timestep, modality, ids, weights, teacher, candidate):
        """IDs, p: [heads,tokens,k], f: [heads,tokens,k,d]. Call once per modality chunk."""
        if (
            ids.ndim != 3
            or ids.shape != weights.shape
            or teacher.shape != candidate.shape
            or teacher.shape[:-1] != ids.shape
        ):
            raise ValueError("inconsistent routed shapes")
        h, t, _ = ids.shape
        if not t:
            return
        index = ids.flatten(1).long()
        w = weights.double().flatten(1)
        power = teacher.float().square().mean(-1).flatten(1)
        error = (teacher.float() - candidate.float()).square().sum(-1).flatten(1)
        totals = torch.zeros((4, h, self.experts), device=ids.device, dtype=torch.float64)
        for dst, src in zip(totals, (torch.ones_like(w), w, power, w.square() * error)):
            dst.scatter_add_(1, index, src.double())
        key = (int(layer), int(timestep), str(modality))
        self._tokens[layer] += t
        if key in self._rows:
            self._rows[key] += totals.cpu()
        else:
            self._rows[key] = totals.cpu()

    def save(self, path):
        stats = []
        scores = defaultdict(float)
        for (layer, t, m), rows in sorted(self._rows.items()):
            for h, e in rows[0].nonzero().tolist():
                count, mass, power, error = rows[:, h, e].tolist()
                global_head = h + self.head_offset
                stats.append(
                    dict(
                        layer=layer,
                        head=global_head,
                        expert=e,
                        timestep=t,
                        modality=m,
                        count=int(count),
                        mass=mass,
                        rms=(power / count) ** 0.5,
                    )
                )
                scores[f"{layer}:{global_head}:{e}"] += error / self._tokens[layer]
        Path(path).write_text(json.dumps(dict(scores=scores, stats=stats), allow_nan=False))
