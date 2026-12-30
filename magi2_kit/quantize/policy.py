import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch

from ..formats import BACKBONE, FP4

_DENSE = re.compile(
    r"block\.layers\.\d+\.(?:attention\.(?:linear_qkv|linear_proj)|"
    r"mlp\.(?:(?:shared_|modality_)?(?:gate_up|down)_proj|split_linear|merge_linear))\.weight"
)

EXPERT = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.W_(gate_up|down)$")
MIXED = "experts-mixed-int4-fp8"
QWEN = "qwen-fp8-channel"
FULL = "full-fp8-channel"
ASYM = {
    "experts-asym-w13-fp8-w2-fp4": {"W_gate_up": "fp8_block128", "W_down": "fp4_g32"},
    "experts-asym-w13-fp4-w2-fp8": {"W_gate_up": "fp4_g32", "W_down": "fp8_block128"},
}
FP4_POLICIES = set(ASYM) | {FP4, BACKBONE}
POLICIES = {
    **dict.fromkeys(ASYM, "asymmetric"),
    FP4: "fp4_g32",
    BACKBONE: "fp4_g32",
    "experts-fp8-channel": "fp8_channel",
    "experts-fp8-block128": "fp8_block128",
    FULL: "fp8_channel",
    "experts-int4-g128": "int4_g128",
    "experts-int4-hadamard-h128": "int4_g128",
    "experts-int4-hadamard-h256": "int4_g128",
    MIXED: "int4_g128",
    QWEN: "fp8_channel",
}


def allocate(scores, heads, experts, ep, percent, cap):
    """Use head-major EP ownership. Missing scores do not promote unobserved experts."""
    if (
        heads < 1
        or experts < 1
        or ep < 1
        or heads % ep
        or not 0 <= percent <= 100
        or (cap is not None and cap < 0)
    ):
        raise ValueError("invalid topology, percent or rank cap")
    rank_width = heads // ep * experts
    quota = min(math.ceil(rank_width * percent / 100), rank_width if cap is None else cap)
    ranks = defaultdict(list)
    for key, value in scores.items():
        layer, h, e = map(int, key.split(":"))
        if not (
            2 <= layer <= 37
            and 0 <= h < heads
            and 0 <= e < experts
            and math.isfinite(value)
            and value >= 0
        ):
            raise ValueError(f"invalid sensitivity {key}")
        idx = h * experts + e
        ranks[layer, idx // rank_width].append((-value, idx))
    hot = defaultdict(list)
    for (layer, _), items in sorted(ranks.items()):
        hot[layer].extend(sorted(i for _, i in sorted(items)[:quota]))
    return dict(hot)


def read_scores(paths, heads, ep):
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    merged = {}
    observed = defaultdict(set)
    for path in paths:
        data = json.loads(Path(path).read_text())
        scores = data.get("scores", data)
        if merged.keys() & scores.keys():
            raise ValueError("overlapping sensitivity inputs, use one file per EP rank")
        merged.update(scores)
        if "stats" in data:
            for key in scores:
                layer, h, _ = map(int, key.split(":"))
                observed[layer].add(h * ep // heads)
    if not merged:
        raise ValueError("no sensitivity scores")
    for layer, ranks in observed.items():
        missing = set(range(ep)) - ranks
        if missing:
            raise ValueError(f"layer {layer} missing calibration for EP ranks {sorted(missing)}")
    return merged


class Policy:
    def __init__(
        self,
        name,
        *,
        layers=(),
        sensitivity=None,
        top_percent=5,
        ep=8,
        heads=16,
        experts=256,
        rank_cap=None,
        rotation=None,
        mse_opt=None,
    ):
        if rotation is None:
            rotation = 128 if name == BACKBONE else 0
        if mse_opt is None:
            mse_opt = name == BACKBONE
        self.name = name
        self.format = POLICIES[name]
        self.mse_opt = mse_opt and (name in FP4_POLICIES or self.format == "int4_g128")
        if rotation and (name not in FP4_POLICIES or rotation not in (128, 256)):
            raise ValueError("rotation override requires FP4 H128/H256")
        self.rotation = int(name.rsplit("h", 1)[1]) if "hadamard" in name else rotation
        self.layers = sorted(set(layers)) if name == MIXED else []
        self.hot = {}
        self.ep, self.heads, self.experts = ep, heads, experts
        if name == MIXED:
            if bool(layers) == bool(sensitivity) or any(i < 2 or i > 37 for i in self.layers):
                raise ValueError("mixed requires either --layers (2..37) or --sensitivity")
            if sensitivity:
                self.hot = allocate(
                    read_scores(sensitivity, heads, ep), heads, experts, ep, top_percent, rank_cap
                )

    def metadata(self):
        return dict(
            policy=self.name,
            format=self.format,
            **({"dense": "fp8_channel"} if self.name == BACKBONE else {}),
            **({"projections": ASYM[self.name]} if self.name in ASYM else {}),
            **({"mse_opt": True} if self.mse_opt else {}),
            rotation=self.rotation,
            layers=self.layers,
            hot={str(k): v for k, v in self.hot.items()},
            ep=self.ep,
            heads=self.heads,
            experts=self.experts,
        )

    def kind(self, key, dtype, shape):
        if dtype not in (torch.bfloat16, torch.float16):
            return "copy"
        if self.name == BACKBONE and len(shape) == 2 and _DENSE.fullmatch(key):
            return "fp8_channel"
        if self.name == QWEN:
            if (
                len(shape) == 2
                and key.endswith(".weight")
                and key.split(".")[-2]
                in {
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                    "in_proj_qkv",
                    "in_proj_z",
                    "in_proj_a",
                    "in_proj_b",
                    "out_proj",
                    "in_proj_qkvz",
                    "in_proj_ba",
                    "qkv",
                    "proj",
                    "linear_fc1",
                    "linear_fc2",
                }
            ):
                return "fp8_channel"
            return "copy"
        match = EXPERT.fullmatch(key)
        if match:
            layer = int(match[1])
            if layer in self.layers:
                return "fp8_channel"
            hot = self.hot.get(layer, [])
            if hot:
                if shape[0] != self.heads * self.experts:
                    raise ValueError("expert count does not match sensitivity topology")
                return "mixed" if len(hot) < shape[0] else "fp8_channel"
            if self.name in ASYM:
                return ASYM[self.name]["W_" + match[2]]
            return self.format
        if (
            self.name == FULL
            and len(shape) == 2
            and key.startswith("block.layers.")
            and key.endswith(".weight")
        ):
            if any(part in key for part in (".mhc_", ".router.", ".linear_g.", "_norm.")):
                return "copy"
            return "fp8_channel"
        return "copy"
