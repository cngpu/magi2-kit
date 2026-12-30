import json

import pytest
import torch

from magi2_kit.quantize.calibration import RouterStats
from magi2_kit.quantize.policy import Policy


def test_importance_and_rank_budget(tmp_path):
    stats = RouterStats(num_experts=4)
    ids = torch.tensor([[[0, 1]], [[1, 3]]])
    weights = torch.tensor([[[0.25, 0.75]], [[0.5, 0.5]]])
    outputs = torch.tensor([[[[4.0, 0.0], [4.0, 4.0]]], [[[1.0, 1.0], [1.0, 2.0]]]])
    stats.update(2, 3, "audio", ids, weights, outputs, torch.zeros_like(outputs))
    stats.update(2, 4, "video", ids, weights, outputs, torch.zeros_like(outputs))
    path = tmp_path / "scores.json"
    stats.save(path)
    data = json.loads(path.read_text())
    row = data["stats"][0]
    assert row["count"] == 1 and row["mass"] == 0.25 and row["rms"] == pytest.approx(8**0.5)
    assert data["scores"]["2:0:1"] == 18
    policy = Policy("experts-mixed-int4-fp8", sensitivity=path, top_percent=25, ep=2, heads=2, experts=4)
    assert policy.hot[2] == [1, 7]
    explicit = Policy("experts-mixed-int4-fp8", layers=(2, 37))
    assert (
        explicit.kind("block.layers.37.mlp.moe_mlp.W_down", torch.bfloat16, (4096, 512, 2048))
        == "fp8_channel"
    )


def test_merge_disjoint_rank_calibrations(tmp_path):
    paths = []
    for offset in [0, 1]:
        stats = RouterStats(num_experts=4, head_offset=offset)
        ids = torch.tensor([[[1, 2]]])
        y = torch.tensor([[[[1.0], [2.0]]]])
        stats.update(2, 1, "audio", ids, torch.ones_like(ids).float(), y, y * 0)
        paths.append(tmp_path / f"{offset}.json")
        stats.save(paths[-1])

    def mixed(files):
        return Policy(
            "experts-mixed-int4-fp8",
            sensitivity=files,
            top_percent=50,
            rank_cap=1,
            ep=2,
            heads=2,
            experts=4,
        )

    assert mixed(paths).hot[2] == [2, 6]
    with pytest.raises(ValueError, match="missing"):
        mixed(paths[:1])
    with pytest.raises(ValueError, match="overlap"):
        mixed([*paths, paths[0]])
