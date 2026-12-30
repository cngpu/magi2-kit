import json
from types import SimpleNamespace

import torch
from test_convert import DOWN, GATE, UP, example

from magi2_kit.integrations.lightx2v.adapter import ResidentAdapter, hooks
from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.policy import MIXED, Policy


def test_rank_slicing_and_hook_lifetime(tmp_path):
    example(tmp_path)
    path = tmp_path / "s.json"
    path.write_text('{"2:0:1":1,"2:1:2":2}')
    p = Policy(MIXED, sensitivity=path, ep=2, heads=2, experts=4, top_percent=25)
    (out,) = convert(tmp_path, tmp_path / "out", [p])
    unit = "blocks.2"
    prefix = unit + ".mlp.moe_mlp."
    raw_keys = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    mapping = {
        UP: prefix + "experts.w13_weight",
        DOWN: prefix + "experts.w2",
        GATE: prefix + "router.gate",
    }
    pairs = [(key, mapping.get(key, key)) for key, file in raw_keys.items() if "01" in file]
    units = {unit: {str(out / "model-01.safetensors"): pairs}}
    registry = {}
    loader = ResidentAdapter(p.metadata(), (4, 8), "cpu", registry)
    raw = next(loader.prepare(units, [unit], ("moe_mlp.router.gate",), None))
    assert list(raw) == [prefix + "router.gate"]
    assert raw[prefix + "router.gate"].shape == (4, 256)
    packed = loader.pack(2, raw)
    q = packed[prefix + "experts.w13_weight"]
    assert q.shape == (3, 512, 128)
    layer = registry[q.data_ptr()]
    assert layer.hot == [2] and layer.banks[1].up.shape == (1, 512, 256)

    class Base:
        def _checkpoint_adapter(self):
            return None

    class Model(Base):
        device = "cpu"
        shard = SimpleNamespace(row_range=(4, 8))
        config = {}

    original = object()
    a = SimpleNamespace(magi2_mh_moe_ranked_op=original)
    io = SimpleNamespace(checkpoint_shapes=lambda path: {UP: (6, 512, 128), UP + "_fp8": (2, 512, 256)})
    with hooks(Model, io, [a], p.metadata(), None, False):
        assert io.checkpoint_shapes(out)[UP] == (8, 512, 256)
        assert isinstance(Model()._checkpoint_adapter(), ResidentAdapter)
        assert a.magi2_mh_moe_ranked_op is not original
    assert Model()._checkpoint_adapter() is None and a.magi2_mh_moe_ranked_op is original


def test_mixed_forward_matches_separate_experts(tmp_path):
    from safetensors.torch import save_file

    from magi2_kit.backends import TorchBackend

    torch.manual_seed(13)
    w13 = torch.randn(16, 256, 128).bfloat16() * 0.03
    w2 = torch.randn(16, 128, 128).bfloat16() * 0.03
    save_file({UP: w13, DOWN: w2}, tmp_path / "model.safetensors")
    path = tmp_path / "scores.json"
    path.write_text('{"2:0:2":4,"2:1:6":5}')
    p = Policy(MIXED, sensitivity=path, ep=2, heads=2, experts=8, top_percent=12.5)
    (out,) = convert(tmp_path, tmp_path / "out", [p])
    prefix = "blocks.2.mlp.moe_mlp.experts."
    filename = str(out / "model.safetensors")
    keys = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    units = {"blocks.2": {filename: [(key, key) for key in keys]}}

    class Model:
        device = "cpu"
        shard = SimpleNamespace(row_range=(8, 16))
        config = {}

    mod = SimpleNamespace(magi2_mh_moe_ranked_op=None)
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})
    x = torch.randn(4, 1, 128).bfloat16()
    gate = torch.ones(8, 128)
    bias = torch.zeros(8)
    with hooks(Model, io, [mod], p.metadata(), TorchBackend(), False):
        loader = Model()._checkpoint_adapter()
        raw = next(loader.prepare(units, ["blocks.2"], ("router.gate",), None))
        packed = loader.pack(2, raw)
        u = packed[prefix + "w13_weight"]
        v = packed[prefix + "w2"]
        y = mod.magi2_mh_moe_ranked_op(x, None, gate, bias, u, v, 8, 5.16, True, "sigmoid", 1, 8)
    g, a = (x[:, 0].float() @ w13[8:].float().transpose(1, 2)).chunk(2, -1)
    hidden = g * torch.sigmoid(1.702 * g) * (a + 1)
    ref = (hidden @ w2[8:].float().transpose(1, 2)).mean(0) * 5.16
    assert torch.nn.functional.cosine_similarity(ref.flatten(), y.float().flatten(), dim=0) > 0.97
