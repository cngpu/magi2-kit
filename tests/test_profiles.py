import pytest

from magi2_kit.integrations.lightx2v import deployment, load_profile


@pytest.mark.parametrize(
    "name,world,shard",
    [
        ("s5000-4x-compact", 4, True),
        ("s5000-8x-long", 8, True),
        ("s5000-8x-fast", 8, False),
        ("s5000-8x-quality", 8, True),
        ("cuda-8x", 8, False),
        ("generic-fallback", 1, False),
    ],
)
def test_profiles(name, world, shard, tmp_path):
    profile = load_profile(name)
    config = deployment(profile, tmp_path)
    assert config["parallel"]["seq_p_size"] == config["parallel"]["ep_size"] == world
    assert config["dense_weight_sharding"] is shard
    assert not config["cpu_offload"]
    if name.startswith("s5000"):
        assert "dit_quant_scheme" not in config
        assert profile["dense"] == "bf16"
        assert ("fp8" in config["base_ckpt"]) == (name.endswith("quality"))


def test_reject_arbitrary_profile():
    with pytest.raises(ValueError):
        load_profile("../../pyproject")


def test_fp4_and_full_override(capsys):
    import json

    from magi2_kit.cli import main

    for policy, kind in [
        ("experts-fp4-e2m1-g32", "fp4_e2m1_g32"),
        ("full-fp8-channel", "fp8_e4m3_channel"),
    ]:
        main(["infer", "--dry-run", "--profile", "s5000-8x-quality", "--variant", policy])
        report = json.loads(capsys.readouterr().out)
        assert report["profile"]["routed_experts"] == kind
        assert report["config"]["base_ckpt"].endswith(policy)
        assert ("dit_quant_scheme" in report["config"]) == policy.startswith("full-")


def test_compact_can_use_mate_s4(capsys):
    import json

    from magi2_kit.cli import main

    base = ["infer", "--dry-run", "--profile", "s5000-4x-compact"]
    main([*base, "--activation", "fp8"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["profile"]["activation"] == "fp8"
    assert cfg["profile"]["prefer_mate"] is True
    with pytest.raises(ValueError, match="activation"):
        main([*base, "--variant", "experts-fp4-e2m1-g32", "--activation", "bf16"])
