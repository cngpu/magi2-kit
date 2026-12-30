import hashlib
import json

import pytest
from test_convert import example

from magi2_kit.quantize.convert import INDEX, convert
from magi2_kit.quantize.policy import Policy


def test_source_and_target_digests(tmp_path):
    example(tmp_path)
    p = Policy("experts-int4-g128")
    (out,) = convert(tmp_path, tmp_path / "out", [p])
    manifest = json.loads((out / "manifest.json").read_text())
    for name, record in manifest["shards"].items():
        assert (
            record["source_sha256"]
            == hashlib.sha256((tmp_path / "base" / name).read_bytes()).hexdigest()
        )
        assert record["sha256"] == hashlib.sha256((out / name).read_bytes()).hexdigest()


def test_index_must_match_headers(tmp_path):
    example(tmp_path)
    (tmp_path / "base" / INDEX).write_text(json.dumps({"weight_map": {"wrong": "model-01.safetensors"}}))
    with pytest.raises(ValueError, match="index"):
        convert(tmp_path, tmp_path / "out", [Policy("experts-int4-g128")])


def test_bad_recipe_leaves_completed_targets_intact(tmp_path):
    example(tmp_path)
    first = Policy("experts-fp8-channel")
    mixed = Policy("experts-mixed-int4-fp8", layers=(2,))
    good, _ = convert(tmp_path, tmp_path / "out", [first, mixed])
    changed = Policy("experts-mixed-int4-fp8", layers=(37,))
    with pytest.raises(ValueError, match="recipe"):
        convert(tmp_path, tmp_path / "out", [first, changed])
    assert json.loads((good / "manifest.json").read_text())["complete"]


def test_missing_numbered_shard_without_index(tmp_path):
    example(tmp_path)
    src = tmp_path / "base"
    (src / "model-01.safetensors").rename(src / "model-00001-of-00003.safetensors")
    (src / "model-02.safetensors").rename(src / "model-00003-of-00003.safetensors")
    with pytest.raises(ValueError, match="numbered"):
        convert(tmp_path, tmp_path / "out", [Policy("experts-int4-g128")])
    assert not (tmp_path / "out").exists()


def test_preflight_all_headers_before_changing_existing_output(tmp_path):
    import torch
    from safetensors.torch import save_file
    from test_convert import DOWN

    example(tmp_path)
    policy = Policy("experts-int4-g128")
    (out,) = convert(tmp_path, tmp_path / "out", [policy])
    save_file(
        {DOWN.replace("layers.2", "layers.3"): torch.zeros(1, 32, 33).bfloat16()},
        tmp_path / "base/model-02.safetensors",
    )
    with pytest.raises(ValueError, match="incompatible"):
        convert(tmp_path, tmp_path / "out", [policy])
    assert json.loads((out / "manifest.json").read_text())["complete"]


def test_relocation_skips_unchanged_source(tmp_path, monkeypatch):
    import shutil

    from magi2_kit.checkpoint import reader

    example(tmp_path)
    p = Policy("experts-int4-g128")
    (out,) = convert(tmp_path, tmp_path / "out", [p])
    old = (out / "model-01.safetensors").stat().st_mtime_ns
    shutil.copytree(tmp_path / "base", tmp_path / "copy")
    monkeypatch.setattr(reader, "iter_tiles", lambda *a: pytest.fail("requantized unchanged payload"))
    convert(tmp_path / "copy", tmp_path / "out", [p])
    assert (out / "model-01.safetensors").stat().st_mtime_ns == old


def test_interrupted_new_policy_does_not_invalidate_old(tmp_path, monkeypatch):
    from magi2_kit.checkpoint import reader

    example(tmp_path)
    p = Policy("experts-int4-g128")
    (out,) = convert(tmp_path, tmp_path / "out", [p])
    stamps = {x.name: x.stat().st_mtime_ns for x in out.iterdir()}

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(reader, "iter_tiles", interrupt)
    with pytest.raises(KeyboardInterrupt):
        convert(tmp_path, tmp_path / "out", [p, Policy("experts-fp8-block128")])
    assert json.loads((out / "manifest.json").read_text())["complete"]
    assert stamps == {x.name: x.stat().st_mtime_ns for x in out.iterdir()}


def test_lock_and_cleanup(tmp_path):
    import fcntl
    import os

    example(tmp_path)
    p = Policy("experts-int4-g128")
    (out,) = convert(tmp_path, tmp_path / "out", [p])
    orphan = out / ".magi2-killed.tmp"
    orphan.touch()
    other = out / "external.tmp"
    other.touch()
    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            convert(tmp_path, tmp_path / "out", [p])
        assert orphan.exists()
    finally:
        os.close(fd)
    convert(tmp_path, tmp_path / "out", [p])
    assert not orphan.exists() and other.exists()


def test_checkpoint_verification(tmp_path):
    from magi2_kit.cli import main

    example(tmp_path)
    (out,) = convert(tmp_path, tmp_path / "out", [Policy("experts-int4-g128")])
    args = ["infer", "--profile", "s5000-8x-fast", "--base", str(out), "--dry-run", "--verify"]
    assert main(args) == 0
    file = out / "model-01.safetensors"
    b = file.read_bytes()
    file.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
    with pytest.raises(ValueError, match="sha256"):
        main(args)
    file.write_bytes(b[:-1])
    with pytest.raises(ValueError, match="size"):
        main(args[:-1])


def test_preserve_model_root_auxiliary_files(tmp_path):
    example(tmp_path)
    for name in ("LICENSE", "NOTICE", "audio_latent_stats.safetensors"):
        (tmp_path / "base" / name).rename(tmp_path / name)
    (out,) = convert(tmp_path, tmp_path / "out", [Policy("experts-fp8-channel")])
    for name in ("LICENSE", "NOTICE", "audio_latent_stats.safetensors"):
        assert (out / name).read_bytes() == (tmp_path / name).read_bytes()
