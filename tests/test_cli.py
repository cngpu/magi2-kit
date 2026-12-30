import json
import subprocess
from pathlib import Path

import pytest
from test_convert import example

from magi2_kit.cli import main


def test_cli(tmp_path, capsys):
    example(tmp_path)
    assert main(["quantize", "--policy", "experts-fp8-channel", "--source", str(tmp_path)]) == 0
    path = tmp_path / "variants" / "experts-fp8-channel"
    out = tmp_path / "portable"
    assert (
        main(
            [
                "bundle",
                "export",
                "--profile",
                "s5000-8x-quality",
                "--weights",
                str(path),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert (out / "NOTICE").read_text() == "sample notice"
    assert not list(out.rglob("*.safetensors"))
    assert (out / "weights" / "manifest.json").exists()
    result = subprocess.run(
        [str(out / "infer.sh"), "--dry-run"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout)["config"]["parallel"]["ep_size"] == 8
    with pytest.raises(FileExistsError):
        main(["bundle", "export", "--output", str(out), "--profile", "s5000-8x-quality"])


def test_profile_only_bundle(tmp_path):
    out = tmp_path / "test"
    main(["bundle", "export", "--profile", "s5000-4x-compact", "--output", str(out)])
    assert (out / "LICENSE").stat().st_size > 1000
    assert (out / "NOTICE").is_file()
    assert json.loads((out / "weights" / "manifest.json").read_text())["policy"] == "experts-int4-g128"


def test_weighted_bundle_checks_copied_artifact(tmp_path):
    example(tmp_path)
    main(["quantize", "--policy", "experts-fp4-e2m1-g32", "--source", str(tmp_path)])
    weights = tmp_path / "variants" / "experts-fp4-e2m1-g32"
    portable = tmp_path / "kit with spaces"
    main(
        [
            "bundle",
            "export",
            "--profile",
            "s5000-8x-long",
            "--weights",
            str(weights),
            "--output",
            str(portable),
        ]
    )
    cmd = [str(portable / "infer.sh"), "--dry-run", "--verify", "--base", str(weights)]
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["profile"]["policy"] == "experts-fp4-e2m1-g32"
    manifest = weights / "manifest.json"
    data = json.loads(manifest.read_text())
    data["recipe"]["rotation"] = 128
    manifest.write_text(json.dumps(data))
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and "differs from exported" in result.stderr


def test_infer_torchrun_launch_and_cleanup(monkeypatch, tmp_path):
    from types import SimpleNamespace

    example(tmp_path)
    main(["quantize", "--source", str(tmp_path), "--policy", "experts-int4-g128"])
    seen = []

    def launch(argv, env, check):
        assert argv[1:6] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4", "-m"]
        assert argv[6] == "magi2_kit.integrations.lightx2v.launch"
        assert argv[-2:] == ["--image_path", "first frame.png"]
        path = Path(argv[argv.index("--config_json") + 1])
        assert json.loads(path.read_text())["parallel"]["ep_size"] == 4
        assert env["PLATFORM"] == "musa"
        assert json.loads(env["MAGI2_KIT_PROFILE"])["activation"] == "fp8"
        seen.append(path)
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(subprocess, "run", launch)
    code = main(
        [
            "infer",
            "--profile",
            "s5000-4x-compact",
            "--model-path",
            str(tmp_path),
            "--activation",
            "fp8",
            "--task",
            "i2av",
            "--prompt",
            "a bird",
            "--",
            "--image_path",
            "first frame.png",
        ]
    )
    assert code == 17 and len(seen) == 1 and not seen[0].exists()
