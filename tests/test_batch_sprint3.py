import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_convert import example

from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v.batch import read_requests, run_requests
from magi2_kit.integrations.lightx2v.router_stats import RoutingCounters, merge_stats


@pytest.mark.parametrize(
    ("profile", "world", "layers", "bucket"),
    [
        ("s5000-2x-stream", 2, 12, False),
        ("s5000-1x-stream", 1, 4, False),
        ("s5000-4x-compact", 4, None, False),
        ("s5000-8x-quality", 8, None, True),
    ],
)
def test_defaults(profile, world, layers, bucket, capsys):
    args = ["infer", "--dry-run", "--profile", profile]
    assert main(args) == 0
    record = json.loads(capsys.readouterr().out)
    p = record["profile"]
    c = record["config"]
    assert p["world_size"] == world and not c["vae_decode_parallel"]
    assert p["bucket_dense"] is bucket and not c["cpu_offload"]
    assert p.get("resident_moe_layers") == layers
    assert c["parallel"]["seq_p_size"] == c["parallel"]["ep_size"] == world
    if layers is not None:
        assert p["stream_offload"] and p["policy"] == "experts-fp4-e2m1-g32" and p["fused_moe"]
        assert main([*args, "--resident-moe-layers", "0"]) == 0
        assert json.loads(capsys.readouterr().out)["profile"]["resident_moe_layers"] == 0
        with pytest.raises(ValueError, match="streaming"):
            main([*args, "--variant", "experts-fp8-channel"])
    else:
        with pytest.raises(ValueError, match="resident"):
            main([*args, "--resident-moe-layers", "1"])
    for n in ["-1", "37"]:
        with pytest.raises(ValueError, match="resident"):
            main([*args, "--resident-moe-layers", n])


def test_batch_worker_and_stats(tmp_path, monkeypatch):
    example(tmp_path)
    policy = "experts-fp4-e2m1-g32"
    main(["quantize", "--source", str(tmp_path), "--policy", policy])
    jobs = [
        {
            "task": "t2av",
            "prompt": "桥",
            "output": str(tmp_path / "one.mp4"),
            "seconds": 5.2,
            "resolution": "540p",
            "fps": 12.5,
            "seed": 0,
        },
        {
            "task": "i2av",
            "image_path": "x.png",
            "prompt": "time",
            "output": str(tmp_path / "two.mp4"),
            "progressive_resolution": True,
            "reference_groups": [{"audio_path": "x.wav"}],
            "seed": 99,
        },
    ]
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(jobs))
    output = tmp_path / "stats.json"
    launched = []
    executed = []

    def start(cmd, env, check):
        profile = json.loads(env["MAGI2_KIT_PROFILE"])
        assert "--nproc-per-node=2" in cmd and "--prompt" not in cmd and "--save_result_path" not in cmd
        queue = Path(profile["requests_file"])
        launched.append(queue)
        assert profile["rotation"] == 0 and profile["resident_moe_layers"] == 8
        runner = SimpleNamespace(
            config={},
            prepare_request=lambda job: SimpleNamespace(**job),
            run_request=executed.append,
            clear_warmup_state=lambda: None,
        )
        run_requests(runner, json.loads(queue.read_text()))
        for rank in range(2):
            stats = RoutingCounters()
            stats.step = 0
            ids = torch.tensor([[[0, 1, 2, 3]]])
            weights = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
            for _ in range(2):
                stats.record(SimpleNamespace(index=2, head_offset=rank), ids, weights, 8)
            stats.save(profile["stats_dir"], rank, 2)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", start)
    args = [
        "infer",
        "--profile",
        "s5000-2x-stream",
        "--model-path",
        str(tmp_path),
        "--resident-moe-layers",
        "8",
        "--requests-json",
        str(path),
        "--router-stats-out",
        str(output),
    ]
    assert main(args) == 0
    assert len(launched) == 1 and not launched[0].exists()
    assert [r.seed for r in executed] == [0, 99] and not hasattr(executed[1], "seconds")
    assert (
        executed[1].reference_groups == jobs[1]["reference_groups"]
        and executed[1].progressive_resolution
    )
    assert executed[0].save_result_path == jobs[0]["output"]
    data = json.loads(output.read_text())
    assert data["requests"] == 2
    layer = data["layers"]["2"]
    assert layer["never_selected"] == 8 and layer["cold_experts"] == 8
    assert layer["top_half_weight_fraction"] == 1 and layer["active_fraction"] == 0.5
    assert layer["steps"]["main/0"]["weight_mass"] == [[2, 4, 6, 8, 0, 0, 0, 0]] * 2
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=13))
    assert main(args) == 13 and json.loads(output.read_text()) == data


@pytest.mark.parametrize(
    "updates",
    [
        {"image_path": "foo"},
        {"task": "i2av"},
        {"task": "bad"},
        {"fps": 30},
        {"seconds": -1},
        {"progressive_resolution": True, "resolution": "540p"},
        {"seed": True},
        {"reference_groups": [1]},
        {"prompt": ""},
        {"output": None},
        {"weight_path": "unexpected"},
    ],
)
def test_invalid_request(updates, tmp_path):
    path = tmp_path / "batch.json"
    job = {"prompt": "p", "output": "a.mp4", **updates}
    for data in [[], [job], [{"output": "a.mp4", "prompt": "p"}] * 2]:
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            read_requests(path)


def test_coverage_step_and_duplicate_rank_validation(tmp_path):
    class Scheduler:
        def prepare_step(self, step_idx):
            return step_idx

    class Runner:
        def _denoise(self, start_step=0):
            return Scheduler().prepare_step(12)

    stats = RoutingCounters()
    with stats.observe(Runner, Scheduler):
        for start in (0, 12):
            assert Runner()._denoise(start_step=start) == 12
            stats.record(
                SimpleNamespace(index=2, head_offset=0),
                torch.tensor([[[1, 2]]]),
                torch.tensor([[[0.25, 0.75]]]),
                4,
            )
        draft = Runner()
        draft.input_info = SimpleNamespace(progressive_resolution=True)
        draft._denoise()
        assert stats.stage == "draft"
    assert set(stats.data) == {(2, "main", 12, 0), (2, "refinement", 12, 0)}
    stats.save(tmp_path, 0, 2)
    (tmp_path / "routes-1.npz").write_bytes((tmp_path / "routes-0.npz").read_bytes())
    with pytest.raises(ValueError, match="inconsistent"):
        merge_stats(tmp_path, 2, tmp_path / "bad.json", 1)
    assert not (tmp_path / "bad.json").exists()


def test_per_request_state_released_even_on_error():
    trace = []

    class Runner:
        def prepare_request(self, job):
            return job["id"]

        def run_request(self, job):
            trace.append(job)
            if job == 2:
                raise RuntimeError("error")

        def clear_warmup_state(self):
            trace.append("clear")

    with pytest.raises(RuntimeError, match="error"):
        run_requests(Runner(), [{"id": i} for i in (1, 2, 3)])
    assert trace == [1, "clear", 2, "clear"]


def test_doctor_stream_goal():
    from magi2_kit.doctor.probes import _profile

    device = {"name": "MTT S5000", "arch": "mp_31"}
    assert _profile("musa", [device], "stream") == "s5000-1x-stream"
    assert _profile("musa", [device] * 8, "stream") == "s5000-2x-stream"


@pytest.mark.parametrize("fail", [False, True])
def test_batch_runner_built_once_and_cleanup(tmp_path, monkeypatch, fail):
    import sys

    import torch.distributed as dist

    from magi2_kit.integrations.lightx2v.batch import batch_infer

    trace = []
    jobs = [{"task": "t2av", "prompt": "a"}, {"task": "i2av", "prompt": "b", "image_path": "bird.jpg"}]
    queue = tmp_path / "q.json"
    queue.write_text(json.dumps(jobs))

    def run(data):
        trace.append(data["task"])
        if fail and data["task"] == "i2av":
            raise RuntimeError("test failure")

    def build(config):
        trace.append("load")
        return SimpleNamespace(
            config=config,
            prepare_request=lambda data: data,
            run_request=run,
            clear_warmup_state=lambda: trace.append("clear"),
            close=lambda: trace.append("close"),
        )

    def module(name, **kwargs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**kwargs))

    config = {"parallel": True, "model_cls": "magi2"}
    spec = SimpleNamespace(
        get_tasks=lambda cfg: ["t2av", "i2av"],
        get_arguments=lambda cfg, task: {},
        prepare_runner=lambda runner, args: trace.append("prepare"),
    )
    schema = SimpleNamespace(model_validate=lambda job: SimpleNamespace(model_dump=lambda **kw: job))
    module("lightx2v.models.runners.registry", get_model_spec=lambda name: spec)
    module("lightx2v.models.runners.request_args", create_request_model=lambda name, args: schema)
    module("lightx2v.models.runners.runner_factory", build_runner=build)
    module("lightx2v.models.runners.config", validate_config_paths=lambda config: None)
    module("lightx2v.utils.cli", parse_cli_inputs=lambda: (None, config, None))
    module(
        "lightx2v.utils.parallel", configure_nccl_graph=lambda cfg: None, init_parallel=lambda cfg: None
    )
    module(
        "lightx2v_platform.registry_factory",
        PLATFORM_DEVICE_REGISTER={
            "musa": SimpleNamespace(init_parallel_env=lambda: trace.append("init"))
        },
    )
    monkeypatch.setenv("PLATFORM", "musa")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: trace.append("destroy"))
    if fail:
        with pytest.raises(RuntimeError, match="test failure"):
            batch_infer(queue)
    else:
        batch_infer(queue)
    assert trace == ["init", "load", "prepare", "t2av", "clear", "i2av", "clear", "close", "destroy"]
