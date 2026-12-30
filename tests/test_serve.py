import json
import os
import signal
import threading
from contextlib import nullcontext
from datetime import timedelta
from http.client import HTTPConnection
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v.batch import read_requests, run_requests
from magi2_kit.serve.http import listen
from magi2_kit.serve.runtime import dispatch


def request(port, path, data=None, mime="application/json", headers=None, method=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    try:
        conn.request(
            method or ("GET" if data is None else "POST"),
            path,
            data,
            {"Content-Type": mime, **(headers or {})},
        )
        r = conn.getresponse()
        payload = r.read()
        if r.getheader("Content-Type") == "application/json" and payload:
            payload = json.loads(payload)
        return r.status, payload, r.getheader("Content-Range")
    finally:
        conn.close()


class Runner:
    def __init__(self, rank=0):
        self.config = {"taylor_skip_steps": [4, 8]}
        self.rank = rank
        self.trace = []
        self.cleared = 0

    def prepare_request(self, job):
        assert "taylor_skip_steps" not in job
        return job

    def run_request(self, job):
        self.trace.append((job["prompt"], self.config["taylor_skip_steps"]))
        if job["prompt"] == "fail" and self.rank == 1:
            raise RuntimeError("rank 1 test failure")
        if job.get("image_path"):
            assert Path(job["image_path"]).read_bytes().startswith(b"\x89PNG")
            assert len(job["reference_groups"]) == 3
            assert all(Path(next(iter(r.values()))).exists() for r in job["reference_groups"])
        if self.rank == 0 and "save_result_path" in job:
            Path(job["save_result_path"]).write_bytes(b"0123456789")

    def clear_warmup_state(self):
        self.cleared += 1


def _distributed(rank, root):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(Path(root) / "sync").as_uri(),
        timeout=timedelta(seconds=40),
    )
    runner = Runner(rank)
    try:
        stop = threading.Event()
        with listen("127.0.0.1", 0, root, "test", [4, 8]) if rank == 0 else nullcontext(None) as server:
            if rank == 0:
                port = server.server_port
                ids = []
                for prompt in ("first", "fail", "last"):
                    status, r, _ = request(
                        port, "/api/jobs", {"prompt": prompt, "taylor_cache": prompt != "last"}
                    )
                    assert status == 202
                    ids.append(r["id"])
                assert request(port, "/health")[1]["queue_length"] == 3
                stop.set()
            dispatch(runner, server.jobs if server else None, stop)
            assert runner.trace == [("first", [5, 8, 11, 14]), ("fail", [5, 8, 11, 14]), ("last", [])]
            assert runner.cleared == 3 and runner.config == {"taylor_skip_steps": [4, 8]}
            if rank == 0:
                rows = [request(port, "/api/jobs/" + uid)[1] for uid in ids]
                assert [row["status"] for row in rows] == ["completed", "failed", "completed"]
                assert request(port, "/api/outputs/" + ids[1] + ".mp4")[0] == 404
                assert request(port, rows[-1]["output"])[1] == b"0123456789"
                assert request(port, "/api/jobs", {"prompt": "late"})[0] == 503
    finally:
        dist.destroy_process_group()


def test_real_http_two_gloo_workers(tmp_path):
    torch.multiprocessing.spawn(_distributed, args=(str(tmp_path),), nprocs=2, join=True)


def multipart():
    payload = bytearray()

    def field(name, body, filename=None):
        extra = '; filename="' + filename + '"' if filename else ""
        payload.extend(
            f'--kit\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n\r\n'.encode()
            + body
            + b"\r\n"
        )

    field("prompt", "海边".encode())
    field("fps", b"25")
    field("resolution", b"720p")
    field("seconds", b"10")
    field("seed", b"0")
    field("progressive_resolution", b"true")
    field("first_frame", b"\x89PNG\r\n\x1a\ntest", "../../pic.png")
    field("references", b"\xff\xd8\xfftest", "pic.jpg")
    field("references", b"RIFF1234WAVEtest", "test.wav")
    field("references", b"0000ftypisomtest", "test.mp4")
    return bytes(payload + b"--kit--\r\n")


def test_upload_output_range_and_boundaries(tmp_path):
    with listen("127.0.0.1", 0, tmp_path, "stream", [5, 9]) as server:
        port = server.server_port
        assert b"<video" in request(port, "/")[1]
        assert request(port, "/health")[1]["model"] == "loading"
        for bad in [
            {"output": "../bad.mp4"},
            {"reference_groups": "x"},
            {"image_path": "x"},
            {"task": "i2av"},
            {"taylor_cache": True, "progressive_resolution": True, "fps": 25, "resolution": "720p"},
            {"taylor_skip_steps": [4, 5, 6]},
            {"seconds": -5},
            {"aspect_ratio": "x"},
            {"seed": -1},
        ]:
            assert request(port, "/api/jobs", {"prompt": "a", **bad})[0] == 400
        assert (
            request(port, "/api/jobs", {"prompt": "x"}, headers={"Origin": "http://other.invalid"})[0]
            == 403
        )
        assert request(port, "/api/jobs", b"x", headers={"Content-Length": str(129 * 1024**2)})[0] == 413
        mime = "multipart/form-data; boundary=kit"
        assert request(port, "/api/jobs", multipart().replace(b"WAVE", b"junk"), mime)[0] == 400
        assert not list(server.jobs.uploads.iterdir())
        status, info, _ = request(port, "/api/jobs", multipart(), mime)
        assert status == 202
        uid, job = server.jobs.take()
        assert info["id"] == uid and job["task"] == "i2av" and job["seed"] == 0
        assert Path(job["image_path"]).parent == server.jobs.uploads / uid
        assert request(port, "/api/jobs/" + uid)[1]["status"] == "running"
        runner = Runner()
        run_requests(runner, [job])
        assert runner.trace == [("海边", [])]
        server.jobs.finish(uid, False)
        assert not Path(job["image_path"]).exists()
        output = request(port, "/api/jobs/" + uid)[1]["output"]
        assert request(port, output, headers={"Range": "bytes=3-6"}) == (206, b"3456", "bytes 3-6/10")
        assert request(port, output, headers={"Range": "bytes=-3"})[1] == b"789"
        assert request(port, output, headers={"Range": "bytes=1-"})[1] == b"123456789"
        assert request(port, output, method="HEAD")[1] == b""
        assert request(port, output + "?download")[1] == b"0123456789"
        for hdr in ("bytes=10-", "bytes=5-2", "bytes=-", "bytes=1-3,4-5"):
            assert request(port, output, headers={"Range": hdr})[0] == 416
        for suffix in (
            "../pic.png",
            "%2e%2e%2fmodel",
            "/" + uid + ".mp4",
            "not-a-job.mp4",
            uid + ".mp4/../other",
        ):
            assert request(port, "/api/outputs/" + suffix)[0] == 404
        path = Path(job["save_result_path"])
        path.unlink()
        path.symlink_to(__file__)
        assert request(port, output)[0] == 404


@pytest.mark.parametrize("cmd", ["infer", "serve"])
def test_taylor_cli(cmd, capsys):
    args = [cmd, "--profile", "s5000-4x-720p", "--dry-run", "--sage"]
    for skip, expected in [
        (["--taylor-cache"], [5, 8, 11, 14]),
        (["--taylor-skip-steps", "4,6,8,10,12,14"], [4, 6, 8, 10, 12, 14]),
    ]:
        assert main([*args, *skip]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["config"]["taylor_skip_steps"] == expected
        assert result["profile"]["sage"]
    for invalid in ["1", "16", "4,4", "8,7", "3,4,5", "5,6,7,9", "3,", "2.5"]:
        with pytest.raises(ValueError):
            main([*args, "--taylor-skip-steps", invalid])
    if cmd == "infer":
        with pytest.raises(ValueError):
            main([*args, "--taylor-cache", "--", "--infer_steps", "10"])


def test_taylor_per_job_override(tmp_path):
    path = tmp_path / "jobs.json"
    opts = [
        {},
        {"taylor_cache": False},
        {"taylor_cache": True},
        {"taylor_skip_steps": [3, 4, 7], "infer_steps": 8},
    ]
    path.write_text(
        json.dumps([{"prompt": str(i), "output": str(i) + ".mp4", **v} for i, v in enumerate(opts)])
    )
    runner = Runner(1)
    run_requests(runner, read_requests(path, [4, 8]))
    assert runner.trace == [("0", [4, 8]), ("1", []), ("2", [5, 8, 11, 14]), ("3", [3, 4, 7])]
    assert runner.config == {"taylor_skip_steps": [4, 8]}


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_shutdown_handler(tmp_path, sig):
    from magi2_kit.serve.runtime import service

    original = signal.getsignal(sig)
    options = {
        "host": "127.0.0.1",
        "port": 0,
        "output_dir": tmp_path,
        "profile": "test",
        "stop_file": tmp_path / "stop",
    }
    with service(options, None, []) as run:
        os.kill(os.getpid(), sig)
        run(Runner())
    assert signal.getsignal(sig) == original


def test_serve_launch_config(tmp_path, monkeypatch):
    from test_convert import example

    from magi2_kit.formats import BACKBONE

    example(tmp_path)
    assert (
        main(["quantize", "--source", str(tmp_path), "--profile", "s5000-4x-720p", "--device", "cpu"])
        == 0
    )
    seen = []

    def launch(argv, env, stop_file):
        assert "--nproc-per-node=4" in argv and "--prompt" not in argv
        cfg = json.loads(Path(argv[argv.index("--config_json") + 1]).read_text())
        assert cfg["taylor_skip_steps"] == [4, 8] and cfg["dit_quant_scheme"] == "fp8-triton"
        assert cfg["dense_weight_sharding"] and not cfg["cpu_offload"]
        assert cfg["base_ckpt"] == str(tmp_path / "variants" / BACKBONE)
        profile = json.loads(env["MAGI2_KIT_PROFILE"])
        assert profile["server"]["stop_file"] == stop_file
        assert profile["server"]["output_dir"] == str(tmp_path / "videos")
        assert profile["server"]["host"] == "127.0.0.1" and profile["server"]["port"] == 8080
        seen.append(Path(stop_file).parent)
        return 0

    monkeypatch.setattr("magi2_kit.serve.launch", launch)
    assert (
        main(
            [
                "serve",
                "--profile",
                "s5000-4x-720p",
                "--model-path",
                str(tmp_path),
                "--taylor-skip-steps",
                "4,8",
                "--output-dir",
                str(tmp_path / "videos"),
            ]
        )
        == 0
    )
    assert len(seen) == 1 and not seen[0].exists()


def test_http_drain_rejects_jobs_while_running(tmp_path):
    with listen("127.0.0.1", 0, tmp_path, "test", []) as server:
        jobs = server.jobs
        jobs.stop_file = tmp_path / "stop"
        port = server.server_port
        assert request(port, "/api/jobs", {"prompt": "one", "seconds": 1})[0] == 202
        uid, _ = jobs.take()
        jobs.stop_file.touch()
        assert request(port, "/health")[1]["model"] == "draining"
        assert request(port, "/api/jobs", {"prompt": "two"})[0] == 503
        jobs.finish(uid, True)
        assert jobs.pending.empty()
