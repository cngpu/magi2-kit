import argparse
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from magi2_kit import doctor


def test_no_torch_or_site_packages():
    program = """
from argparse import ArgumentParser
from magi2_kit import doctor
parser = ArgumentParser()
doctor.add_arguments(parser)
raise SystemExit(doctor.run(parser.parse_args(['--json'])))
"""
    response = subprocess.run(
        [sys.executable, "-S", "-c", program],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": "", "PYTHONPATH": ""},
    )
    report = json.loads(response.stdout)
    assert report["backend"] == "cpu"
    assert report["devices"] == []
    assert report["recommended_profile"] == "generic-fallback"
    assert report["pin_memory"]["available"] is False
    assert report["mthreads-gmi"]["path"] is None
    for name in ("torch", "torch_musa", "torchada", "mate", "deep_gemm", "triton"):
        assert not report["packages"][name]["found"]
    assert report["host"]["ram_total_bytes"] > 0
    assert "memlock_soft_bytes" in report["host"]
    assert [d["path"] for d in report["storage"]] == ["/data", "/workspace"]


def _run(capsys, *args):
    parser = argparse.ArgumentParser()
    doctor.add_arguments(parser)
    assert doctor.run(parser.parse_args(list(args))) == 0
    return capsys.readouterr().out


def _device(count=8, name="MTT S5000", capability=(3, 1)):
    return SimpleNamespace(
        is_available=lambda: count > 0,
        device_count=lambda: count,
        get_device_capability=lambda i: capability,
        get_device_properties=lambda i: SimpleNamespace(name=name, total_memory=80 * 2**30),
        mem_get_info=lambda i: ((72 - i) * 2**30, 80 * 2**30),
    )


@pytest.fixture
def fake_torch(monkeypatch):
    from magi2_kit.doctor import probes

    torch = SimpleNamespace(
        musa=_device(),
        cuda=_device(8, "CUDA GPU", (9, 0)),
        empty=lambda *a, **kw: SimpleNamespace(is_pinned=lambda: kw["pin_memory"]),
    )
    monkeypatch.setattr(probes, "import_module", lambda name: torch if name == "torch" else None)
    monkeypatch.setattr(probes.shutil, "which", lambda name: None)
    return torch


@pytest.mark.parametrize(
    ("count", "goal", "expected"),
    [
        (8, "quality", "s5000-8x-quality"),
        (8, "fast", "s5000-8x-fast"),
        (8, "long", "s5000-8x-long"),
        (8, "balanced", "s5000-8x-balanced"),
        (4, "quality", "s5000-4x-compact"),
        (2, "quality", "generic-fallback"),
    ],
)
def test_musa_profiles_and_vram(fake_torch, count, goal, expected, capsys):
    fake_torch.musa = _device(count)
    report = json.loads(_run(capsys, "--json", "--goal", goal))
    assert report["backend"] == "musa"
    assert report["recommended_profile"] == expected
    assert len(report["devices"]) == count
    device = report["devices"][1]
    assert device["arch"] == "mp_31"
    assert device["vram_total_bytes"] == 80 * 2**30
    assert device["vram_free_bytes"] == 71 * 2**30
    assert report["pin_memory"]["available"]


def test_unknown_musa_hardware(fake_torch, capsys):
    fake_torch.musa = _device(8, "MTT unknown", (2, 2))
    assert json.loads(_run(capsys, "--json"))["recommended_profile"] == "generic-fallback"


def test_cuda_survives_broken_musa_and_failed_pin(fake_torch, capsys):
    def broken(*args, **kwargs):
        raise RuntimeError("driver unavailable")

    fake_torch.musa.is_available = fake_torch.empty = broken
    report = json.loads(_run(capsys, "--json"))
    assert report["backend"] == "cuda"
    assert report["recommended_profile"] == "cuda-8x"
    assert report["devices"][0]["arch"] == "sm_90"
    assert report["pin_memory"]["available"] is False
    assert "driver unavailable" in str(report["warnings"])


def test_speed_is_opt_in_and_cleans_up(fake_torch, tmp_path, capsys):
    missing = tmp_path / "missing"
    args = ["--json", "--data-dir", str(tmp_path), "--workspace-dir", str(missing)]
    before, absent = json.loads(_run(capsys, *args))["storage"]
    assert before["free_bytes"] > 0 and "write_mib_s" not in before
    assert absent["free_bytes"] is None
    after, absent = json.loads(_run(capsys, "--speed-check", *args))["storage"]
    assert after["read_mib_s"] > 0 and after["write_mib_s"] > 0
    assert "write_mib_s" not in absent
    assert not list(tmp_path.iterdir())


def test_human_report(fake_torch, capsys):
    summary = _run(capsys)
    for term in (
        "MUSA",
        "mp_31",
        "VRAM",
        "MTT S5000",
        "RAM",
        "memlock",
        "pin_memory",
        "torch_musa",
        "torchada",
        "mate",
        "deep_gemm",
        "triton",
        "mthreads-gmi",
        "/data",
        "/workspace",
        "s5000-8x-quality",
    ):
        assert term in summary


def test_partial_musa_api_and_gmi_timeout(fake_torch, monkeypatch, capsys):
    from magi2_kit.doctor import probes

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("mthreads-gmi", kwargs["timeout"])

    monkeypatch.setattr(probes.shutil, "which", lambda name: "/mock/mthreads-gmi")
    monkeypatch.setattr(
        probes, "subprocess", SimpleNamespace(run=timeout, TimeoutExpired=subprocess.TimeoutExpired)
    )
    del fake_torch.musa.get_device_capability, fake_torch.musa.mem_get_info
    fake_torch.musa.get_device_properties = lambda i: SimpleNamespace(
        name="MTT S5000", major=3, minor=1, total_memory=80 * 2**30
    )
    report = json.loads(_run(capsys, "--json"))
    assert "timed out" in report["mthreads-gmi"]["error"]
    assert report["devices"][0]["arch"] == "mp_31"
    assert report["devices"][0]["vram_free_bytes"] is None
    assert report["devices"][0]["vram_total_bytes"] == 80 * 2**30


def test_optional_import_failure_keeps_json_clean(fake_torch, monkeypatch, capsys):
    from magi2_kit.doctor import probes

    def load(name):
        print("initializing extension")
        if name == "torch_musa":
            raise OSError("incompatible extension")
        return fake_torch

    del fake_torch.musa
    monkeypatch.setattr(probes, "_packages", lambda: {"torch_musa": {"found": True}})
    monkeypatch.setattr(probes, "import_module", load)
    report = json.loads(_run(capsys, "--json"))
    assert report["backend"] == "cuda"
    assert report["warnings"] == ["torch_musa: incompatible extension"]


def test_runtime_registered_without_import_spec(fake_torch, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch_musa", SimpleNamespace())
    report = json.loads(_run(capsys, "--json"))
    assert report["packages"]["torch_musa"]["found"]
    assert report["backend"] == "musa"
