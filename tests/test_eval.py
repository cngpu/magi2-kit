import argparse
import json
import math

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from magi2_kit import eval as evaluation
from magi2_kit.eval.metrics import (
    audio_metrics,
    router_top8_agreement,
    tensor_metrics,
    video_metrics,
)


def test_errors_use_teacher_norm_and_global_cosine():
    a = torch.tensor([[0, 3], [4, 0]], dtype=torch.bfloat16)
    b = torch.tensor([[0, 4], [2, -1]])
    result = tensor_metrics(a, b)
    assert result["rel_l2"] == pytest.approx(math.sqrt(6) / 5)
    assert result["cosine"] == pytest.approx(20 / (5 * math.sqrt(21)))
    assert result["max_abs_err"] == 2
    zero = torch.zeros_like(a)
    assert tensor_metrics(zero, zero)["cosine"] == 1
    assert tensor_metrics(zero, b)["rel_l2"] is None
    assert tensor_metrics(zero, b)["cosine"] == 0


def test_nonfinite_counts_are_separate_and_json_safe():
    result = tensor_metrics(
        torch.tensor([float("nan"), 3, 0]), torch.tensor([float("inf"), -float("inf"), float("nan")])
    )
    assert result["teacher"] == {"nan": 1, "inf": 0}
    assert result["candidate"] == {"nan": 1, "inf": 2}
    assert result["cosine"] is result["rel_l2"] is result["max_abs_err"] is None
    json.dumps(result, allow_nan=False)


def test_router_compares_sets_per_token_and_breaks_ties_by_index():
    teacher = torch.zeros(2, 10)
    other = torch.stack([torch.arange(10), torch.arange(10).flip(0)])
    assert router_top8_agreement(teacher, other) == pytest.approx((6 + 8) / 16)
    with pytest.raises(ValueError, match="8"):
        router_top8_agreement(teacher[:, :7], other[:, :7])


def test_video_against_explicit_local_population_moments():
    rng = np.random.default_rng(11)
    a = rng.uniform(size=(2, 3, 12, 13))
    b = a.copy()
    b[1, :, :6, :6] *= 0.5
    result = video_metrics(torch.from_numpy(a), torch.from_numpy(b))
    assert result["psnr_db"] == pytest.approx(-10 * np.log10(((a - b) ** 2).mean()))
    grid = np.arange(-5, 6) ** 2
    weights = np.exp(-np.add.outer(grid, grid) / (2 * 1.5**2))
    weights /= weights.sum()
    scores = []
    for x, y in zip(a.reshape(-1, 12, 13), b.reshape(-1, 12, 13)):
        for i in range(2):
            for j in range(3):
                u, v = [z[i : i + 11, j : j + 11] for z in (x, y)]
                mu, mv = [(z * weights).sum() for z in (u, v)]
                du, dv = u - mu, v - mv
                luminance = (2 * mu * mv + 0.01**2) / (mu**2 + mv**2 + 0.01**2)
                contrast = (2 * (du * dv * weights).sum() + 0.03**2) / (
                    ((du**2 + dv**2) * weights).sum() + 0.03**2
                )
                scores.append(luminance * contrast)
    assert result["ssim"] == pytest.approx(np.mean(scores), abs=1e-10)


def test_audio_against_numpy_mel_power():
    rate = 16000
    wave = np.sin(2 * np.pi * 440 * np.arange(1200) / rate)
    x = torch.from_numpy(wave)
    result = audio_metrics(x, x / 2, sample_rate=rate)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 256), 512)[::160]
    window = np.pad(np.hanning(401)[:-1], 56)
    power = abs(np.fft.rfft(frames * window)) ** 2
    edges = 700 * (np.geomspace(1, 1 + 8000 / 700, 82) - 1)
    hz = np.fft.rfftfreq(512, 1 / rate)
    bands = [
        np.interp(hz, [left, center, right], [0, 1, 0])
        for left, center, right in zip(edges, edges[1:], edges[2:])
    ]
    assert result["mel_l1"] == pytest.approx(0.75 * np.mean(power @ np.array(bands).T))
    assert result["mel_cosine"] == pytest.approx(1)
    assert result["snr_db"] == pytest.approx(20 * math.log10(2))


def compare_cli(tmp_path, capsys, teacher, candidate, *options):
    left, right = tmp_path / "teacher.safetensors", tmp_path / "candidate.npz"
    save_file(teacher, left)
    np.savez(right, **{k: v.numpy() for k, v in candidate.items()})
    parser = argparse.ArgumentParser()
    evaluation.add_arguments(parser)
    args = parser.parse_args(
        [
            "compare",
            "--teacher",
            str(left),
            "--candidate",
            str(right),
            *options,
        ]
    )
    assert evaluation.run(args) == 0
    report = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    assert report["schema"] == "magi2-kit.eval.v1"
    return report


def test_compare_three_levels(tmp_path, capsys):
    teacher = {
        "operator.proj.output": torch.tensor([3.0, 4.0]),
        "operator.gate.router_logits": torch.arange(10.0),
        "layer.blocks.2.input": torch.tensor([[2.0]]),
        "layer.blocks.2.output": torch.tensor([1.0, 1.0]),
        "layer.blocks.2.router_logits": torch.arange(10.0).unsqueeze(0).clone(),
        "noise": torch.tensor([2.0, 3.0]),
        "latent.2": torch.tensor([1.0, 0.0]),
        "latent.10": torch.tensor([0.0, 1.0]),
        "video": torch.zeros(1, 1, 5, 5, dtype=torch.uint8),
        "audio": torch.ones(2, 100),
    }
    candidate = {
        **teacher,
        "operator.proj.output": torch.tensor([3.0, 0.0]),
        "layer.blocks.2.router_logits": teacher["layer.blocks.2.router_logits"].flip(1),
        "latent.10": torch.tensor([1.0, 0.0]),
        "video": torch.full_like(teacher["video"], 255),
    }
    report = compare_cli(
        tmp_path,
        capsys,
        teacher,
        candidate,
        "--video-range",
        "255",
        "--sample-rate",
        "48000",
        "--output",
        str(tmp_path / "report.json"),
    )
    assert report == json.loads((tmp_path / "report.json").read_text())
    assert report["operator"]["proj"]["output"]["rel_l2"] == pytest.approx(0.8)
    assert report["operator"]["gate"]["router_logits"]["top8_agreement"] == 1
    block = report["layer"]["blocks.2"]
    assert block["input_equal"] and block["output"]["cosine"] == pytest.approx(1)
    assert block["router_logits"]["top8_agreement"] == 0.75
    e2e = report["end_to_end"]
    assert e2e["noise_equal"] is True
    assert list(e2e["latents"]) == ["2", "10"]
    assert e2e["latents"]["10"]["cosine"] == 0
    assert e2e["video"]["psnr_db"] == 0
    assert e2e["audio"]["snr_db"] == "+inf"
    assert e2e["audio"]["sample_rate"] == 48000


@pytest.mark.parametrize("key", ["layer.block.input", "noise"])
def test_comparison_requires_exact_common_inputs(tmp_path, capsys, key):
    teacher = {
        key: torch.ones(3),
        "layer.block.output" if key.startswith("layer") else "latent.0": torch.zeros(2),
    }
    with pytest.raises(ValueError, match=key):
        compare_cli(tmp_path, capsys, teacher, {**teacher, key: torch.zeros(3)})


@pytest.mark.parametrize(
    ("left", "right", "message"),
    [
        ({}, {}, "empty"),
        ({"typo": 1}, {"typo": 1}, "typo"),
        ({"operator.a.output": 1}, {"operator.b.output": 1}, "operator.a.output"),
        ({"operator.a.output": 1}, {"operator.a.output": [1]}, "shape"),
        ({"layer.a.output": 1}, {"layer.a.output": 1}, "input"),
        ({"latent.1": 1}, {"latent.1": 1}, "noise"),
        ({"noise": 1}, {"noise": 1}, "no output"),
    ],
)
def test_reject_incomparable_fixtures(tmp_path, capsys, left, right, message):
    with pytest.raises(ValueError, match=message):
        compare_cli(
            tmp_path, capsys, *({k: torch.tensor(v) for k, v in d.items()} for d in (left, right))
        )


def test_operator_only_with_invalid_numbers_still_serializes(tmp_path, capsys):
    teacher = {"operator.q.output": torch.ones(1)}
    candidate = {"operator.q.output": torch.tensor([math.nan])}
    result = compare_cli(tmp_path, capsys, teacher, candidate)
    assert result["operator"]["q"]["output"]["candidate"]["nan"] == 1
    assert result["layer"] == result["end_to_end"] == {}


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch has no float8")
def test_fp8_layer_input_and_router_logits(tmp_path, capsys):
    path = tmp_path / "fp8.safetensors"
    save_file(
        {
            "layer.gate.input": torch.ones(4).to(torch.float8_e4m3fn),
            "layer.gate.router_logits": torch.arange(12).to(torch.float8_e4m3fn),
        },
        path,
    )
    parser = argparse.ArgumentParser()
    evaluation.add_arguments(parser)
    args = parser.parse_args(["compare", "--teacher", str(path), "--candidate", str(path)])
    assert evaluation.run(args) == 0
    gate = json.loads(capsys.readouterr().out)["layer"]["gate"]
    assert gate["input_equal"] and gate["router_logits"]["top8_agreement"] == 1


def test_identical_video_and_silence_with_different_audio():
    frames = torch.linspace(0, 1, 9).reshape(1, 1, 3, 3)
    assert video_metrics(frames, frames) == {"ssim": 1, "psnr_db": "+inf"}
    silent = torch.zeros(20)
    assert audio_metrics(silent, silent, 16000)["snr_db"] is None
    assert audio_metrics(silent, silent + 1, 16000)["snr_db"] == "-inf"


@pytest.mark.parametrize("value,code", [(1.0, 0), (1.25, 1), (math.nan, 1)])
def test_layer_threshold_and_mse(tmp_path, capsys, value, code):
    from magi2_kit.cli import main

    src = tmp_path / "a.safetensors"
    dst = tmp_path / "b.safetensors"
    for path, v in [(src, 1.0), (dst, value)]:
        save_file(
            {
                "layer.2.input": torch.ones(1),
                "layer.2.output": torch.tensor([v]),
                "layer.2.router_logits": torch.arange(10.0),
            },
            path,
        )
    assert (
        main(
            [
                "eval",
                "compare",
                "--teacher",
                str(src),
                "--candidate",
                str(dst),
                "--max-layer-rel-l2",
                "0.1",
                "--min-top8-agreement",
                "1",
            ]
        )
        == code
    )
    report = json.loads(capsys.readouterr().out)
    assert report["gates"]["passed"] is (code == 0)
    assert report["layer"]["2"]["output"]["mse"] == ((value - 1) ** 2 if math.isfinite(value) else None)
