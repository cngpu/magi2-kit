"""Read fixture pairs one tensor at a time and emit a common benchmark schema."""

import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from safetensors import SafetensorError, safe_open

from .metrics import (
    audio_metrics,
    check_pair,
    promote_fp8,
    router_top8_agreement,
    tensor_metrics,
    video_metrics,
)


@contextmanager
def _fixture(path):
    path = Path(path)
    if path.suffix == ".safetensors":
        try:
            with safe_open(path, framework="pt", device="cpu") as f:
                yield set(f.keys()), f.get_tensor
        except SafetensorError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            if len(set(f.files)) != len(f.files):
                raise ValueError(f"duplicate keys in {path}")
            yield set(f.files), lambda key: torch.from_numpy(f[key])
    else:
        raise ValueError(f"expected .npz or .safetensors: {path}")


def _group(keys):
    groups = {"operator": {}, "layer": {}}
    steps = []
    for key in sorted(keys):
        if m := re.fullmatch(r"(operator|layer)\.(.+)\.(input|output|router_logits)", key):
            level, name, kind = m.groups()
            groups[level].setdefault(name, {})[kind] = key
        elif m := re.fullmatch(r"latent\.(0|[1-9][0-9]*)", key):
            steps.append(int(m[1]))
        elif key not in {"noise", "video", "audio"}:
            raise ValueError(f"unknown fixture key: {key}")
    for level, entries in groups.items():
        for name, fields in entries.items():
            if level == "layer" and "input" not in fields:
                raise ValueError(f"missing teacher-forced input: layer.{name}.input")
            if fields.keys() == {"input"}:
                raise ValueError(f"{level}.{name} has no output or router logits")
    if steps or keys & {"video", "audio"}:
        if "noise" not in keys:
            raise ValueError("end-to-end comparison requires fixed noise")
    elif "noise" in keys:
        raise ValueError("noise has no output to compare")
    return groups, sorted(steps)


def _compare_tensor(key, a, b, sample_rate, video_range):
    try:
        check_pair(a, b)
        if key == "noise" or key.endswith(".input"):
            if a.dtype != b.dtype:
                raise ValueError("input dtype mismatch")
            a, b = promote_fp8(a), promote_fp8(b)
            if not torch.equal(a, b) or not torch.isfinite(a).all():
                raise ValueError("expected identical, finite inputs of the same dtype")
            return True
        if key == "video":
            return {"data_range": video_range, **video_metrics(a, b, video_range)}
        if key == "audio":
            return {"sample_rate": sample_rate, **audio_metrics(a, b, sample_rate)}
        result = tensor_metrics(a, b)
        if key.endswith(".router_logits"):
            result["top8_agreement"] = router_top8_agreement(a, b)
        return result
    except ValueError as exc:
        raise ValueError(f"{key}: {exc}") from exc


def compare_files(teacher, candidate, *, sample_rate=44100, video_range=1.0):
    """Return a JSON-serializable benchmark for matching fixtures."""
    with _fixture(teacher) as (left, read_a), _fixture(candidate) as (right, read_b):
        if left != right:
            raise ValueError(f"fixture keys differ: {sorted(left ^ right)}")
        if not left:
            raise ValueError("empty fixture")
        groups, steps = _group(left)

        def compare(key):
            return _compare_tensor(key, read_a(key), read_b(key), sample_rate, video_range)

        for entries in groups.values():
            for fields in entries.values():
                if "input" in fields:
                    fields["input_equal"] = compare(fields.pop("input"))
                for field in ("output", "router_logits"):
                    if field in fields:
                        fields[field] = compare(fields[field])
        end_to_end = {}
        if "noise" in left:
            end_to_end["noise_equal"] = compare("noise")
            end_to_end["latents"] = {str(i): compare(f"latent.{i}") for i in steps}
            for key in ("video", "audio"):
                if key in left:
                    end_to_end[key] = compare(key)
        return {
            "schema": "magi2-kit.eval.v1",
            "teacher": str(teacher),
            "candidate": str(candidate),
            **groups,
            "end_to_end": end_to_end,
        }
