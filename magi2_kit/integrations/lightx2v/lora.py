"""On-the-fly LoRA inspection and merging for MAGI-2 dense projections."""

from __future__ import annotations

import json
import math
import os
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def resolve_lora_path(path: str | Path) -> Path:
    """Resolve a .safetensors file or a directory containing a single .safetensors file."""
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"LoRA path not found: {target}")
    if target.is_dir():
        matches = sorted(p for p in target.iterdir() if p.is_file() and p.suffix == ".safetensors")
        if len(matches) != 1:
            raise ValueError(
                f"expected a single .safetensors file in LoRA directory {target}, found {len(matches)}"
            )
        return matches[0]
    if not target.is_file() or target.suffix != ".safetensors":
        raise ValueError(f"expected a .safetensors file or directory, got {target}")
    return target


def _read_safetensors_header(path: Path) -> tuple[dict[str, dict], dict[str, str]]:
    with path.open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(
                f"{path}: invalid safetensors header length {header_len} (file size {file_size})"
            )
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise ValueError(f"{path}: truncated safetensors header")
    header = json.loads(raw_hdr)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: invalid safetensors header")
    metadata = header.pop("__metadata__", {}) or {}
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: invalid safetensors __metadata__")
    return header, {str(k): str(v) for k, v in metadata.items()}


def _parse_lora_key(key: str) -> tuple[str, str]:
    for suffix, role in (
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A", "A"),
        (".lora_B", "B"),
    ):
        if key.endswith(suffix):
            prefix = key[: -len(suffix)]
            if not prefix:
                raise ValueError(f"empty LoRA module prefix in key {key!r}")
            return prefix, role
    raise ValueError(f"unsupported LoRA tensor key: {key!r}")


def _parse_finite_float(raw: str, name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid LoRA {name}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite LoRA {name}: {raw!r}")
    return value


@dataclass(frozen=True)
class LoraTarget:
    prefix: str
    base_key: str
    key_a: str
    key_b: str
    base_shape: tuple[int, int]
    rank: int
    is_3d: bool
    meta_scale: float
    scale: float


@dataclass(frozen=True)
class LoraSpec:
    path: Path
    lora_scale: float
    meta_scale: float | None
    effective_scale: float | None
    metadata: dict[str, str]
    targets: dict[str, LoraTarget]

    @classmethod
    def from_path(cls, path: str | Path, *, lora_scale: float = 1.0) -> LoraSpec:
        scale_mult = _parse_finite_float(lora_scale, "lora_scale")
        resolved = resolve_lora_path(path)
        header, metadata = _read_safetensors_header(resolved)

        pairs: dict[str, dict[str, tuple[str, str, tuple[int, ...]]]] = {}
        for key, info in header.items():
            prefix, role = _parse_lora_key(key)
            if ".moe_mlp." in prefix or prefix.endswith(".moe_mlp"):
                raise ValueError(f"LoRA targeting MoE expert/router layer is unsupported: {prefix}")
            dtype = info.get("dtype")
            if dtype not in _FLOAT_DTYPES:
                raise ValueError(f"unsupported LoRA tensor dtype {dtype!r} for {key}")
            shape = tuple(int(d) for d in info.get("shape", ()))
            entry = pairs.setdefault(prefix, {})
            if role in entry:
                raise ValueError(f"duplicate LoRA {role} tensor for {prefix}")
            entry[role] = (key, dtype, shape)

        if not pairs:
            raise ValueError(f"LoRA file contains no lora_A/lora_B pairs: {resolved}")

        has_explicit_scale = "scale" in metadata
        explicit_scale = (
            _parse_finite_float(metadata["scale"], "metadata scale") if has_explicit_scale else None
        )
        has_alpha = not has_explicit_scale and "lora_alpha" in metadata
        lora_alpha = (
            _parse_finite_float(metadata["lora_alpha"], "metadata lora_alpha") if has_alpha else None
        )

        targets: dict[str, LoraTarget] = {}
        meta_scales: set[float] = set()
        for prefix in sorted(pairs):
            entry = pairs[prefix]
            if "A" not in entry or "B" not in entry:
                missing_role = "B" if "A" in entry else "A"
                raise ValueError(f"incomplete LoRA pair for {prefix}: missing {missing_role}")
            key_a, _, shape_a = entry["A"]
            key_b, _, shape_b = entry["B"]
            if len(shape_a) != len(shape_b) or len(shape_a) not in (2, 3):
                raise ValueError(
                    f"unsupported LoRA tensor ranks for {prefix}: A={shape_a}, B={shape_b}"
                )
            if any(d <= 0 for d in shape_a) or any(d <= 0 for d in shape_b):
                raise ValueError(
                    f"non-positive LoRA tensor shape for {prefix}: A={shape_a}, B={shape_b}"
                )

            if len(shape_a) == 3:
                m_a, r_a, in_features = shape_a
                m_b, out_m, r_b = shape_b
                if m_a != m_b or r_a != r_b:
                    raise ValueError(
                        f"incompatible 3D LoRA shapes for {prefix}: A={shape_a}, B={shape_b}"
                    )
                rank = r_a
                base_shape = (m_a * out_m, in_features)
                is_3d = True
            else:
                r_a, in_features = shape_a
                out_features, r_b = shape_b
                if r_a != r_b:
                    raise ValueError(
                        f"incompatible 2D LoRA shapes for {prefix}: A={shape_a}, B={shape_b}"
                    )
                rank = r_a
                base_shape = (out_features, in_features)
                is_3d = False

            if has_explicit_scale:
                target_meta_scale = explicit_scale
            elif has_alpha:
                target_meta_scale = lora_alpha / rank
            else:
                target_meta_scale = 1.0
            meta_scales.add(target_meta_scale)

            base_key = prefix if prefix.endswith(".weight") else prefix + ".weight"
            if base_key in targets:
                raise ValueError(f"duplicate LoRA base weight target: {base_key}")
            targets[base_key] = LoraTarget(
                prefix=prefix,
                base_key=base_key,
                key_a=key_a,
                key_b=key_b,
                base_shape=base_shape,
                rank=rank,
                is_3d=is_3d,
                meta_scale=target_meta_scale,
                scale=target_meta_scale * scale_mult,
            )

        uniform_meta = next(iter(meta_scales)) if len(meta_scales) == 1 else None
        uniform_eff = None if uniform_meta is None else uniform_meta * scale_mult
        return cls(
            path=resolved,
            lora_scale=scale_mult,
            meta_scale=uniform_meta,
            effective_scale=uniform_eff,
            metadata=metadata,
            targets=targets,
        )

    def summary(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "file": self.path.name,
            "scale": self.lora_scale,
            "lora_scale": self.lora_scale,
            "meta_scale": self.meta_scale,
            "effective_scale": self.effective_scale,
            "targets": len(self.targets),
        }

    def public_summary(self) -> dict[str, object]:
        return {
            "file": self.path.name,
            "lora_scale": self.lora_scale,
            "meta_scale": self.meta_scale,
            "effective_scale": self.effective_scale,
            "targets": len(self.targets),
        }


class LoraAdapter:
    """Stream LoRA A/B pairs from disk and merge into BF16 or FP8-channel weights."""

    def __init__(self, path: str | Path, *, lora_scale: float = 1.0):
        self.spec = LoraSpec.from_path(path, lora_scale=lora_scale)
        self.applied_targets: set[str] = set()
        self._handle = None

    def reset(self) -> None:
        self.applied_targets.clear()

    def has_target(self, base_key: str) -> bool:
        return base_key in self.spec.targets

    def tracks_key(self, key: str) -> bool:
        if key in self.spec.targets:
            return True
        return key.endswith("_scale") and key.removesuffix("_scale") in self.spec.targets

    @contextmanager
    def session(self):
        from safetensors import safe_open

        if self._handle is not None:
            yield self
            return
        with safe_open(str(self.spec.path), framework="pt", device="cpu") as handle:
            self._handle = handle
            try:
                yield self
            finally:
                self._handle = None

    def _compute_delta(self, target: LoraTarget):
        import torch
        from safetensors import safe_open

        def load(handle):
            a = handle.get_tensor(target.key_a)
            b = handle.get_tensor(target.key_b)
            if target.is_3d:
                delta = torch.bmm(b.float(), a.float()).reshape(target.base_shape)
            else:
                delta = b.float() @ a.float()
            del a, b
            return delta

        if self._handle is not None:
            return load(self._handle)
        with safe_open(str(self.spec.path), framework="pt", device="cpu") as handle:
            return load(handle)

    def _get_target(self, base_key: str, weight) -> LoraTarget:
        if base_key not in self.spec.targets:
            raise KeyError(f"unknown LoRA target: {base_key}")
        target = self.spec.targets[base_key]
        if tuple(weight.shape) != target.base_shape:
            raise ValueError(
                f"LoRA shape mismatch for {base_key}: "
                f"base {tuple(weight.shape)} != lora {target.base_shape}"
            )
        return target

    def apply_to_bf16(self, base_key: str, weight):
        import torch

        target = self._get_target(base_key, weight)
        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"expected BF16/FP16/FP32 weight for {base_key}, got {weight.dtype}")
        delta = self._compute_delta(target)
        if weight.device.type != "cpu":
            delta = delta.to(weight.device)
        merged = torch.add(weight.float(), delta, alpha=target.scale).to(weight.dtype)
        del delta
        self.applied_targets.add(base_key)
        return merged

    def apply_to_fp8_channel(self, base_key: str, q_weight, weight_scale):
        import torch

        from ...quantize.formats import quantize_fp8_channel

        target = self._get_target(base_key, q_weight)
        if q_weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"expected float8_e4m3fn weight for {base_key}, got {q_weight.dtype}")
        out_features = target.base_shape[0]
        if weight_scale.ndim not in (1, 2) or weight_scale.shape[0] != out_features or (
            weight_scale.ndim == 2 and weight_scale.shape[1] != 1
        ):
            raise ValueError(
                f"incompatible FP8 channel scale shape for {base_key}: {tuple(weight_scale.shape)}"
            )
        delta = self._compute_delta(target)
        if q_weight.device.type != "cpu":
            delta = delta.to(q_weight.device)
        scale_2d = weight_scale.to(device=q_weight.device, dtype=torch.float32).reshape(out_features, 1)
        w_fp32 = q_weight.float().mul_(scale_2d)
        w_fp32.add_(delta, alpha=target.scale)
        del delta
        new_q, new_scale = quantize_fp8_channel(w_fp32)
        del w_fp32
        if weight_scale.ndim == 1:
            new_scale = new_scale.squeeze(-1)
        if new_scale.dtype != weight_scale.dtype:
            new_scale = new_scale.to(weight_scale.dtype)
        self.applied_targets.add(base_key)
        return new_q, new_scale

    def verify_all_applied(self) -> None:
        missing = sorted(set(self.spec.targets) - self.applied_targets)
        if missing:
            preview = ", ".join(missing[:5])
            suffix = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"LoRA merge incomplete: {len(missing)}/{len(self.spec.targets)} target(s) "
                f"not matched in checkpoint: {preview}{suffix}"
            )
