"""Single source traversal with independent shard completion records per policy."""

import hashlib
import importlib
import json
import math
import re
from bisect import bisect_left
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from ..checkpoint import manifest, reader, writer
from ..formats import BACKBONE
from .formats import quantize_fp4, quantize_tensor
from .hadamard import fwht
from .policy import EXPERT, FULL, QWEN, Policy

INDEX = "model.safetensors.index.json"
MANIFEST = "manifest.json"


def shard_paths(src):
    index = src / INDEX
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = sorted(p.name for p in src.glob("model*.safetensors"))
    if not names or any(
        Path(n).name != n or not n.endswith(".safetensors") or not (src / n).is_file() for n in names
    ):
        raise ValueError(f"missing or invalid source shards in {src}")
    numbered = [
        m.groups() for name in names if (m := re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", name))
    ]
    if numbered:
        totals = {int(n) for _, n in numbered}
        ids = sorted(int(i) for i, _ in numbered)
        if totals != {len(names)} or ids != list(range(1, len(names) + 1)):
            raise ValueError(f"incomplete numbered checkpoint in {src}")
    return [src / name for name in names]


def plan(specs, policy):
    target = {}
    kinds = {}
    for name, (dtype, shape) in specs.items():
        if dtype == torch.float8_e4m3fn or (
            name.endswith("_scale") and name.removesuffix("_scale") in specs
        ):
            raise ValueError("expected unquantized source")
        kind = policy.kind(name, dtype, shape)
        kinds[name] = kind
        if kind == "copy":
            target[name] = (dtype, shape)
            continue
        if kind == "mixed":
            count = len(policy.hot[int(EXPERT.fullmatch(name)[1])])
            target[name + "_fp8"] = (torch.float8_e4m3fn, (count, *shape[1:]))
            target[name + "_fp8_scale"] = (torch.float32, (count, shape[1], 1))
            shape = (shape[0] - count, *shape[1:])
        k = shape[-1]
        if kind == "fp4_g32":
            if k % 32 or (policy.rotation and k % policy.rotation):
                raise ValueError("incompatible FP4 group/rotation width")
            target[name] = (torch.int8, (*shape[:-1], k // 2))
            target[name + "_scale"] = (torch.uint8, (*shape[:-1], k // 32))
            target[name + "_channel_scale"] = (torch.float32, shape[:-1])
        elif kind == "fp8_channel":
            target[name] = (torch.float8_e4m3fn, shape)
            target[name + "_scale"] = (torch.float32, (*shape[:-1], 1))
        elif kind == "fp8_block128":
            if shape[-2] % 128 or k % 128:
                raise ValueError("block128 needs aligned N,K")
            target[name] = (torch.float8_e4m3fn, shape)
            target[name + "_scale"] = (torch.float32, (*shape[:-2], shape[-2] // 128, k // 128))
        else:
            if k % 128 or (policy.rotation and k % policy.rotation):
                raise ValueError("incompatible INT4 group/rotation width")
            target[name] = (torch.uint8, (*shape[:-1], k // 2))
            target[name + "_scale"] = (torch.float16, (*shape[:-1], k // 128))
    return target, kinds


def resolve_device(name):
    if name not in ("auto", "cpu", "musa", "cuda"):
        raise ValueError("expected auto, cpu, musa or cuda")
    for backend in ("musa", "cuda"):
        if name not in ("auto", backend):
            continue
        if backend == "musa" and not hasattr(torch, "musa"):
            try:
                importlib.import_module("torch_musa")
            except (ImportError, OSError, RuntimeError):
                if name == "musa":
                    raise RuntimeError("torch_musa is unavailable") from None
        runtime = getattr(torch, backend, None)
        if runtime is not None and runtime.is_available():
            return torch.device(backend, 0)
        if name == backend:
            raise RuntimeError(f"{name} is unavailable")
    return torch.device("cpu")


def emit(out, name, start, x, kind, policy):
    if kind == "copy":
        out.write(name, start, x)
        return
    if kind == "mixed":
        hot = policy.hot[int(EXPERT.fullmatch(name)[1])]
        before = bisect_left(hot, start)
        indices = hot[before : bisect_left(hot, start + len(x))]
        if indices:
            mask = torch.zeros(len(x), dtype=torch.bool)
            mask[[i - start for i in indices]] = True
            emit(out, name + "_fp8", before, x[mask], "fp8_channel", policy)
            if len(indices) == len(x):
                return
            x = x[~mask]
        start -= before
        kind = "int4_g128"
    if policy.rotation and kind in ("int4_g128", "fp4_g32"):
        x = fwht(x.float(), policy.rotation)
    if kind == "fp4_g32":
        q, s, c = quantize_fp4(x, mse_opt=policy.mse_opt)
        out.write(name + "_channel_scale", start, c.cpu())
    else:
        q, s = quantize_tensor(x, kind, mse_opt=policy.mse_opt)
    out.write(name, start, q.cpu())
    out.write(name + "_scale", start, s.cpu())


def _aux_files(src, qwen):
    files = {}
    for f in sorted(src.iterdir()):
        if f.name in (INDEX, MANIFEST) or not f.is_file():
            continue
        if f.name in (
            "audio_latent_stats.safetensors",
            "LICENSE",
            "NOTICE",
            "LICENSE.txt",
            "NOTICE.txt",
        ) or f.suffix in (".json", ".txt", ".model", ".jinja"):
            files[f.name] = f
    if not qwen:
        if src.name == "base":
            for name in ("LICENSE", "NOTICE", "audio_latent_stats.safetensors"):
                candidate = src.parent / name
                if candidate.is_file():
                    files.setdefault(name, candidate)
        for name in ("LICENSE", "NOTICE"):
            files.setdefault(name, Path(__file__).resolve().parents[1] / "licenses" / "MAGI-2" / name)
    return files


def _fingerprint(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]


def _digest_header(path):
    with path.open("rb") as f:
        length = f.read(8)
        digest = hashlib.sha256(length)
        digest.update(f.read(int.from_bytes(length, "little")))
        return digest


@dataclass
class _Target:
    path: Path
    policy: Policy
    layouts: dict
    state: dict

    def save(self):
        manifest.atomic_json(self.path / MANIFEST, self.state)

    def begin(self):
        if self.state.get("complete") is not False:
            self.state["complete"] = False
            self.save()

    def finish(self, aux, hashes, qwen):
        state = self.state
        files = state.get("aux", {})
        if (
            state.get("complete")
            and all(files.get(k) == v for k, v in hashes.items())
            and all(manifest.valid_file(self.path / name, digest) for name, digest in files.items())
        ):
            return
        self.begin()
        index = {}
        size = 0
        for path, (layout, _) in self.layouts.items():
            index.update(dict.fromkeys(layout, path.name))
            size += sum(d.itemsize * math.prod(shape) for d, shape in layout.values())
        metadata = {"total_size": size}
        if self.policy.name in (FULL, QWEN, BACKBONE):
            metadata["quant_scheme"] = "fp8-triton"
        else:
            metadata["magi2_kit"] = self.policy.name
        for name, f in aux.items():
            manifest.atomic_copy(f, self.path / name)
            if manifest.sha256(self.path / name) != hashes[name]:
                raise ValueError(f"source changed while copying {name}")
        base = "Qwen3.5-27B" if qwen else "MAGI-2"
        change = (
            "Dense projections were quantized. Other tensors are reused from the parent FP4 variant. "
            if state.get("parent_sha256")
            else "All model shards and the weight index were regenerated. "
        )
        notice = (
            f"# Modified {base} checkpoint\n\nBased on {base}. Converted by magi2-kit with {self.policy.name}. "
            f"{change}See manifest.json for details. "
            "Original license and restrictions apply.\n\n## Modified files\n\n"
            + "".join(
                f"- `{name}`\n"
                for name in [INDEX, *sorted(state["shards"])]
                if not state["shards"].get(name, {}).get("reused")
            )
        )
        manifest.atomic_text(self.path / "MODIFICATIONS.md", notice)
        manifest.atomic_json(self.path / INDEX, {"metadata": metadata, "weight_map": index})
        state["aux"] = hashes.copy()
        for name in (INDEX, "MODIFICATIONS.md"):
            state["aux"][name] = manifest.sha256(self.path / name)
        state["complete"] = True
        self.save()


def _prepare(output, p, source, src, headers, locks):
    dst = output / p.name
    if dst.resolve() in (source, src) or dst.is_symlink():
        raise ValueError("unsafe output path")
    layouts = {shard: plan(specs, p) for shard, specs in headers.items()}
    if not any(kind != "copy" for _, kinds in layouts.values() for kind in kinds.values()):
        raise ValueError("no eligible weights, check source and policy")
    keys = [k for layout, _ in layouts.values() for k in layout]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate output tensor across shards")
    dst.mkdir(parents=True, exist_ok=True)
    locks.enter_context(manifest.exclusive_conversion(dst))
    prior = dst / MANIFEST
    meta = {"version": 1, **p.metadata()}
    if prior.exists():
        state = json.loads(prior.read_text())
        if state.get("parent_sha256"):
            raise ValueError("incremental output already exists, choose a fresh output root")
        if state["recipe"] != meta:
            raise ValueError(f"recipe changed, choose a fresh output root: {dst}")
        if not state["shards"].keys() <= {s.name for s in headers}:
            raise ValueError("source shard list changed, choose a fresh output root")
    else:
        if any(dst.iterdir()):
            raise ValueError(f"refusing untracked output directory: {dst}")
        state = {"recipe": meta, "shards": {}}
    return _Target(dst, p, layouts, state)


def _emit_tile(writers, name, start, x, device):
    transforms = []
    for t, out, kinds in writers:
        if kinds[name] == "copy":
            out.write(name, start, x)
        else:
            transforms.append((out, kinds[name], t.policy))
    if not transforms:
        return
    # Share one H2D transfer among policies. Bound temporary FP32 work independently
    # of the 32/64-expert disk read size and the number of output policies.
    budget = (4 if device.type == "cpu" else 8) * 1024**2
    rows = max(1, budget // math.prod(x.shape[1:]))
    for offset in range(0, len(x), rows):
        work = x[offset : offset + rows].to(device)
        for out, kind, policy in transforms:
            emit(out, name, start + offset, work, kind, policy)
        del work


def _convert_shard(shard, targets, fingerprint, tile_experts, device):
    if _fingerprint(shard) != fingerprint:
        raise ValueError(f"source changed before converting {shard}")
    active = []
    moved = []
    for target in targets:
        old = target.state["shards"].get(shard.name)
        path = target.path / shard.name
        if (
            not old
            or not path.is_file()
            or path.stat().st_size != old["size"]
            or not manifest.valid_file(path, old["sha256"])
        ):
            active.append(target)
        elif old["source_stat"] != fingerprint:
            moved.append((target, old))

    if active:
        digest = _digest_header(shard)
        writers = []
        with ExitStack() as stack:
            for t in active:
                t.begin()
                layout, kinds = t.layouts[shard]
                out = stack.enter_context(writer.ShardWriter(t.path / shard.name, layout))
                writers.append((t, out, kinds))
            for name, start, x in reader.iter_tiles(shard, tile_experts):
                digest.update(memoryview(x.reshape(-1).view(torch.uint8).numpy()))
                _emit_tile(writers, name, start, x, device)
                del x
            if _fingerprint(shard) != fingerprint:
                raise ValueError(f"source changed while converting {shard}")
        source_sha = digest.hexdigest()
        for t, out, _ in writers:
            t.state["shards"][shard.name] = {
                "sha256": out.sha256,
                "source_sha256": source_sha,
                "source_stat": fingerprint,
                "size": (t.path / shard.name).stat().st_size,
            }
            t.save()
    elif moved:
        source_sha = manifest.sha256(shard)
    else:
        return

    # Reuse the streaming digest for copied source trees, even when adding a new policy.
    for t, old in moved:
        if old["source_sha256"] != source_sha:
            raise ValueError(f"source contents changed: {shard}. Use a fresh output root")
        old["source_stat"] = fingerprint
        t.save()


@torch.inference_mode()
def convert(source, output, policies, *, tile_experts=32, device="cpu"):
    device = resolve_device(device)
    source, output = Path(source).resolve(), Path(output).resolve()
    if not policies or len({p.name for p in policies}) != len(policies):
        raise ValueError("specify unique policies")
    qwen = policies[0].name == QWEN
    if qwen and len(policies) != 1 or not qwen and any(p.name == QWEN for p in policies):
        raise ValueError("convert Qwen separately")
    src = source / ("text_encoder" if qwen else "base")
    if not src.is_dir():
        src = source
    shards = shard_paths(src)
    snapshots = {path: _fingerprint(path) for path in shards}
    headers = {path: reader.header(path) for path in shards}
    source_map = {key: path.name for path, specs in headers.items() for key in specs}
    if len(source_map) != sum(map(len, headers.values())):
        raise ValueError("duplicate source tensor across shards")
    if (src / INDEX).exists() and json.loads((src / INDEX).read_text())["weight_map"] != source_map:
        raise ValueError("source index does not match shard headers")
    aux = _aux_files(src, qwen)
    hashes = {name: manifest.sha256(path) for name, path in aux.items()}
    with ExitStack() as locks:
        targets = [_prepare(output, p, source, src, headers, locks) for p in policies]
        for shard in shards:
            _convert_shard(shard, targets, snapshots[shard], tile_experts, device)
        if any(_fingerprint(path) != snapshot for path, snapshot in snapshots.items()):
            raise ValueError("source changed before completion")
        for t in targets:
            t.finish(aux, hashes, qwen)
        return [t.path for t in targets]
