"""Indexed FP8 projections over an existing immutable FP4 checkpoint."""

import errno
import json
import os
from pathlib import Path
from uuid import uuid4

import torch

from ..checkpoint import manifest, reader, writer
from ..formats import BACKBONE, FP4
from .convert import INDEX, MANIFEST, _emit_tile, _Target, plan, resolve_device
from .policy import EXPERT, Policy


def _reuse(src, dst, digest):
    if dst.is_file() and not dst.is_symlink() and dst.samefile(src):
        return
    tmp = dst.with_name(f".magi2-{uuid4().hex}.tmp")
    try:
        try:
            os.link(src, tmp)
        except OSError as exc:
            if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK}:
                raise
            manifest.atomic_copy(src, tmp)
            if not manifest.valid_file(tmp, digest):
                raise ValueError(f"FP4 copy checksum mismatch: {src}")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def _validate_experts(specs):
    found = False
    for key, (dtype, shape) in specs.items():
        if not EXPERT.fullmatch(key):
            continue
        found = True
        if (
            dtype != torch.int8
            or len(shape) != 3
            or shape[-1] % 16
            or specs.get(key + "_scale") != (torch.uint8, (*shape[:-1], shape[-1] // 16))
            or specs.get(key + "_channel_scale") != (torch.float32, shape[:-1])
        ):
            raise ValueError(f"invalid FP4 expert or scales: {key}")
    if not found:
        raise ValueError("missing packed FP4 experts")


@torch.inference_mode()
def overlay(source, output=None, *, device="auto", verify=False, rotation=None, mse_opt=False):
    source = Path(source).resolve()
    dst = (Path(output).resolve() if output else source.parent) / BACKBONE
    if dst.is_symlink() or dst == source or source.is_relative_to(dst):
        raise ValueError("unsafe overlay output")
    device = resolve_device(device)
    # Linking changes inode ctime. Lock both variants, and track the source manifest instead.
    import fcntl
    from contextlib import ExitStack

    with ExitStack() as locks:
        fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY)
        locks.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        parent = manifest.verify_directory(source, full=verify)
        recipe = parent["recipe"]
        if recipe["policy"] != FP4 or recipe["format"] != "fp4_g32" or recipe["hot"] or recipe["layers"]:
            raise ValueError("expected a completed uniform FP4 G32 variant")
        if (rotation is not None and rotation != recipe["rotation"]) or (
            mse_opt and not recipe.get("mse_opt")
        ):
            raise ValueError("FP4 rotation and MSE must match the parent variant")
        p = Policy(
            BACKBONE,
            rotation=recipe["rotation"],
            mse_opt=recipe.get("mse_opt", False),
            heads=recipe["heads"],
            experts=recipe["experts"],
            ep=recipe["ep"],
        )
        identity = manifest.sha256(source / MANIFEST)
        weight_map = json.loads((source / INDEX).read_text())["weight_map"]
        layouts, links, changes, specs = {}, {}, {}, {}
        for i, name in enumerate(sorted(parent["shards"])):
            shard = source / name
            if shard.is_symlink() or not name.endswith(".safetensors"):
                raise ValueError("expected local safetensors shards")
            header = reader.header(shard)
            if any(weight_map.get(key) != name for key in header):
                raise ValueError("parent index and shard headers differ")
            specs.update(header)
            dense = {k: v for k, v in header.items() if p.kind(k, *v) == "fp8_channel"}
            keep = {k: v for k, v in header.items() if k not in dense}
            # Dense-only shards can be replaced entirely. For mixed shards keep the
            # original FP4 bytes linked and redirect just the projections in the index.
            if dense and not any(".mlp.moe_mlp.W_" in k for k in keep):
                dense, keep = header, {}
            if keep:
                layouts[shard] = (keep, {})
                links[shard] = parent["shards"][name]
            if dense:
                path = dst / f"backbone-{i:05d}.safetensors"
                if path.name in parent["shards"]:
                    raise ValueError("reserved overlay filename in parent")
                layouts[path] = plan(dense, p)
                changes[path] = shard
        if set(weight_map) != set(specs) or not changes:
            raise ValueError("missing backbone tensors or inconsistent parent index")
        _validate_experts(specs)
        keys = [k for layout, _ in layouts.values() for k in layout]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate overlay tensor")
        dst.mkdir(parents=True, exist_ok=True)
        locks.enter_context(manifest.exclusive_conversion(dst))
        meta = {"version": 1, **p.metadata()}
        state = {"recipe": meta, "parent_sha256": identity, "shards": {}}
        if (dst / MANIFEST).exists():
            state = json.loads((dst / MANIFEST).read_text())
            if state.get("parent_sha256") != identity or state["recipe"] != meta:
                raise ValueError("parent or recipe changed, use a fresh output root")
        elif any(dst.iterdir()):
            raise ValueError("refusing untracked overlay directory")
        target = _Target(dst, p, layouts, state)
        for shard, record in links.items():
            path = dst / shard.name
            old = state["shards"].get(path.name)
            if (
                old
                and not path.is_symlink()
                and path.is_file()
                and path.stat().st_size == record["size"]
                and (path.samefile(shard) or manifest.valid_file(path, record["sha256"]))
            ):
                continue
            target.begin()
            _reuse(shard, path, record["sha256"])
            state["shards"][path.name] = {
                "sha256": record["sha256"],
                "size": record["size"],
                "reused": True,
            }
            target.save()
        for path, shard in changes.items():
            old = state["shards"].get(path.name)
            if old and not path.is_symlink() and manifest.valid_file(path, old["sha256"]):
                continue
            target.begin()
            layout, kinds = layouts[path]
            with writer.ShardWriter(path, layout) as out:
                for key, start, t in reader.iter_tiles(shard, include=kinds):
                    _emit_tile([(target, out, kinds)], key, start, t, device)
                    del t
            state["shards"][path.name] = {
                "sha256": out.sha256,
                "size": path.stat().st_size,
                "source_sha256": parent["shards"][shard.name]["sha256"],
            }
            target.save()
        if manifest.sha256(source / MANIFEST) != identity:
            raise ValueError("parent changed during conversion")
        aux = {k: source / k for k in parent["aux"] if k not in (INDEX, "MODIFICATIONS.md")}
        target.finish(aux, {k: parent["aux"][k] for k in aux}, False)
    return dst
