"""Atomic checkpoint metadata, exclusive conversion and verification."""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def sha256(path: Path) -> str:
    """Return the lowercase SHA-256 of a file in bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def valid_file(path: Path, digest: str) -> bool:
    """Check that an existing regular file still matches its recorded digest."""
    try:
        return Path(path).is_file() and sha256(path) == digest
    except OSError:
        return False


@contextmanager
def exclusive_conversion(directory):
    import fcntl

    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for tmp in directory.glob(".magi2-*.tmp"):
            tmp.unlink()
        yield
    finally:
        os.close(fd)


@contextmanager
def _atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile("wb", dir=path.parent, prefix=".magi2-", suffix=".tmp", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_text(path, text):
    with _atomic(path) as f:
        f.write(text.encode("utf-8"))


def atomic_json(path: Path, data: object) -> None:
    """Replace a JSON file only after its full contents are on disk."""
    atomic_text(
        path, json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def atomic_copy(src, dst):
    with _atomic(dst) as f, src.open("rb") as stream:
        shutil.copyfileobj(stream, f)


def verify_directory(directory, *, full=False, expected=None):
    """Check all aux digests and payload sizes once in the launcher, before torchrun."""
    directory = Path(directory)
    state = json.loads((directory / "manifest.json").read_text())
    if not state["complete"] or not state.get("shards"):
        raise ValueError(f"incomplete checkpoint: {directory}")
    if expected:
        ref = json.loads(Path(expected).read_text())
        if (
            ref["recipe"] != state["recipe"]
            or ref["aux"] != state["aux"]
            or {k: v["sha256"] for k, v in ref["shards"].items()}
            != {k: v["sha256"] for k, v in state["shards"].items()}
        ):
            raise ValueError("checkpoint differs from exported bundle manifest")
    index = "model.safetensors.index.json"
    if index not in state["aux"]:
        raise ValueError("missing weight index digest")
    for name, digest in state["aux"].items():
        if Path(name).name != name or not valid_file(directory / name, digest):
            raise ValueError(f"auxiliary sha256 mismatch: {name}")
    files = set(json.loads((directory / index).read_text())["weight_map"].values())
    if files != set(state["shards"]):
        raise ValueError("index and manifest shards differ")
    for name, record in state["shards"].items():
        path = directory / name
        if Path(name).name != name or not path.is_file() or path.stat().st_size != record["size"]:
            raise ValueError(f"missing shard or size mismatch: {name}")
        if full and not valid_file(path, record["sha256"]):
            raise ValueError(f"sha256 mismatch: {name}")
    return state
