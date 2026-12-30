import hashlib
import itertools
import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from magi2_kit.checkpoint import manifest, reader, writer

MiB = 1024**2


def test_reads_in_offset_order_with_scalars_vectors_and_partial_tiles(tmp_path):
    tensors = {
        "a": torch.arange(15, dtype=torch.bfloat16).reshape(5, 3),
        "b": torch.arange(5, dtype=torch.uint8),
        "y": torch.arange(12, dtype=torch.float32).reshape(3, 2, 2),
        "z": torch.tensor(87, dtype=torch.int64),
    }
    path = tmp_path / "reference.safetensors"
    save_file(tensors, path, metadata={"source": "test"})
    assert reader.header(path) == {k: (v.dtype, tuple(v.shape)) for k, v in tensors.items()}

    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        raw = json.loads(f.read(size))
    del raw["__metadata__"]
    order = sorted(raw, key=lambda k: raw[k]["data_offsets"][0])
    assert order != sorted(tensors)
    tiles = list(reader.iter_tiles(path, tile_experts=2))
    assert [(k, start) for k, start, _ in tiles] == [
        (k, start) for k in order for start in range(0, len(tensors[k]) if tensors[k].ndim else 1, 2)
    ]
    for name, start, tile in tiles:
        ref = tensors[name]
        expected = ref[start : start + 2] if ref.ndim else ref
        torch.testing.assert_close(tile, expected, rtol=0, atol=0)


def sparse_shard(path, shape):
    size = 2
    for dim in shape:
        size *= dim
    header = json.dumps(
        {"experts": {"dtype": "BF16", "shape": shape, "data_offsets": [0, size]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.truncate(f.tell() + size)
    return 8 + len(header)


def test_large_shard_reads_only_the_requested_tiles(tmp_path):
    path = tmp_path / "sparse.safetensors"
    shape = (3072, 2048, 2048)
    offset = sparse_shard(path, shape)
    assert path.stat().st_size == offset + 24 * 1024**3
    with path.open("r+b") as f:
        f.seek(offset + 128 * MiB)
        f.write(b"\x80\x3f")  # BF16 1.0

    def rss_kib():
        return int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0])

    linux = Path("/proc/self/status").exists() and Path("/proc/self/io").exists()
    if linux:
        baseline = rss_kib()
        io = Path("/proc/self/io")
        before = int(io.read_text().splitlines()[0].split()[1])
    assert reader.header(path) == {"experts": (torch.bfloat16, shape)}
    if linux:
        assert int(io.read_text().splitlines()[0].split()[1]) - before < MiB
        assert rss_kib() - baseline < 16 * 1024
    starts = []
    for i, (name, start, tile) in enumerate(itertools.islice(reader.iter_tiles(path), 4)):
        starts.append(start)
        assert (name, start, tile.shape) == ("experts", i * 16, (16, 2048, 2048))
        assert tile.nbytes == 128 * MiB
        assert tile[0, 0, 0].item() == float(i == 1)
        # Touch every page. Leaving a single mmap open would accumulate 512 MiB.
        tile.view(torch.uint8).numpy().reshape(-1)[::4096].sum()
        if linux:
            assert rss_kib() - baseline < 200 * 1024
        del tile
    assert starts == [0, 16, 32, 48]


def test_tile_limits(tmp_path):
    path = tmp_path / "ref.safetensors"
    save_file({"x": torch.zeros(65, 2, 3)}, path)
    for size, lengths in [(32, [32, 32, 1]), (64, [64, 1]), (128, [64, 1])]:
        assert [len(t) for _, _, t in reader.iter_tiles(path, size)] == lengths
    with pytest.raises(ValueError):
        next(reader.iter_tiles(path, 0))
    for shape in ((64 * MiB + 1,), (4097, 16384)):
        sparse_shard(path, shape)
        assert [tile.nbytes for _, _, tile in reader.iter_tiles(path)] == [
            128 * MiB,
            2 if len(shape) == 1 else 32768,
        ]
    sparse_shard(path, (1, 64 * MiB + 1))
    with pytest.raises(ValueError, match="128 MiB"):
        next(reader.iter_tiles(path))


def test_dense_tiles_and_fp8_header(tmp_path):
    path = tmp_path / "dense.safetensors"
    tensors = {
        "q": torch.zeros(8193, 5, dtype=torch.float8_e4m3fn),
        "scale": torch.ones(8193),
    }
    save_file(tensors, path)
    assert reader.header(path)["q"] == (torch.float8_e4m3fn, (8193, 5))
    assert [(k, start, len(t)) for k, start, t in reader.iter_tiles(path)] == [
        ("scale", 0, 8193),
        ("q", 0, 8192),
        ("q", 8192, 1),
    ]


def test_writer_interleaving_and_atomic_publish(tmp_path):
    path = tmp_path / "result.safetensors"
    path.write_bytes(b"old")
    values = {
        "q": torch.arange(15).reshape(5, 3).to(torch.float8_e4m3fn),
        "scale": torch.arange(10, dtype=torch.float32).view(2, 5).T,
        "b": torch.arange(5, dtype=torch.bfloat16),
        "scalar": torch.tensor(-3, dtype=torch.int32),
    }
    specs = {k: (v.dtype, tuple(v.shape)) for k, v in values.items()}
    with writer.ShardWriter(path, specs) as out:
        for start in (0, 3):
            for k in ("scale", "q", "b"):
                out.write(k, start, values[k][start : start + 3])
        out.write("scalar", 0, values["scalar"])
        assert path.read_bytes() == b"old"
    assert out.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert list(tmp_path.iterdir()) == [path]
    result = load_file(path)
    assert result.keys() == values.keys()
    for k, actual in result.items():
        assert actual.dtype == values[k].dtype
        assert actual.shape == values[k].shape
        assert torch.equal(
            actual.reshape(-1).view(torch.uint8), values[k].contiguous().reshape(-1).view(torch.uint8)
        )


@pytest.mark.parametrize(
    "start,tile",
    [
        (-1, torch.zeros(1, 2)),  # negative offset
        (0, torch.zeros(1, 2)),  # overlap
        (2, torch.zeros(1, 2)),  # gap
        (1, torch.zeros(3, 2)),  # overflow
        (1, torch.zeros(1, 3)),  # wrong trailing dimensions
        (1, torch.zeros(1, 2, dtype=torch.int8)),
        (1, torch.zeros(2)),
    ],
)
def test_writer_rejects_invalid_writes_without_publishing(tmp_path, start, tile):
    path = tmp_path / "existing.safetensors"
    path.write_bytes(b"old")
    with pytest.raises(ValueError):
        with writer.ShardWriter(path, {"x": (torch.float32, (3, 2))}) as out:
            out.write("x", 0, torch.zeros(1, 2))
            out.write("x", start, tile)
            pytest.fail("write must reject the bad tile before close")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"
    assert out.sha256 is None


def test_writer_incomplete_and_cancelled(tmp_path):
    path = tmp_path / "new.safetensors"
    specs = {"v": (torch.int64, (2,)), "s": (torch.bool, ())}
    with pytest.raises(ValueError, match="incomplete"):
        with writer.ShardWriter(path, specs) as out:
            out.write("v", 0, torch.arange(2))
    with pytest.raises(KeyboardInterrupt):
        with writer.ShardWriter(path, specs) as out:
            out.write("s", 0, torch.tensor(True))
            raise KeyboardInterrupt
    assert not list(tmp_path.iterdir())


def test_manifest_replaces_json_and_validates_actual_bytes(tmp_path):
    path = tmp_path / "data" / "manifest.json"
    assert not manifest.valid_file(path, "0" * 64)
    data = {"name": "分片", "shards": [1, 3], "payload": "A" * (2 * MiB)}
    manifest.atomic_json(path, data)
    assert json.loads(path.read_text(encoding="utf-8")) == data
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest.sha256(path) == digest
    assert manifest.valid_file(path, digest)
    assert not manifest.valid_file(path.parent, digest)
    with pytest.raises(TypeError):
        manifest.atomic_json(path, {"bad": object()})
    assert manifest.valid_file(path, digest)
    assert list(path.parent.iterdir()) == [path]
    manifest.atomic_json(path, {**data, "shards": [1, 4]})
    assert not manifest.valid_file(path, digest)


def test_sequential_copy_including_empty_tensors(tmp_path):
    source = tmp_path / "in.safetensors"
    dest = tmp_path / "out.safetensors"
    values = {
        "empty": torch.empty(0, 2),
        "no_columns": torch.empty(5, 0),
        "data": torch.arange(11, dtype=torch.int16),
        "scalar": torch.tensor(1.25, dtype=torch.bfloat16),
    }
    save_file(values, source)
    with writer.ShardWriter(dest, reader.header(source)) as out:
        for name, start, tile in reader.iter_tiles(source, 2):
            out.write(name, start, tile)
        source.unlink()
    assert out.sha256 == hashlib.sha256(dest.read_bytes()).hexdigest()
    torch.testing.assert_close(load_file(dest), values, rtol=0, atol=0)
