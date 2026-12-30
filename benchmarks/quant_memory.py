"""Verify bounded host/device memory on an exact-width W13/W2 tile (384 MiB input)."""

import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

import torch

from magi2_kit.quantize.convert import convert, resolve_device
from magi2_kit.quantize.policy import Policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--shard", type=Path, help="measure one complete local BF16 shard in disposable scratch"
    )
    args = parser.parse_args()
    device = resolve_device(args.device)
    runtime = getattr(torch, device.type)
    if device.type != "cpu":
        runtime.set_device(0)
        torch.empty(0, device=device)
        runtime.reset_peak_memory_stats(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.shard:
            (root / "model.safetensors").symlink_to(args.shard.resolve(strict=True))
        else:
            # Stream deterministic, nonzero inputs into a single large synthetic shard.
            prefix = "block.layers.2.mlp.moe_mlp.W_"
            shapes = {"gate_up": [64, 4096, 512], "down": [64, 512, 2048]}
            offset = 0
            meta = {}
            for name, shape in shapes.items():
                size = 2 * torch.Size(shape).numel()
                meta[prefix + name] = dict(
                    dtype="BF16", shape=shape, data_offsets=[offset, offset + size]
                )
                offset += size
            header = json.dumps(meta).encode()
            header += b" " * (-len(header) % 8)
            with (root / "model.safetensors").open("wb") as f:
                f.write(len(header).to_bytes(8, "little") + header)
                gen = torch.Generator().manual_seed(82)
                for _ in range(offset // (2**21)):
                    f.write(torch.randn(2**20, generator=gen).bfloat16().view(torch.uint8).numpy())
        start = time.perf_counter()
        convert(
            root,
            root / "out",
            [
                Policy("experts-int4-hadamard-h128", mse_opt=True),
                Policy("experts-fp4-e2m1-g32", rotation=128, mse_opt=True),
                Policy("experts-asym-w13-fp4-w2-fp8", rotation=128, mse_opt=True),
            ],
            tile_experts=64,
            device=device.type,
        )
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        reserved = runtime.max_memory_reserved(0) / 2**30 if device.type != "cpu" else 0
        print(
            json.dumps(
                dict(
                    device=str(device),
                    seconds=time.perf_counter() - start,
                    peak_rss_gib=peak,
                    peak_reserved_gib=reserved,
                )
            )
        )
        rss_limit = 4.0 if args.shard else 2.0
        assert peak < rss_limit and reserved < 4


if __name__ == "__main__":
    main()
