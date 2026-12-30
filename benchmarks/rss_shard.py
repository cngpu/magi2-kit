"""Run in an isolated process. Uses ~19 GiB of scratch for both variants."""

import json
import resource
import tempfile
import time
from pathlib import Path

from safetensors import safe_open

from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.policy import Policy


def main():
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        file = root / "model.safetensors"
        prefix = "block.layers.2.mlp.moe_mlp.W_"
        gib = 1024**3
        specs = {
            prefix + "gate_up": {
                "dtype": "BF16",
                "shape": [4096, 4096, 512],
                "data_offsets": [0, 16 * gib],
            },
            prefix + "down": {
                "dtype": "BF16",
                "shape": [4096, 512, 2048],
                "data_offsets": [16 * gib, 24 * gib],
            },
        }
        meta = json.dumps(specs).encode()
        meta += b" " * (-len(meta) % 8)
        with file.open("wb") as f:
            f.write(len(meta).to_bytes(8, "little") + meta)
            f.truncate(f.tell() + 24 * gib)
            f.seek(-2, 2)
            f.write(b"\x80\x3f")
        start = time.perf_counter()
        paths = convert(root, root / "out", [Policy("experts-fp8-channel"), Policy("experts-int4-g128")])
        for path in paths:
            with safe_open(path / file.name, framework="pt") as f:
                q = f.get_slice(prefix + "down")[-1:]
                assert q[-1, -1, -1].item() == (448 if "fp8" in path.name else 112)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        print(
            json.dumps(
                dict(seconds=time.perf_counter() - start, peak_gib=peak, source_gib=24, targets=2)
            )
        )
        assert peak < 2


if __name__ == "__main__":
    main()
