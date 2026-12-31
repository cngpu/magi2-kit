# Contributing to magi2-kit

Contributions via Pull Request are welcome — especially adapters and kernels for additional domestic GPUs (Ascend NPU, Hygon DCU, MetaX, Biren, Kunlunxin, etc.).

## Workflow

1. Fork `cngpu/magi2-kit` and create a feature branch from `main` (direct pushes to `main` are disabled).
2. Run the CPU test suite locally before opening a PR:
   ```bash
   python -m pip install -e ".[test]"
   OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q
   ```
3. Open a Pull Request against `main`. CI (`test`) must pass before merge.

## Porting to another accelerator

The streaming quantizer (`magi2_kit/quantize/`), checkpoint verification (`magi2_kit/checkpoint/`), async layer streaming (`magi2_kit/integrations/lightx2v/streaming.py`), decode headroom guard (`decode.py`), and resident WebUI server (`magi2_kit/serve/`) are hardware-agnostic and can be reused as-is.

To add a new accelerator backend:

1. Implement a backend under `magi2_kit/backends/` following `magi2_kit/backends/base.py` and `magi2_kit/backends/musa_mp31/` (registering your grouped GEMM, router, and optional quantized attention paths).
2. Add deployment profile YAML(s) under `configs/profiles/` (e.g. `<card>-8x-quality.yaml`, `<card>-4x-compact.yaml`).
3. Optional: place native fused kernels under `magi2_kit/kernels/<backend>/`.
4. Add CPU unit tests under `tests/` covering backend dispatch and profile validation, and note real-hardware verification metrics in your PR description.

Please do not commit model checkpoints, private hostnames/IPs, or credentials.
