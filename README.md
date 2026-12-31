# magi2-kit 0.4.1

> **Live Showcase & 21 Verified S5000 Audio-Video Demos:** [https://cngpu.org/magi2-kit/](https://cngpu.org/magi2-kit/) · [MTT S5000 Card on CNGPU](https://cngpu.org/cards/mtt-s5000/)

Linux tools for MAGI-2 slimming, LightX2V MUSA/CUDA inference, resident WebUI serving,
hardware checks and quality evaluation on domestic MTT S5000 GPUs and general Linux nodes.
The target is the official 40-layer 482B MAGI-2 DiT with 16 routing heads and 256 experts per head.

> **Release scope (code-first):** This repository ships source code, MUSA C++ kernels,
> deployment profiles, portable bundle exporters, and the zero-dependency WebUI server only.
> **Pre-quantized model checkpoints are not distributed yet** — download the official
> `sand-ai/MAGI-2` weights and convert locally with `< 1 GiB` host RAM using `magi2-kit quantize`.

Use the node's own Python 3.10+ accelerator environment. The wheel depends on NumPy, PyYAML
and safetensors 0.8+, and leaves the installed PyTorch stack alone. Conversion and evaluation
need a PyTorch build with CPU E4M3FN support. Development tests use PyTorch 2.11 on CPU.

## Bring up a node

Run from the kit directory in the isolated environment. Set `PYTHONPATH` to your checkout
of [LightX2V ddc71f14](https://github.com/ModelTC/LightX2V/tree/ddc71f14d3095b1d2399dae9b37d7f0b7978888d).
The adapter depends on internal loader and kernel interfaces at that revision.

```bash
python -m pip install dist/magi2_kit-0.4.1-py3-none-any.whl
export PYTHONPATH=/workspace/magi2/LightX2V${PYTHONPATH:+:$PYTHONPATH}
magi2-kit doctor --json
magi2-kit infer --profile s5000-8x-quality --dry-run
# MUSA only, no checkpoint needed
python -m magi2_kit.backends.verify_mate
```

Alternatively install from source with `python -m pip install -e .`. Use `doctor --goal fast`
or `--goal long` or `--goal balanced` to change the recommendation. `--speed-check` creates a temporary
16 MiB file per selected directory. Buffered reads may hit cache.

The single-card check compares six routed GEMMs with a CPU reference using identical
quantized operands. It uses counts `[0,37,0,150]`, W13 and W2 dimensions, top-8 selection
and a dense GQA oracle including attention sinks. Its relative L2 limits are 0.01 for
GEMMs, 1e-5 for selected weights and 0.1 for quantized attention. These are smoke tests.
Measure model quality separately with fixed BF16 fixtures. GPU execution and full-model
memory usage need validation on the target hardware.

## Four-card quick start

Use the existing 267 GiB FP4 G32 variant to build a new **indexed** checkpoint. Keep
both directories on the same filesystem for hard links. If you only have the official BF16
checkpoint, use the second conversion command instead. These commands assume the original
model directory still contains the text encoder, VAEs and metadata.

```bash
model=/data/models/MAGI-2
variants=/workspace/magi2/variants
fp4="$variants/experts-fp4-e2m1-g32"
base="$variants/experts-fp4-e2m1-g32-backbone-fp8"

# Option A. Reuse existing FP4 experts. The default destination is a sibling of $fp4.
magi2-kit quantize --from-variant "$fp4" --profile s5000-4x-720p --device musa

# Option B. Start from BF16 in a fresh output root. Do not run both into the same target.
# magi2-kit quantize --source "$model" --output "$variants" --profile s5000-4x-720p --device musa

# Test the full-resolution path before comparing progressive refinement.
magi2-kit infer --profile s5000-4x-720p --model-path "$model" --base "$base" --sage \
  --prompt "An egret flies over a lake. Water ripples under its wings." --output full.mp4 \
  -- --resolution 720p --fps 25 --seconds 10 --seed 42

magi2-kit infer --profile s5000-4x-720p --model-path "$model" --base "$base" --sage \
  --requests-json examples/720p-fast.json
```

**What changes.** The new policy converts BF16 QKV and output projections, split/merge,
shared and modality experts and dense MLPs to E4M3FN with FP32 per-output scales.
The router, expert bias, mHC, norms, sinks, attention gates, adapters and all other
original FP32 tensors retain their bytes. LightX2V handles the dense projections through
`fp8-triton` MMWeight. The kit owns the packed FP4 expert weights and scales.
From BF16 the profile selects H128 and MSE. Incremental conversion inherits the original
expert recipe unchanged. Explicit `--rotation` or `--mse-opt` must agree with it.

**Storage.** Incremental conversion checks metadata and sizes, then reads the affected
backbone tensors. Add `--verify-source` to hash all source shards first. Shards containing
experts are hard-linked. Cross-filesystem conversion falls back to a verified copy and
takes more time and space. Treat linked files as immutable. In mixed shards the original
BF16 projections remain on disk, while `model.safetensors.index.json` selects their new
FP8 replacements from `backbone-*.safetensors`. Use an index-aware loader. Globbing files
can load old tensors twice. The index reports logical bytes. A standalone copy may use
more disk space. Reissue the same command to resume.

**Verified on 4× MTT S5000.** Incremental `--from-variant` conversion finished in **212 s**
(hard-linking existing FP4 expert shards and writing ~18 GiB of new FP8 backbone shards;
logical DiT size ~250 GiB). On 4×S5000, loaded per-GPU DiT weights dropped from 63.28 GiB
to **59.08 GiB** (full resident, 540p/5s in **120.5 s** via `magi2-kit serve`). For full
`720p / 10 s / 25 fps` (227,261 tokens), `s5000-4x-720p` enables lightweight layer streaming
with `resident_moe_layers: 28` (47.08 GiB/GPU loaded, 32.8 GiB headroom) combined with
v0.4.1 chunked `per_token_quant_fp8` (4.30 → 0.99 GiB peak, bit-exact) and in-place
`SageAttention` scaling (−3.03 GiB), completing 4-GPU 720p/10s/25fps in **758.0 s**.

## Resident server and WebUI

Stop standalone inference before using the same cards for a server. One torchrun worker
per card loads its runner once. Rank zero serves a single HTML page and a FIFO queue
with the Python standard library. It broadcasts one request at a time to all ranks.
The UI works without external assets or a separate frontend build.

```bash
magi2-kit serve --profile s5000-4x-720p --model-path "$model" --base "$base" \
  --sage --host 127.0.0.1 --port 8080 --output-dir ./outputs
```

Open [the local WebUI](http://127.0.0.1:8080/). Use `--host 0.0.0.0` only on a trusted
network. There is **no authentication or TLS**. Restrict access to trusted media and
users. An authenticated proxy is appropriate for shared deployments.

```bash
url=http://127.0.0.1:8080
curl "$url/health"
curl -H 'Content-Type: application/json' --data-binary @examples/serve.json "$url/api/jobs"
curl -F 'prompt=Follow the boat across the bay. Hear the waves.' \
  -F first_frame=@media/pier.png -F references=@media/boat.jpg \
  -F references=@media/tracking.mp4 -F references=@media/waves.wav "$url/api/jobs"
# Replace ID with the id returned in the HTTP 202 response.
curl "$url/api/jobs/ID"
curl -f "$url/api/outputs/ID.mp4?download" -o result.mp4
```

- `GET /health` reports the profile, model state, waiting count and default Taylor skips.
  A job moves from `queued` to `running` to `completed` or `failed`. The service holds
  up to 16 pending jobs. A full or draining queue returns HTTP 503.
- `POST /api/jobs` accepts one JSON object or multipart form with a prompt, aspect ratio,
  resolution, fps, seconds, seed, progressive and Taylor controls. The server defaults
  to 540p, 12.5 fps, 5.2 seconds and seed 42. Upload one optional `first_frame` to select
  I2AV and repeat `references` for image, video or audio. Total request limit is 128 MiB.
  The API assigns paths itself. Local paths and output filenames are rejected.
- `GET /api/jobs/<id>` returns the status and, on success, an `output` URL. Only completed
  MP4s with server-generated IDs can be served. Byte ranges support seeking. Job metadata
  is in memory for the most recent 256 records. Files remain under `--output-dir`.
- SIGINT or SIGTERM to the launcher stops admission, drains accepted jobs and broadcasts
  shutdown. The queue does not survive a restart. Inspect worker logs after a failed job.
  A fatal accelerator or collective failure may require restarting the whole group.

### Taylor skip schedules

`infer` and `serve` accept either `--taylor-cache` for steps `5,8,11,14` or
`--taylor-skip-steps 4,6,8,10,12,14`. The deployment JSON contains a one-based
`taylor_skip_steps` array. Entries must be strictly increasing, start at 3 or later,
end before `infer_steps`, and skip at most two consecutive steps. The default is off.
Each batch or HTTP job may override the default with `"taylor_cache": false`, `true`
or a separate `"taylor_skip_steps": [5, 8, 11, 14]` field. Settings reset after each job.
LightX2V disables Taylor during progressive refinement. Progressive jobs ignore inherited
skips and reject explicitly enabled Taylor. Sage can be used with either mode.

```bash
magi2-kit infer --profile s5000-4x-compact --base "$fp4" --model-path "$model" --sage \
  --requests-json examples/taylor.json
# Replace the media paths in examples/references.json with your own inputs.
magi2-kit infer --profile s5000-4x-compact --base "$fp4" --model-path "$model" \
  --requests-json examples/references.json
```

## S5000 measurements and limits

All rows below were measured on real 80 GiB MTT S5000 (mp_31, MUSA 5.2, MATE 0.2.7) nodes
through v0.4.1. The 540p fixture uses 896×512, 12.5 fps, 5.2 s, 16 steps and seed 42;
timings exclude one-time cold model loading where indicated.

| Cards | DiT and deployment | GiB per GPU | 540p/5s pipeline | Notes / quality |
|---|---|---:|---:|---|
| **1** | `s5000-1x-stream`, FP4 G32, 2 resident layers + Sage | **46.81** | **694.9 s** | **1.25× faster than original 8-GPU BF16 offload** using 1/8 GPUs |
| **2** | `s5000-2x-stream`, FP4 G32, 12 resident layers | **53.79** | **386.0 s** | **2.26×** vs 8-GPU BF16; **PSNR = ∞** bit-exact to 4/8-GPU FP4 |
| **4** | `s5000-4x-compact`, FP4 G32, BF16 sharded | 63.28 | 123.9 s | **PSNR = ∞** bit-exact to 8-GPU FP4 |
| **4** | `s5000-4x-720p`, FP4 + FP8 backbone (`~250 GiB`) | 59.08 (res) / **47.08** (r28) | **120.5 s** (serve) | **Full `720p/10s/25fps` on 4 GPUs in `758.0 s`** |
| **4 + 4** | Dual isolated 4-GPU FP4 groups on one 8-GPU node | 63.28 | 168.1 s / 168.1 s (cold) | 0.02 s delta, zero cross-instance interference |
| **8** | Original BF16 offload (`899 GiB` DiT, 114.3 GiB CPU/rank) | 28.27 | 871.3 s | Official BF16 teacher baseline |
| **8** | `s5000-8x-quality`, FP8-b128 (`467 GiB`) | 59.03 | 43.1 s (FA3) / **41.0 s** (Sage) | vs BF16: **SSIM 0.876 / PSNR 23.0 dB / Audio 0.995** |
| **8** | `s5000-8x-quality` + **Sage + TaylorCache** (`[5,8,11,14]`) | 59.03 | **~33 s warm** (`28.9 s` DiT) | **~110 clips/hr**; vs Sage: **SSIM 0.912 / PSNR 28.1 dB / Audio 0.986** |
| **8** | `s5000-8x-balanced`, W13 FP4 + W2 FP8 (`335 GiB`) | 41.03 | 70.3 s | vs BF16: SSIM 0.800 / PSNR 18.1 dB / Audio 0.985 |
| **8** | `s5000-8x-fast`, FP4 G32, replicated BF16 (`267 GiB`) | 61.56 | 67.3 s | vs BF16: SSIM 0.774 / PSNR 17.6 dB / Audio 0.973 |

| 720p, 10 s, 25 fps (250 frames, 227,261 tokens) | GPUs | Pipeline | Observation |
|---|---:|---:|---|
| Standard FA3 BF16 (`s5000-8x-quality`) | 8 | 622.2 s | 36.66 s/step, ~77.2 GiB peak |
| **+ SageAttention** (unaligned v0.3.1+) | 8 | **490.8 s** | 28.44 s/step (−2.2 min); vs FA3 **SSIM 0.858 / PSNR 20.24 dB / Audio 0.963** |
| **+ Sage + TaylorCache** (`[5,8,11,14]`) | 8 | **357.7 s** | **1.74×** full-res non-progressive; vs Sage **SSIM 0.905 / PSNR 23.50 dB / Audio 0.991** |
| Progressive (540p→720p, FA3) | 8 | 375.5 s | 1.66× speedup |
| **+ Sage + Progressive** (16:9 & vertical 9:16) | 8 | **310.7 s** | **2.00×** speedup (5.18 min for 10s 720p/25fps stereo AV) |
| **`s5000-4x-720p`** (FP8 backbone, 28 resident + Sage + Prog) | **4** | **758.0 s** | **47.08 GiB/GPU loaded** (32.8 GiB headroom) |

Across 36 MoE layers (147,456 routed experts), **99.999%** of experts were activated across
our six-mode sample (only 1 never selected), while the **top 50% hot experts carried 84.3%**
of total routing weight (up to 91.1% in layer 12) and cold experts contributed **0.22%**.
This rules out blind frequency pruning while motivating future hot/cold mixed precision or
calibrated cold-expert merging.

## S5000 kernel checks

```bash
python -m magi2_kit.backends.verify_mate --require-native --rows 131072 --repeats 5
```

For mp_31, the first use of a 512-wide routed input and a 2048-wide hidden layer builds
the packaged `magi2_mp31_ops.mu` with `mcc`. The build cache lives under
`$XDG_CACHE_HOME/magi2_kit` or `~/.cache/magi2_kit`, keyed by SHA-256 of source,
flags and compiler identity. A file lock serializes builds across local workers.
The ctypes interface uses the current MUSA stream. Missing compiler or a failed build
selects Triton when available, then Torch. Native launch errors propagate.
The worker uses a single-bank fused path for FP8 block, FP4 G32, S4 A8 and both asymmetric
policies. Channel FP8 retains the upstream kernel. Multi-bank expert selection retains
the split eager path.

The verifier runs the eight MATE checks, then checks gather, SwiGLU7 and weighted
combine with synthetic operands against independent Torch expressions. It reports FP8
byte agreement, scale errors, relative L2 and synchronized mean milliseconds per
operation against eager execution. The default timing workload uses 8192 routed rows.
The correctness sample is fixed at 128 rows. Speedups cover epilogues in isolation.
`--require-native` fails if the packaged library cannot load. `--skip-triton` tests
just the native path on a node with mcc. For a CPU-only smoke test use
`--device cpu --rows 64 --repeats 1`.

W13 rotates and quantizes distinct input tokens before top-8 expansion in the native
path for complete groups of four tokens. Tail batches use the native gather with
rotation on the expanded rows. Triton rotates each source token once before gather,
using only reshape, permute, split and join for each butterfly stage. W2 fuses the
gate-first SwiGLU7 activation, optional rotation and E4M3FN conversion. The inverse
routing permutation enables a single-writer top-8 reduction. Symmetric policies
retain padding across both GEMMs. Asymmetric variants remap rows between GEMMs.

## Convert once, write multiple variants

Keep the original model root including `base/`, `text_encoder/`, audio and video VAEs.
The converter also accepts a component directory directly. Wait for the source index and
all shards to finish downloading. Use local scratch for output when available.

```bash
model=/data/models/MAGI-2
variants=/workspace/magi2/variants
magi2-kit quantize --source "$model" --output "$variants" --threads 4 --tile-experts 32 \
  --device auto --mse-opt --rotation 128 \
  --policy experts-fp8-channel --policy experts-fp8-block128 \
  --policy experts-int4-g128 --policy experts-fp4-e2m1-g32
magi2-kit quantize --source "$model" --output "$variants" --policy qwen-fp8-channel
```

To build the balanced and fast variants in one pass, use the following command.
Use a fresh output parent when changing an existing recipe.

```bash
magi2-kit quantize --source "$model" --output "$variants" --device musa --mse-opt --rotation 128 \
  --policy experts-asym-w13-fp4-w2-fp8 --policy experts-fp4-e2m1-g32
```

Alternatively `quantize --profile s5000-8x-balanced` or `--profile s5000-8x-fast`
selects one policy with MSE and H128 enabled. For older explicit `--policy` recipes, MSE search
is opt-in to preserve 0.1 checkpoint recipes. INT4 minimizes per-group squared error
using FP16-rounded scales with multipliers 1, .92, .85, .78, .72 and .66. FP4 searches
channel multipliers 1, .92, .84 and .76. For each channel candidate every 32-wide group
chooses the better of the ceiling E8M0 exponent and the next lower exponent.
The saved tensor shapes and inference scale formats stay the same. Asymmetric H128/H256
rotates only the four-bit projection. The manifest records both projection formats.

`--device auto` chooses MUSA 0, then CUDA 0, then CPU. Explicit devices fail if
unavailable. All policies share each source tile and device transfer. Smaller compute
slices limit temporary FP32 tensors to 4 million input elements on CPU or 8 million
on an accelerator per slice. For the MAGI-2 W13 shape the 128 MiB mapping limit
caps disk tiles at 32 experts even with `--tile-experts 64`.

Each target goes to `OUTPUT/POLICY`. Omitting `--output` uses `SOURCE/variants`.
Every direct conversion includes a separate backbone. Budget roughly 1.6 TB for the four DiT outputs
above, plus Qwen and temporary space. Each input tile feeds all targets, with a 128 MiB
limit per mapping and up to 64 experts. CPU temporaries depend on the algorithm and thread
count. File digests cover all bytes. Interleaved writes can require reading part of the
temporary **output** again to finish SHA-256.

Run the same command to resume. An exclusive directory lock protects each target.
Published shards are reused only after checking their SHA-256. If the source identity
changes, the converter checks the source digest. Changed source contents or recipes
require a fresh output directory. Only use a variant with `manifest.json` marked
`complete`. Each shard and metadata file is replaced atomically on the same filesystem.
Keep the original model and converter inputs immutable during a run.

| Policy | Weight storage and dispatch |
|---|---|
| `experts-fp8-channel` | E4M3FN with one FP32 factor per output row. Uses the LightX2V MUSA channel kernel. |
| `experts-fp8-block128` | E4M3FN with FP32 factors per 128×128 block. MATE ragged 8-bit GEMM with unpadded counts. |
| `experts-int4-g128` | Signed −7…7, even K in the low nibble, FP16 factor per 128. MATE S4 sees an int8 view, BF16 factors and rows aligned to 128. |
| `experts-int4-hadamard-h128`, `experts-int4-hadamard-h256` | Normalized block FWHT along K before quantization. The adapter applies the same transform to each GEMM input. |
| `experts-fp4-e2m1-g32` | E2M1 signed-byte packing, biased E8M0 group exponents and an FP32 channel factor. MATE FP4 uses row alignment 256. Optional `--rotation 128` or `256` requires a separate output root per variant. |
| `experts-fp4-e2m1-g32-backbone-fp8` | FP4 G32 experts, FP8 channel backbone. Supports direct conversion and `--from-variant`. |
| `experts-asym-w13-fp8-w2-fp4` | Block FP8 W13 and FP4 G32 W2. |
| `experts-asym-w13-fp4-w2-fp8` | FP4 G32 W13 and block FP8 W2. |
| `experts-mixed-int4-fp8` | Cold INT4 and hot channel-FP8 tensors in compact banks. Global expert IDs are stored in the recipe. |
| `full-fp8-channel` | Native LightX2V `fp8-triton` comparison, including eligible dense DiT projections. |
| `qwen-fp8-channel` | Separate conversion of Qwen linear projections. Keeps embeddings, norms and LM head in source precision. |

Expert policies preserve FP32 tensors. Dense weights stay in source precision unless the policy selects an FP8 backbone. All stored
scales multiply the decoded values. Baseline FP4 uses a row peak divided by 6 and rounds each
group scale up to a power of two relative to that row. MATE activation scales are FP32
per row for both four-bit formats and per 128 input elements for block FP8.
The four-bit MATE path gives empty experts zero padded rows.

## Profiles and inference

| Profile | SP / EP | Default routed weights | Dense weights |
|---|---|---|---|
| `s5000-8x-quality` | 8 / 8 | FP8 channel | BF16 sharded |
| `s5000-8x-balanced` | 8 / 8 | W13 FP4 MSE H128, W2 block FP8 | BF16 sharded |
| `s5000-8x-fast` | 8 / 8 | FP4 G32 MSE H128, A8 | BF16 replicated |
| `s5000-8x-long` | 8 / 8 | INT4 G128, A8 | BF16 sharded |
| `s5000-4x-720p` | 4 / 4 | FP4 G32 MSE H128, A8 | FP8 channel sharded |
| `s5000-4x-compact` | 4 / 4 | INT4 G128, A16 | BF16 sharded |
| `s5000-2x-stream` | 2 / 2 | FP4 G32 A8, 12 resident layers | BF16 sharded |
| `s5000-1x-stream` | 1 / 1 | FP4 G32 A8, 4 resident layers | BF16 local |
| `cuda-8x` | 8 / 8 | Native full FP8 | FP8 replicated |
| `generic-fallback` | 1 / 1 | Torch operator reference | CPU evaluation and dry runs |

```bash
magi2-kit infer --profile s5000-8x-quality --model-path "$model" \
  --base "$variants/experts-fp8-block128" --text-encoder "$variants/qwen-fp8-channel" \
  --dry-run --verify
magi2-kit infer --profile s5000-8x-quality --model-path "$model" \
  --base "$variants/experts-fp8-block128" --text-encoder "$variants/qwen-fp8-channel" \
  --prompt "A river flowing past a wooden footbridge. Water splashes on the rocks." \
  --output river.mp4 -- --seconds 5 --seed 42
```

- `--base` selects a specific converted directory and reads its policy. Alternatively
  `--variant POLICY` resolves `MODEL/variants/POLICY`. A bare dry run can preview a
  profile before download. For kit directories the launcher checks sizes, index and
  auxiliary digests before starting workers. `--verify` reads all weight bytes once.
- Pass upstream request options after `--`. Use `--task i2av` with the matching upstream
  `--image_path` option. Supply `--text-encoder` for converted Qwen.
- `--no-native` disables the mcc epilogues. `--no-fused-moe` uses eager epilogues with
  the same GEMMs. On eight-card sharded MUSA profiles, workers pack local shards
  one block at a time. All dtypes share one workspace capped at 768 MiB. Larger
  single leaves gather directly into the upstream storage. Four-card and smaller
  profiles skip bucketing by default. Use `--no-bucket-dense` for the original
  per-tensor collectives. Replicated profiles skip these collectives entirely.
- The worker uses scoped hooks for resident eager DiT, EP-local loading and routed experts.
  LightX2V retains Ulysses, dense sharding, VAEs, scheduling and EP exchange. The hooks
  assume one model per process. Keep CPU DiT offload and compilation disabled.
- Use `--activation fp8` for MATE S4 on four cards or `--activation bf16` for the W4A16
  Triton prototype. `--no-mate-moe` selects alternate kernels where available.
  The DeepGEMM hook expects the contiguous grouped ABI. `--reference` selects the
  slower Torch routed reference. Triton W4A8 uses activation groups of 128.
- `--sage` opts into MATE SageAttention for BF16 sequences with D=128, including partial final blocks.
  Natural-log LSE gives sink scaling `sigmoid(lse - sink)`. Full-FP8 runs use native LightX2V.
- Profile overrides do not guarantee fit. In particular, use sharding for eight-card
  mixed FP8 and four-card INT4. Check peak VRAM with actual sequence lengths.

### Run the existing FP4 variant on two cards

Use the same completed `experts-fp4-e2m1-g32` directory on one, two or four S5000s.
The manifest selects the original rotation and MSE settings. No retranscoding is needed.
Set device visibility before launch. Start with a short fixed-seed clip.

```bash
model=/data/models/MAGI-2
fp4=/workspace/magi2/variants/experts-fp4-e2m1-g32
magi2-kit doctor --goal stream
magi2-kit infer --profile s5000-2x-stream --model-path "$model" --base "$fp4" \
  --resident-moe-layers 12 --prompt "A river flows under a bridge. Water splashes." \
  --output stream.mp4 -- --resolution 540p --seconds 5.2 --fps 12.5 --seed 42
magi2-kit infer --profile s5000-4x-compact --model-path "$model" --base "$fp4" \
  --prompt "A river flows under a bridge. Water splashes." \
  --output compact.mp4 -- --resolution 540p --seconds 5.2 --fps 12.5 --seed 42
```

The compact profile preserves its INT4 default. Pass `--base` as above for FP4.
Streaming profiles accept only FP4 G32. `--resident-moe-layers N` selects the first
N routed layers starting at block 2, in the range 0–36. The 2-card default is 12.
The 1-card profile is experimental, with 4 resident layers. Try 2 if memory is tight.
Reducing N by one frees roughly 3.22 GiB per rank on two cards or 6.45 GiB on one
when both transfer slots are in use. It adds that much host storage and H2D traffic per step.

The two-card plan budgets about 62.5 GiB per rank for the sharded backbone, 12 resident
layers and two transfer slots. The other 24 layers use about 77 GiB of CPU tensors per
rank, plus any page-lock allocator overhead. Reserve additional RAM for Qwen, the
codecs, temporary decode parking, the runtime and the OS. These are estimates.
Measure actual per-rank peaks and DMA overlap on the node before choosing a serving limit.

Each worker keeps EP-local packed weights and both scales on the host. Page-lock failure
issues a warning and switches subsequent copies to ordinary RAM, which can reduce overlap.
The upstream expert leaves hold one-byte handles. The block hook queues the next transfer
on a dedicated stream. The routed op waits on the ready event, and the producer waits
on the previous consumer before reusing a slot. LightX2V's own DiT offload stays disabled.
MUSA defaults to rank-zero video decode. With kit-managed banks the worker targets 24 GiB
free by releasing transfer slots if necessary and parking resident expert matrices on
CPU. It restores them after video and audio decode, or after draft re-encoding before
progressive refinement. If the target cannot be reached the worker warns and tries decode.

### Run a queue and collect routing data

Save a JSON array as `jobs.json`. Paths resolve from the launch directory. Use separate
output names. The optional image and reference paths must point to local inputs.

```json
[
  {"task":"t2av","prompt":"A quiet stream. Water splashes.","resolution":"540p",
   "fps":12.5,"seconds":5.2,"seed":42,"output":"river.mp4"},
  {"task":"i2av","prompt":"The bird spreads its wings.","image_path":"bird.png",
   "reference_groups":[{"audio_path":"forest.wav"}],"resolution":"720p","fps":25,
   "seconds":10,"progressive_resolution":true,"seed":43,"output":"bird.mp4"}
]
```

```bash
magi2-kit infer --profile s5000-2x-stream --model-path "$model" --base "$fp4" \
  --requests-json jobs.json --router-stats-out routes.json --dry-run
# Remove --dry-run after checking the profile and request count.
```

Each worker loads once, processes the array in order and clears scheduler state after
each job. Omitted fields use fresh upstream defaults. Put all request options in the
array. Progressive mode requires 720p, 25 fps and 16 steps. The first failure ends the
queue. Completed videos remain on disk. The launcher publishes statistics atomically
only after all workers succeed.

`--router-stats-out` also works with a single prompt on kit-managed MUSA variants.
It aggregates all requests by layer, stage and zero-based scheduler step. For example,
`layers["2"].steps["main/0"].counts[head][expert]` and `weight_mass` use global
head order and the original expert IDs. Stages are `main`, `draft` and `refinement`.
Skipped steps have no entries. Layer summaries include the selected fraction, zero-hit
experts, and the weight share of the highest-mass half of the experts within each head.
Cold experts have fewer than 10% of their head's mean hits. Counts include any routed
padding. Use these measurements to shortlist experiments, then check quality separately.
Collection adds on-device reductions and about 13.5 MiB of persistent counters per rank
for two cards, 36 layers and 16 steps. No per-token histories are retained. Disable it
for throughput measurements.

## Calibration and evaluation

Use `RouterStats(head_offset=ep_rank * local_heads)` from
`magi2_kit.quantize.calibration`. Call
`update(layer, timestep, modality, ids, weights, teacher, candidate)` per chunk.
Supply local IDs and routing weights shaped `[heads,tokens,8]`, plus pre-combine expert
outputs `[heads,tokens,8,512]` evaluated on identical inputs and routes.
`save(path)` writes counts, mass, RMS and the token mean of
`p_e² ||f_BF16(x) - f_INT4(x)||²`, counting unrouted tokens as zero.
Use a distinct file per EP rank. Repeat `--sensitivity` for all ranks. An alternate
compact file can supply just a map of `"layer:global_head:expert"` to scores.
Only scored experts can be promoted. Allocation uses the requested percentage per
layer and rank, rounded up and capped by `--rank-cap`.

```bash
args=()
for rank in {0..7}; do args+=(--sensitivity "rank-$rank.json"); done
magi2-kit quantize --source "$model" --output "$variants" --policy experts-mixed-int4-fp8 \
  --ep 8 --top-percent 5 --rank-cap 26 "${args[@]}"
# Alternatively keep entire layers in FP8
magi2-kit quantize --source "$model" --output "$variants/layers" \
  --policy experts-mixed-int4-fp8 --layers 2 37
magi2-kit eval compare --teacher teacher.npz --candidate candidate.npz --output benchmark.json
```

See the [fixture schema](magi2_kit/eval/README.md) for teacher inputs, fixed noise,
latent steps, pre-encode frames and waveforms. Capture fixtures in your runner.
Use `--max-layer-rel-l2` and `--min-top8-agreement` for explicit limits.

## Transfer

From the release directory run `sha256sum -c SHA256SUMS`. Each profile archive
contains launchers including `serve.sh`, kit source, WebUI, examples, MUSA kernel, profiles and license files. Supply
the actual weights separately. To pin a deployment to one specific checkpoint, run
the exporter with `--weights`.

```bash
magi2-kit bundle export --profile s5000-8x-quality \
  --weights "$variants/experts-fp8-block128" --output portable
./portable/doctor.sh --json
./portable/infer.sh --base "$variants/experts-fp8-block128" --dry-run --verify
```

Copy the whole bundle, the selected variant and required original model components.
Launchers use `PYTHON` or `python3` on the destination and require the same runtime
dependencies. The bundle pins the converted checkpoint manifest, carries the source
and checksums, and excludes all tensor payloads. Omitting `--weights` produces a
profile-only template. Retain [LICENSE](magi2_kit/licenses/MAGI-2/LICENSE),
[NOTICE](magi2_kit/licenses/MAGI-2/NOTICE) and the generated modification notice
with MAGI-2 derivatives. Review the model terms before redistribution or commercial use.

## Local verification

```bash
python -m pip install -e '.[test]'
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q
# Optional Linux stress run, allow at least 20 GiB of free scratch on a sparse filesystem
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python benchmarks/rss_shard.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python benchmarks/quant_memory.py --device cpu
```

The stress run builds a sparse 24 GiB BF16 shard with a final nonzero sentinel, converts
it to channel FP8 and INT4 in one read, checks both final rows and asserts peak process
RSS below 2 GiB. It measures memory behavior on a synthetic file. It does not predict
real checkpoint throughput.


The smaller `quant_memory.py` probe uses nonzero W13/W2 weights for 64 experts and
three concurrent MSE targets. On the node pass `--device musa` to measure host RSS
and PyTorch peak device reservation against 2 GiB and 4 GiB. Pass `--shard FILE` to
benchmark one complete real BF16 shard in a temporary directory. Set `TMPDIR` to a
local NVMe path with room for all three outputs. The probe removes scratch files
on exit. Full conversion still requires the complete indexed checkpoint.
