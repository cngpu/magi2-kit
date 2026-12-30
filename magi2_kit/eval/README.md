# Compare MAGI-2 fixtures

Run the same case through the teacher and candidate, capture their tensors, then compare them on CPU.
Keep the prompt, conditioning, scheduler, timestep labels and sample order fixed.
The command needs PyTorch, NumPy and safetensors. It does not run inference.

```sh
magi2-kit eval compare --teacher teacher.safetensors --candidate candidate.safetensors
```

The command prints a JSON report. Add `--output benchmark.json` to save the same report.
Use `--sample-rate 48000` for 48 kHz waveforms and `--video-range 255` for 8-bit pixels.
The defaults are 44100 Hz and a pixel range of 1.

## Fixture format

Each file is a flat map of tensor names to nonempty real tensors, stored as
`.safetensors` or `.npz` without pickle. Both files must have exactly the same keys and
matching shapes. Include any combination of the three levels below. Names can contain dots.

| Level | Tensor key | What to record |
| --- | --- | --- |
| Operator | `operator.NAME.output` | Output for a single operator on a shared input |
| Operator | `operator.NAME.input` | Optional input to verify equality |
| Operator | `operator.NAME.router_logits` | Router scores before top-k selection, with experts on the last axis |
| Layer | `layer.NAME.input` | Required teacher activation fed into both implementations |
| Layer | `layer.NAME.output` | Output at that layer before the next layer runs |
| Layer | `layer.NAME.router_logits` | Router scores for the same teacher activation |
| End to end | `noise` | Required initial noise tensor, saved before the first step |
| End to end | `latent.STEP` | Latent after the indicated step, e.g. `latent.0`, `latent.12` |
| End to end | `video` | Frames before encoding, `[T,C,H,W]`, one or three channels |
| End to end | `audio` | Aligned pre-encode waveform, `[samples]` or `[channels,samples]` |

For each operator or layer, provide an output, router logits, or both. For teacher forcing,
replay the teacher input at **each** measured layer. Feeding the previous candidate output
forward would fold earlier errors into the layer comparison. Use separate names to capture
multiple timesteps, for example `layer.step3.blocks.2.input`.

For end-to-end evaluation, save the actual noise and at least one latent, video or audio tensor.
Use nonnegative decimal step numbers without leading zeros. The comparator checks that all
saved inputs and noise are finite and match exactly in dtype and value. It rejects mismatches
before reporting scores. It cannot verify a prompt or the provenance of a saved tensor.

## Small reproducible example

```python
import numpy as np

x = np.array([3, 4], dtype=np.float32)
teacher = {
    "operator.proj.output": x,
    "layer.blocks.2.input": x,
    "layer.blocks.2.output": 2 * x,
    "layer.blocks.2.router_logits": np.arange(10, dtype=np.float32),
    "noise": np.array([0.2, -0.1], dtype=np.float32),
    "latent.0": x,
    "video": np.zeros((2, 3, 16, 16), dtype=np.float32),
    "audio": np.zeros(1600, dtype=np.float32),
}
candidate = {
    **teacher,
    "operator.proj.output": np.array([3, 0], dtype=np.float32),
    "layer.blocks.2.router_logits": teacher["layer.blocks.2.router_logits"][::-1],
    "latent.0": np.array([4, -3], dtype=np.float32),
}
np.savez("teacher.npz", **teacher)
np.savez("candidate.npz", **candidate)
```

```sh
magi2-kit eval compare --teacher teacher.npz --candidate candidate.npz --output benchmark.json
```

Expect a relative L2 error of 0.8 for `proj`, router agreement of 0.75 for `blocks.2`,
and latent cosine of 0 at step 0.

## Reading the report

The schema is `magi2-kit.eval.v1`. Top-level fields include the teacher and candidate paths,
`operator`, `layer` and `end_to_end`. Unused levels are empty objects. The default run reports scores without setting a quality threshold.
To enforce your own limits, pass `--max-layer-rel-l2` for all measured layer outputs
or `--min-top8-agreement` for all measured router scores. A failed threshold or undefined
score for that metric sets `gates.passed` to false and returns exit code 1. Supply
selection scores after sigmoid and expert bias for a faithful routing comparison.

- `operator[NAME]` and `layer[NAME]` contain `output` and/or `router_logits`, plus
  `input_equal` for verified inputs. `end_to_end` contains `noise_equal`, `latents` keyed by
  numeric step strings in step order, and any available `video` and `audio` results.
- Outputs, router scores and latents use flattened float64 calculations. `rel_l2` is the
  L2 norm of the difference divided by the teacher norm. `cosine` is the normalized dot
  product. `mse` averages squared errors over all elements. `max_abs_err` is the largest absolute elementwise difference. Two zero tensors
  have relative error 0 and cosine 1. One zero tensor gives cosine 0. A zero teacher with
  a nonzero candidate gives `null` relative error.
- `teacher` and `candidate` each count `nan` and `inf` entries. If either count is nonzero,
  the affected tensor's scores are `null`. Nonfinite video and audio are rejected.
- `top8_agreement` averages the intersection size of the two top-8 expert sets divided
  by 8 over tokens. Ties favor lower expert indices. At least eight experts are required.
- `video.psnr_db` uses global MSE and the specified pixel range width. `video.ssim`
  averages local scores across valid positions, channels and frames. It uses Gaussian
  population moments (11×11, σ = 1.5), K1 = 0.01 and K2 = 0.03. Smaller frames use
  the largest odd square that fits. Both fixtures must already use the same scale.
- `audio.mel_cosine` and `audio.mel_l1` compare linear Mel power, using flattened cosine
  and mean absolute difference. The centered STFT uses zero padding, a periodic 25 ms
  Hann window, a 10 ms hop, and the next power-of-two FFT size. The 80 triangular
  filters have unit peaks spaced on the HTK Mel scale from DC to Nyquist.
  `audio.snr_db` uses teacher waveform energy divided by squared error energy.
- Perfect video and exact non-silent audio give `"+inf"` dB. A silent teacher with
  nonzero candidate audio gives `"-inf"`. Two silent waveforms give `null` SNR.
