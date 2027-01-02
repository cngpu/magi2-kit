"""Translate kit profiles to native LightX2V startup configuration."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

import yaml

from ...checkpoint.manifest import verify_directory
from ...formats import BACKBONE
from . import taylor
from .lora import LoraSpec
from .sparse import (
    SPARSE_MODES,
    SparseAttnConfig,
    normalize_sparse_mode,
    parse_dense_steps,
)

VARIANTS = {
    BACKBONE: "fp4_e2m1_g32",
    "experts-asym-w13-fp8-w2-fp4": "fp8_w13_fp4_w2",
    "experts-asym-w13-fp4-w2-fp8": "fp4_w13_fp8_w2",
    "experts-fp8-channel": "fp8_e4m3_channel",
    "experts-fp8-block128": "fp8_e4m3_block128",
    "experts-int4-g128": "int4_g128",
    "experts-int4-hadamard-h128": "int4_g128",
    "experts-int4-hadamard-h256": "int4_g128",
    "experts-mixed-int4-fp8": "mixed_int4_fp8",
    "experts-fp4-e2m1-g32": "fp4_e2m1_g32",
    "full-fp8-channel": "fp8_e4m3_channel",
}


_FP8_BACKBONE_RESIDENT_BONUS = {1: 2, 2: 4}


def select_variant(profile, variant, *, explicit_resident=False):
    if profile.get("stream_offload") and variant not in ("experts-fp4-e2m1-g32", BACKBONE):
        raise ValueError("streaming requires experts-fp4-e2m1-g32 or backbone-fp8")
    if variant not in VARIANTS:
        raise ValueError("invalid DiT checkpoint policy")
    if profile["backend"] != "musa_mp31" and variant != profile["policy"]:
        raise ValueError("incompatible profile and variant")
    prev_dense = profile.get("dense")
    new_dense = "fp8" if variant in ("full-fp8-channel", BACKBONE) else "bf16"
    if variant != profile["policy"]:
        profile.pop("rotation", None)
        profile.pop("mse_opt", None)
    profile.update(
        policy=variant,
        routed_experts=VARIANTS[variant],
        dense=new_dense,
    )
    if VARIANTS[variant].startswith("fp"):
        profile["activation"] = "fp8"
    if (
        not explicit_resident
        and profile.get("stream_offload")
        and "resident_moe_layers" in profile
        and prev_dense != new_dense
    ):
        bonus = _FP8_BACKBONE_RESIDENT_BONUS.get(profile["world_size"], 0)
        if bonus:
            if new_dense == "fp8" and prev_dense == "bf16":
                profile["resident_moe_layers"] = min(36, profile["resident_moe_layers"] + bonus)
            elif new_dense == "bf16" and prev_dense == "fp8":
                profile["resident_moe_layers"] = max(0, profile["resident_moe_layers"] - bonus)


def load_profile(name):
    folder = files("magi2_kit").joinpath("profiles")
    if name not in {Path(p.name).stem for p in folder.iterdir() if p.name.endswith(".yaml")}:
        raise ValueError(f"unknown profile {name}")
    return yaml.safe_load(folder.joinpath(name + ".yaml").read_text())


def deployment(profile, model, base=None, text_encoder=None):
    model = Path(model).resolve()
    n = profile["world_size"]
    policy = profile["policy"]
    base = (
        Path(base).resolve()
        if base
        else model / ("base" if policy == "original" else "variants/" + policy)
    )
    cfg = {
        "base_ckpt": str(base),
        "attn_type": "flash_attn3",
        "use_turbo_vae": True,
        "magi2_direct_video_output": True,
        "vae_decode_parallel": n > 1 and profile["backend"] != "musa_mp31",
        "lazy_load": False,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": True,
        "cpu_offload": False,
        "use_compile": False,
        "warmup": False,
        "load_workers": 4,
        "dense_weight_sharding": profile["dense_weight_sharding"],
        "parallel": {
            "cfg_p_size": 1,
            "seq_p_size": n,
            "seq_p_attn_type": "ulysses",
            "ep_size": n,
            "overlap_ep": True,
        },
    }
    if text_encoder:
        cfg["text_encoder_ckpt"] = str(Path(text_encoder).resolve())
    if policy in ("full-fp8-channel", BACKBONE):
        cfg.update(dit_quantized=True, dit_quant_scheme="fp8-triton")
    if profile.get("token_chunk_size") is not None:
        chunk_size = int(profile["token_chunk_size"])
        if chunk_size < 1:
            raise ValueError(f"token_chunk_size must be a positive integer, got {chunk_size}")
        cfg["token_chunk_size"] = chunk_size
    sparse_mode = normalize_sparse_mode(profile.get("sparse_attn", "off"))
    if sparse_mode != "off":
        first, last = parse_dense_steps(profile.get("sparse_dense_steps", (2, 2)))
        cfg["sparse_attn"] = {
            "mode": sparse_mode,
            "keep_ratio": float(profile.get("sparse_keep_ratio", 0.25)),
            "dense_steps": [first, last],
        }
    return cfg


def add_arguments(parser, *, serving=False):
    parser.set_defaults(
        serving=serving,
        prompt=None,
        requests_json=None,
        task="t2av",
        output="magi2.mp4",
        router_stats_out=None,
        profile_moe=None,
        extra=[],
    )
    parser.add_argument("--profile", required=True)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--model-path", type=Path, default=Path("/data/models/MAGI-2"))
    parser.add_argument("--base", type=Path, help="explicit DiT variant directory")
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument("--lora", type=Path, help="LoRA .safetensors file or directory to merge on load")
    parser.add_argument(
        "--lora-scale", type=float, default=1.0, help="multiplier applied to LoRA metadata scale"
    )
    parser.add_argument(
        "--steps", type=int, help="override diffusion inference steps (e.g. 6 for distilled LoRA)"
    )
    skip = parser.add_mutually_exclusive_group()
    skip.add_argument("--taylor-cache", action="store_true", help="skip steps 5,8,11,14")
    skip.add_argument("--taylor-skip-steps", help="one-based, comma-separated steps")
    if serving:
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8080)
        parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    else:
        parser.add_argument("--task", choices=["t2av", "i2av"], default="t2av")
        inp = parser.add_mutually_exclusive_group()
        inp.add_argument("--prompt")
        inp.add_argument("--requests-json", type=Path, help="run a JSON array on one resident runner")
        parser.add_argument(
            "--router-stats-out", type=Path, help="write aggregated per-step router decisions"
        )
        parser.add_argument(
            "--profile-moe",
            type=Path,
            help="write per-rank MoE stage timings and padding ratios to JSON",
        )
        parser.add_argument("--output", default="magi2.mp4")
    parser.add_argument("--resident-moe-layers", type=int, help="stream profiles only, 0 to 36")
    parser.add_argument(
        "--verify", action="store_true", help="read and hash every kit shard before starting workers"
    )
    parser.add_argument("--expected-manifest", type=Path, help="trusted manifest from a portable bundle")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--activation", choices=["fp8", "bf16"], help="override INT4 activation precision"
    )
    parser.add_argument(
        "--sage",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="MATE SageAttention including non-aligned sequence tails (use --no-sage to disable profile default)",
    )
    parser.add_argument(
        "--sparse-attn",
        choices=list(SPARSE_MODES),
        default=None,
        help="MP31 Block-Sparse Attention mode: off, bsa (dynamic top-k), bsa-full (all blocks)",
    )
    parser.add_argument(
        "--sparse-keep-ratio",
        type=float,
        default=None,
        help="fraction of KV blocks kept in --sparse-attn bsa mode (default 0.25)",
    )
    parser.add_argument(
        "--sparse-dense-steps",
        default=None,
        help="first,last dense boundary steps for sparse attention schedule (default 2,2)",
    )
    parser.add_argument(
        "--no-mate-moe", action="store_true", help="prefer Triton W4 or DeepGEMM over MATE"
    )
    parser.add_argument("--no-bucket-dense", action="store_true", help="use one all-gather per tensor")
    parser.add_argument("--no-native", action="store_true", help="skip mcc and use Triton epilogues")
    parser.add_argument("--no-fused-moe", action="store_true", help="use the eager expert epilogues")
    parser.add_argument("--reference", action="store_true", help="use TorchBackend for routed experts")
    if not serving:
        parser.add_argument("extra", nargs="...", help="additional LightX2V options after --")


def run(args):
    profile = load_profile(args.profile)
    if args.resident_moe_layers is not None:
        if not profile.get("stream_offload") or not 0 <= args.resident_moe_layers <= 36:
            raise ValueError("--resident-moe-layers requires a stream profile and an integer in [0, 36]")
        profile["resident_moe_layers"] = args.resident_moe_layers
    variant = args.variant
    if args.base and (args.base / "manifest.json").is_file():
        state = json.loads((args.base / "manifest.json").read_text())
        if not state["complete"] or (variant and variant != state["recipe"]["policy"]):
            raise ValueError("incomplete or mismatched variant")
        variant = state["recipe"]["policy"]
    if variant:
        select_variant(profile, variant, explicit_resident=args.resident_moe_layers is not None)
    if args.activation:
        if profile["routed_experts"] not in ("int4_g128", "mixed_int4_fp8"):
            raise ValueError("--activation applies only to INT4 banks")
        profile["activation"] = args.activation
    sparse_mode = normalize_sparse_mode(
        args.sparse_attn if args.sparse_attn is not None else profile.get("sparse_attn", "off")
    )
    keep_ratio = (
        args.sparse_keep_ratio
        if args.sparse_keep_ratio is not None
        else float(profile.get("sparse_keep_ratio", 0.25))
    )
    dense_first, dense_last = parse_dense_steps(
        args.sparse_dense_steps
        if args.sparse_dense_steps is not None
        else profile.get("sparse_dense_steps", (2, 2))
    )
    sage = bool(args.sage) if args.sage is not None else bool(profile.get("sage", False))
    musa = profile["backend"] == "musa_mp31"
    if sage and not musa:
        raise ValueError("--sage requires MUSA")
    if sparse_mode != "off" and not musa:
        raise ValueError("--sparse-attn requires MUSA")
    if profile["policy"] == "full-fp8-channel" and (
        sage or sparse_mode != "off" or args.reference or args.no_mate_moe
    ):
        raise ValueError("full-fp8-channel uses the native LightX2V backend")
    profile.update(
        reference=args.reference,
        sage=sage,
        sparse_attn=sparse_mode,
        sparse_keep_ratio=keep_ratio,
        sparse_dense_steps=[dense_first, dense_last],
        prefer_mate=not args.no_mate_moe,
    )
    SparseAttnConfig.from_profile(profile)
    profile["native"] = not args.no_native and musa
    profile["bucket_dense"] = (
        musa
        and profile["dense_weight_sharding"]
        and profile["world_size"] > 4
        and not args.no_bucket_dense
    )
    profile["fused_moe"] = (
        musa
        and profile["routed_experts"] != "fp8_e4m3_channel"
        and profile["activation"] == "fp8"
        and not (args.no_fused_moe or args.reference or args.no_mate_moe)
    )
    cfg = deployment(profile, args.model_path, args.base, args.text_encoder)
    base = Path(cfg["base_ckpt"])
    if (
        (base / "manifest.json").is_file()
        or args.verify
        or not args.dry_run
        and (args.expected_manifest or profile["policy"].startswith("experts-"))
    ):
        state = verify_directory(base, full=args.verify, expected=args.expected_manifest)
        recipe = state["recipe"]
        profile.update(rotation=recipe["rotation"], mse_opt=recipe.get("mse_opt", False))
        if recipe["policy"] != profile["policy"]:
            raise ValueError("policy does not match checkpoint manifest")
        if recipe["hot"] and recipe["ep"] != profile["world_size"]:
            raise ValueError("EP size mismatch")
    if (
        args.text_encoder
        and (args.text_encoder / "manifest.json").is_file()
        and (
            verify_directory(args.text_encoder, full=args.verify)["recipe"]["policy"]
            != "qwen-fp8-channel"
        )
    ):
        raise ValueError("expected Qwen checkpoint")
    if not math.isfinite(args.lora_scale):
        raise ValueError("--lora-scale must be a finite number")
    if args.lora is None and args.lora_scale != 1.0:
        raise ValueError("--lora-scale requires --lora")
    lora_spec = None
    if args.lora is not None:
        lora_spec = LoraSpec.from_path(args.lora, lora_scale=args.lora_scale)
        profile["lora"] = lora_spec.summary()
    if args.steps is not None and args.steps < 1:
        raise ValueError("--steps must be a positive integer")
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    if any(x.split("=")[0] in {"--config_json", "--model_path", "--model_cls"} for x in extra):
        raise ValueError("pass kit model and config options before --")
    extra_steps = None
    for i, value in enumerate(extra):
        if value.split("=")[0] == "--infer_steps":
            extra_steps = int(
                value.split("=", 1)[1] if "=" in value else (extra[i + 1] if i + 1 < len(extra) else "")
            )
            if extra_steps < 1:
                raise ValueError("--infer_steps must be a positive integer")
    if args.steps is not None and extra_steps is not None and args.steps != extra_steps:
        raise ValueError("conflicting --steps and --infer_steps")
    steps = (
        args.steps
        if args.steps is not None
        else (extra_steps if extra_steps is not None else taylor.DEFAULT_STEPS)
    )
    progressive = any(
        x == "--progressive_resolution"
        or (
            x.startswith("--progressive_resolution=")
            and x.split("=", 1)[1].lower() not in ("false", "0")
        )
        for x in extra
    )
    if progressive and steps != taylor.DEFAULT_STEPS:
        raise ValueError(
            f"progressive_resolution requires {taylor.DEFAULT_STEPS} steps "
            f"(incompatible with --steps != {taylor.DEFAULT_STEPS})"
        )
    if args.steps is not None:
        cfg.setdefault("request_defaults", {})["infer_steps"] = args.steps
    if args.serving:
        if not 1 <= args.port <= 65535:
            raise ValueError("expected port 1..65535")
        profile["server"] = {
            "host": args.host,
            "port": args.port,
            "output_dir": str(args.output_dir.resolve()),
            "profile": args.profile,
            "default_steps": steps,
            **({"lora": lora_spec.public_summary()} if lora_spec is not None else {}),
        }
    profile_taylor = {k: profile[k] for k in ("taylor_cache", "taylor_skip_steps") if k in profile}
    profile_default = taylor.resolve(profile_taylor, []) if profile_taylor else []
    cli_taylor = {"infer_steps": steps, "progressive_resolution": progressive}
    if args.taylor_cache:
        cli_taylor["taylor_cache"] = True
    elif args.taylor_skip_steps is not None:
        cli_taylor["taylor_skip_steps"] = args.taylor_skip_steps
    cfg["taylor_skip_steps"] = taylor.resolve(cli_taylor, profile_default)
    jobs = None
    if args.requests_json:
        from .batch import read_requests

        if extra or args.output != "magi2.mp4" or args.task != "t2av":
            raise ValueError("put task, output and request options in --requests-json")
        jobs = read_requests(args.requests_json, cfg["taylor_skip_steps"], default_steps=args.steps)
    if args.router_stats_out or args.profile_moe:
        reserved = (
            [Path(job["save_result_path"]) for job in jobs] + [args.requests_json.resolve()]
            if jobs
            else [Path(args.output).resolve()]
        )
        if args.router_stats_out:
            if not musa or profile["policy"] == "full-fp8-channel":
                raise ValueError("--router-stats-out requires a kit routed MUSA checkpoint")
            if args.router_stats_out.resolve() in reserved:
                raise ValueError("router statistics must have a separate output file")
            reserved.append(args.router_stats_out.resolve())
        if args.profile_moe:
            if not musa or profile["policy"] in ("full-fp8-channel", "experts-fp8-channel"):
                raise ValueError(
                    "--profile-moe requires a kit-managed MUSA routed checkpoint "
                    "(not full-fp8-channel or experts-fp8-channel)"
                )
            if args.profile_moe.resolve() in reserved:
                raise ValueError("MoE profile must have a separate output file")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "profile": profile,
                    "config": cfg,
                    "requests": len(jobs) if jobs else 1,
                    "router_stats": bool(args.router_stats_out),
                    "profile_moe": bool(args.profile_moe),
                },
                indent=2,
            )
        )
        return 0
    if not args.serving and not args.prompt and not jobs:
        raise ValueError("--prompt required")
    if profile["backend"] == "torch_fallback":
        raise ValueError(
            "generic-fallback is for operator/eval tests. Full generation requires a LightX2V accelerator."
        )
    env = os.environ.copy()
    env["PLATFORM"] = "musa" if profile["backend"] == "musa_mp31" else "cuda"
    with tempfile.TemporaryDirectory(prefix="magi2-") as tmp:
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(cfg))
        if jobs:
            queue = Path(tmp) / "requests.json"
            queue.write_text(json.dumps(jobs))
            profile["requests_file"] = str(queue)
        if args.router_stats_out:
            profile["stats_dir"] = tmp
        if args.profile_moe:
            profile["profile_moe_dir"] = tmp
        if args.serving:
            profile["server"]["stop_file"] = str(Path(tmp) / "stop")
        env["MAGI2_KIT_PROFILE"] = json.dumps(profile)
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={profile['world_size']}",
            "-m",
            "magi2_kit.integrations.lightx2v.launch",
            "--model_cls",
            "magi2",
            "--task",
            jobs[0]["task"] if jobs else args.task,
            "--model_path",
            str(args.model_path.resolve()),
            "--config_json",
            str(path),
            *(
                []
                if jobs or args.serving
                else [
                    "--prompt",
                    args.prompt,
                    "--save_result_path",
                    args.output,
                    *(
                        ["--infer_steps", str(args.steps)]
                        if args.steps is not None and extra_steps is None
                        else []
                    ),
                    *extra,
                ]
            ),
        ]
        if args.serving:
            from ...serve import launch

            return launch(cmd, env, profile["server"]["stop_file"])
        status = subprocess.run(cmd, env=env, check=False).returncode
        if status == 0 and args.router_stats_out:
            from .router_stats import merge_stats

            merge_stats(tmp, profile["world_size"], args.router_stats_out, len(jobs) if jobs else 1)
        if status == 0 and args.profile_moe:
            from .moe_profiler import merge_profiles

            merge_profiles(tmp, profile["world_size"], args.profile_moe)
        return status
