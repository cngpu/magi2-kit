"""torchrun entry point. Import accelerator-specific modules only in the worker."""

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path


def main():
    profile = json.loads(os.environ["MAGI2_KIT_PROFILE"])
    cfg = json.loads(Path(sys.argv[sys.argv.index("--config_json") + 1]).read_text())
    if profile["backend"] == "musa_mp31":
        import torchada  # noqa: F401
    if profile.get("requests_file") or profile.get("server"):
        from functools import partial

        from .batch import batch_infer

        infer = partial(batch_infer, profile.get("requests_file"), server=profile.get("server"))
    else:
        from lightx2v.infer import main as infer

    with ExitStack() as stack:
        if profile.get("bucket_dense"):
            from lightx2v_platform.ops.magi2.dense_sharding import _ShardedBlocks

            from .dense import bucketed_dense

            stack.enter_context(bucketed_dense(_ShardedBlocks))
        return run_worker(profile, cfg, infer)


def run_worker(profile, cfg, infer):
    lora_cfg = profile.get("lora")
    lora = None
    if lora_cfg:
        from .lora import LoraAdapter

        lora = LoraAdapter(
            lora_cfg["path"],
            lora_scale=lora_cfg.get("lora_scale", lora_cfg.get("scale", 1.0)),
        )
    if profile["backend"] != "musa_mp31" or profile["policy"] == "full-fp8-channel":
        if lora is None:
            return infer()
        from lightx2v.models.networks.magi2.model import Magi2Model

        from .adapter import lora_hooks

        with lora_hooks(Magi2Model, lora):
            return infer()
    from lightx2v.models.networks.magi2 import checkpoint_io, kernels
    from lightx2v.models.networks.magi2.infer import transformer_infer
    from lightx2v.models.networks.magi2.model import Magi2Model
    from lightx2v.models.runners.magi2.magi2_runner import Magi2Runner

    from ...backends import MusaMp31Backend, TorchBackend
    from ...backends.musa_mp31.sparse_attn import SparseAttnConfig
    from ...formats import BACKBONE
    from .adapter import fp8_backbone, hooks

    state = json.loads((Path(cfg["base_ckpt"]) / "manifest.json").read_text())
    recipe = state["recipe"]
    if (
        not state["complete"]
        or recipe["policy"] != profile["policy"]
        or recipe["policy"] in ("full-fp8-channel", "qwen-fp8-channel")
    ):
        raise ValueError("expected a complete kit-managed MoE checkpoint")
    if recipe["hot"] and recipe["ep"] != profile["world_size"]:
        raise ValueError("reallocate mixed banks for the requested EP size")
    if profile["reference"]:
        backend = TorchBackend(mate_layout=profile["prefer_mate"])
    else:
        # Mixed hot banks already contain EP-local channels in interleaved order.
        from lightx2v_platform.ops.magi2.mthreads_musa.kernels import _grouped_gemm

        backend = MusaMp31Backend(
            prefer_mate=profile["prefer_mate"],
            channel_gemm_hook=_grouped_gemm,
            fused_moe=profile["fused_moe"],
            native=profile["native"],
        )
    sparse_cfg = SparseAttnConfig.from_profile(profile)
    scheduler_cls = None
    if profile.get("stats_dir") or sparse_cfg.enabled:
        from lightx2v.models.schedulers.magi2.euler_scheduler import Magi2EulerScheduler

        scheduler_cls = Magi2EulerScheduler
    pre_infer_cls = None
    if sparse_cfg.enabled:
        try:
            from lightx2v.models.networks.magi2.infer.pre_infer import Magi2PreInfer

            pre_infer_cls = Magi2PreInfer
        except ImportError:
            pre_infer_cls = None
    headroom_gib = profile.get("decode_headroom_gib")
    headroom = int(headroom_gib) * 1024**3 if headroom_gib is not None else None
    stats = None
    profiler = None
    with ExitStack() as stack:
        if recipe["policy"] == BACKBONE:
            from lightx2v.models.networks.magi2.weights.common import Magi2MultiHeadMoEWeights

            stack.enter_context(fp8_backbone(Magi2MultiHeadMoEWeights))
        if profile.get("stats_dir"):
            from .router_stats import RoutingCounters

            stats = RoutingCounters()
            stack.enter_context(stats.observe(Magi2Runner, scheduler_cls))
        if profile.get("profile_moe_dir"):
            from .moe_profiler import MoeProfiler

            profiler = MoeProfiler()
        stack.enter_context(
            hooks(
                Magi2Model,
                checkpoint_io,
                [kernels, transformer_infer],
                recipe,
                backend,
                profile["activation"] == "fp8",
                sage=profile["sage"],
                sparse_attn=sparse_cfg if sparse_cfg.enabled else None,
                runner_cls=Magi2Runner,
                scheduler_cls=scheduler_cls,
                pre_infer_cls=pre_infer_cls,
                resident=profile["resident_moe_layers"] if profile.get("stream_offload") else None,
                stats=stats,
                headroom=headroom,
                profiler=profiler,
                lora=lora,
            )
        )
        result = infer()
        if stats is not None:
            stats.save(profile["stats_dir"], int(os.environ["RANK"]), recipe["heads"])
        if profiler is not None:
            profiler.save_rank(profile["profile_moe_dir"], int(os.environ["RANK"]))
        return result


if __name__ == "__main__":
    main()
