"""Convert DiT or Qwen shards with bounded host memory."""

from pathlib import Path


def add_arguments(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--from-variant", type=Path, help="reuse a completed FP4 G32 checkpoint")
    parser.add_argument(
        "--verify-source", action="store_true", help="hash all input FP4 shards before reuse"
    )
    parser.add_argument("--output", type=Path, help="output parent, defaults to SOURCE/variants")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--profile", help="use policy and conversion defaults from a deployment profile")
    source.add_argument("--policy", action="append", help="repeat for multiple targets")
    parser.add_argument("--tile-experts", type=int, choices=range(1, 65), default=32, metavar="1..64")
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument(
        "--sensitivity", type=Path, action="append", help="repeat for disjoint EP rank files"
    )
    parser.add_argument("--top-percent", type=float, default=5.0)
    parser.add_argument("--rank-cap", type=int)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--rotation", type=int, choices=[128, 256], help="FWHT for FP4")
    parser.add_argument("--device", choices=("auto", "cpu", "musa", "cuda"), default="auto")
    parser.add_argument(
        "--mse-opt", action="store_true", help="search for minimum weight MSE in 4-bit projections"
    )
    parser.add_argument("--threads", type=int, default=4)


def run(args):
    import torch

    from .convert import convert
    from .policy import FP4_POLICIES, MIXED, POLICIES, Policy

    explicit_rotation = args.rotation
    explicit_mse = args.mse_opt
    if args.profile:
        from ..integrations.lightx2v import load_profile

        profile = load_profile(args.profile)
        args.policy = [profile["policy"]]
        args.rotation = args.rotation or profile.get("rotation")
        args.mse_opt = args.mse_opt or profile.get("mse_opt", False)
    if not set(args.policy) <= POLICIES.keys():
        raise ValueError("choose from " + ", ".join(POLICIES))
    if args.rotation and FP4_POLICIES.isdisjoint(args.policy):
        raise ValueError("--rotation requires an FP4 projection")
    if (args.layers or args.sensitivity or args.rank_cap is not None) and MIXED not in args.policy:
        raise ValueError("sensitivity and layer options require mixed policy")
    torch.set_num_threads(args.threads)
    if args.from_variant:
        from ..formats import BACKBONE
        from .overlay import overlay

        if args.policy != [BACKBONE]:
            raise ValueError("--from-variant requires the FP4 + FP8 backbone policy")
        print(
            overlay(
                args.from_variant,
                args.output,
                device=args.device,
                verify=args.verify_source,
                rotation=explicit_rotation,
                mse_opt=explicit_mse,
            )
        )
        return 0
    if args.verify_source:
        raise ValueError("--verify-source requires --from-variant")
    policies = [
        Policy(
            name,
            layers=args.layers or (),
            sensitivity=args.sensitivity,
            top_percent=args.top_percent,
            ep=args.ep,
            rank_cap=args.rank_cap,
            rotation=args.rotation if name in FP4_POLICIES else 0,
            mse_opt=args.mse_opt or None,
        )
        for name in args.policy
    ]
    for path in convert(
        args.source,
        args.output or args.source / "variants",
        policies,
        tile_experts=args.tile_experts,
        device=args.device,
    ):
        print(path)
    return 0
