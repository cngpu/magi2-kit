"""Compare recorded fixtures without loading a model."""

import json
import math
from pathlib import Path


def add_arguments(parser):
    compare = parser.add_subparsers(required=True).add_parser(
        "compare", help="compare matched .safetensors or .npz fixtures"
    )
    compare.add_argument("--teacher", required=True, type=Path)
    compare.add_argument("--candidate", required=True, type=Path)
    compare.add_argument("--sample-rate", type=int, default=44100, help="audio Hz (default 44100)")
    compare.add_argument("--video-range", type=float, default=1.0, help="pixel range width (default 1)")
    compare.add_argument("--max-layer-rel-l2", type=float)
    compare.add_argument("--min-top8-agreement", type=float)
    compare.add_argument("--output", type=Path, help="also write the benchmark JSON here")


def run(args):
    from .compare import compare_files

    if args.output and args.output.resolve() in {args.teacher.resolve(), args.candidate.resolve()}:
        raise ValueError("--output cannot overwrite a fixture")
    report = compare_files(
        args.teacher, args.candidate, sample_rate=args.sample_rate, video_range=args.video_range
    )
    max_l2 = args.max_layer_rel_l2
    min_top8 = args.min_top8_agreement
    failures = []
    if max_l2 is not None:
        if not math.isfinite(max_l2) or max_l2 < 0:
            raise ValueError("expected finite nonnegative --max-layer-rel-l2")
        measured = {
            name: row["output"]["rel_l2"] for name, row in report["layer"].items() if "output" in row
        }
        if not measured:
            raise ValueError("--max-layer-rel-l2 requires layer outputs")
        failures.extend(
            f"layer.{name}.rel_l2" for name, v in measured.items() if v is None or v > max_l2
        )
    if min_top8 is not None:
        if not 0 <= min_top8 <= 1:
            raise ValueError("--min-top8-agreement must be in [0, 1]")
        measured = {
            f"{level}.{name}": row["router_logits"]["top8_agreement"]
            for level in ("operator", "layer")
            for name, row in report[level].items()
            if "router_logits" in row
        }
        if not measured:
            raise ValueError("--min-top8-agreement requires router scores")
        failures.extend(
            f"{name}.top8_agreement" for name, v in measured.items() if v is None or v < min_top8
        )
    if max_l2 is not None or min_top8 is not None:
        report["gates"] = dict(
            passed=not failures, failures=failures, max_layer_rel_l2=max_l2, min_top8_agreement=min_top8
        )
    result = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
    return int(bool(failures))
