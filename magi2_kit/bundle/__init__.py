"""Export portable source, launchers and checkpoint manifests without weight payloads."""

import shutil
import tempfile
from pathlib import Path

from .. import __version__
from ..checkpoint.manifest import atomic_json, sha256, verify_directory
from ..integrations.lightx2v import load_profile, select_variant


def add_arguments(parser):
    cmd = parser.add_subparsers(required=True).add_parser("export")
    cmd.add_argument("--profile", required=True)
    cmd.add_argument("--weights", type=Path, help="converted directory containing manifest.json")
    cmd.add_argument("--output", type=Path)


def export(profile, output, weights=None):
    cfg = load_profile(profile)
    if output.exists():
        raise FileExistsError(output)
    src = Path(__file__).resolve().parents[1]
    if output.resolve().is_relative_to(src):
        raise ValueError("bundle destination must be outside the Python package")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp) / "bundle"
        kit = out / "magi2_kit"
        for file in (*src.rglob("*.py"), *src.rglob("*.mu"), *src.rglob("*.muh"), *src.rglob("*.html")):
            dest = kit / file.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
        for folder in ("profiles", "licenses"):
            shutil.copytree(src / folder, kit / folder)
        bsa_notice = src / "kernels" / "bsa_mp31" / "NOTICE"
        if bsa_notice.is_file():
            dest_notice = kit / "kernels" / "bsa_mp31" / "NOTICE"
            dest_notice.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bsa_notice, dest_notice)
        shutil.copyfile(src / "eval" / "README.md", kit / "eval" / "README.md")
        shutil.copytree(src / "examples", out / "examples")
        (out / "weights").mkdir()
        if weights:
            state = verify_directory(weights)
            if not state["complete"] or state["recipe"]["policy"] == "qwen-fp8-channel":
                raise ValueError("supply a completed DiT checkpoint")
            select_variant(cfg, state["recipe"]["policy"])
            if state["recipe"]["hot"] and state["recipe"]["ep"] != cfg["world_size"]:
                raise ValueError("EP size mismatch")
            for name in ("manifest.json", "model.safetensors.index.json", "MODIFICATIONS.md"):
                shutil.copyfile(weights / name, out / "weights" / name)
        else:
            atomic_json(
                out / "weights" / "manifest.json",
                {"policy": cfg["policy"], "profile": profile, "complete": False},
            )
        for name in ("LICENSE", "NOTICE"):
            license_file = weights / name if weights else None
            shutil.copyfile(
                license_file
                if license_file and license_file.exists()
                else src / "licenses" / "MAGI-2" / name,
                out / name,
            )
        variant = (
            " --variant " + cfg["policy"] + ' --expected-manifest "$root/weights/manifest.json"'
            if weights
            else ""
        )
        for name, command in [
            ("infer", "infer --profile " + profile + variant),
            ("serve", "serve --profile " + profile + variant),
            ("doctor", "doctor"),
            ("kit", ""),
        ]:
            script = out / (name + ".sh")
            script.write_text(
                '#!/bin/sh\nset -eu\nroot=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\nexport PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"\nexec "${PYTHON:-python3}" -m magi2_kit.cli '
                + command
                + ' "$@"\n'
            )
            script.chmod(0o755)
        (out / "README.txt").write_text(
            f"magi2-kit {__version__} for {profile}\n"
            "Use your accelerator PyTorch environment with numpy, PyYAML, safetensors>=0.8 and LightX2V ddc71f14 on PYTHONPATH.\n"
            "Run ./doctor.sh, then ./infer.sh --model-path PATH --prompt TEXT. Copy weights separately.\n"
            "Pass --base DIR to override the default variant. LICENSE and NOTICE apply to MAGI-2.\n"
            "Use --requests-json jobs.json instead of --prompt to run a queue. Each job needs prompt and output.\n"
            "Run ./serve.sh --model-path PATH --base DIR for the local UI at http://127.0.0.1:8080. No authentication.\n"
            "See examples/720p-fast.json for --requests-json and examples/serve.json for POST /api/jobs.\n"
            "Use --router-stats-out routes.json with a kit-managed MUSA variant.\n"
            + (
                "Set --base to the existing FP4 G32 variant. Try --resident-moe-layers N to tune memory.\n"
                if cfg.get("stream_offload")
                else ""
            )
        )
        atomic_json(
            out / "checksums.json",
            {str(f.relative_to(out)): sha256(f) for f in sorted(out.rglob("*")) if f.is_file()},
        )
        out.rename(output)
    return output


def run(args):
    print(export(args.profile, args.output or Path("bundle-" + args.profile), args.weights))
    return 0
