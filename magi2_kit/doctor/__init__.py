"""Report local hardware, dependencies and suggested inference profile."""

import json
import sys
from contextlib import redirect_stdout

from .probes import diagnose


def add_arguments(parser):
    parser.add_argument("--json", action="store_true", help="print machine-readable diagnostics")
    parser.add_argument(
        "--goal",
        choices=("quality", "fast", "long", "balanced", "stream"),
        default="quality",
        help="preferred S5000 profile, stream selects one or two GPUs",
    )
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--workspace-dir", default="/workspace")
    parser.add_argument(
        "--speed-check",
        action="store_true",
        help="write, sync and read a temporary 16 MiB file in each existing directory",
    )


def _size(n):
    if n is None:
        return "unknown"
    if isinstance(n, str):
        return n
    return f"{n / 2**30:.2f} GiB" if n >= 2**30 else f"{n:,} B"


def _human(report):
    host = report["host"]
    print(f"Python {host['python']} on {host['platform']}")
    print(f"RAM {_size(host['ram_total_bytes'])} total, {_size(host['ram_available_bytes'])} available")
    print(f"memlock {_size(host['memlock_soft_bytes'])} soft, {_size(host['memlock_hard_bytes'])} hard")
    pin = report["pin_memory"]
    print("pin_memory", "available" if pin["available"] else "unavailable", pin.get("error", ""))
    for name, pkg in report["packages"].items():
        print(name, (pkg["version"] or "found") if pkg["found"] else "not found")
    print("Backend", report["backend"].upper())
    for d in report["devices"]:
        print(
            f"  [{d['index']}] {d['name'] or 'unknown'} {d['arch'] or 'unknown arch'} | "
            f"VRAM {_size(d['vram_free_bytes'])} free / {_size(d['vram_total_bytes'])} total"
        )
    gmi = report["mthreads-gmi"]
    print("mthreads-gmi", gmi["path"] or "not found")
    if gmi["path"]:
        print(gmi.get("error") or gmi["output"])
    for disk in report["storage"]:
        print(f"{disk['path']}  {_size(disk['free_bytes'])} free")
        if "error" in disk:
            print(" ", disk["error"])
        if "write_mib_s" in disk:
            print(
                f"  {disk['write_mib_s']:.1f} MiB/s synced write, "
                f"{disk['read_mib_s']:.1f} MiB/s buffered read (may be cached)"
            )
    for warning in report["warnings"]:
        print("Warning", warning)
    print("Recommended profile", report["recommended_profile"])


def run(args):
    # Optional runtime imports can print startup banners.
    with redirect_stdout(sys.stderr):
        report = diagnose(
            goal=args.goal,
            data_dir=args.data_dir,
            workspace_dir=args.workspace_dir,
            speed_check=args.speed_check,
        )
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        _human(report)
    return 0
