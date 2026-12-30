"""Best-effort system probes. Keep all accelerator imports optional."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import import_module, metadata, util
from pathlib import Path

_RUNTIME_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    AssertionError,
    AttributeError,
    ValueError,
    TypeError,
)


def _packages():
    packages = {}
    for name in ("torch", "torch_musa", "torchada", "mate", "deep_gemm", "triton"):
        try:
            found = util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = sys.modules.get(name) is not None
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        packages[name] = {"found": found, "version": version}
    return packages


def _host():
    total = available = soft = hard = None
    try:
        with open("/proc/meminfo", encoding="ascii") as memory:
            values = {
                line.split()[0]: int(line.split()[1]) * 1024
                for line in memory
                if line.startswith(("MemTotal:", "MemAvailable:"))
            }
        total, available = values.get("MemTotal:"), values.get("MemAvailable:")
    except OSError:
        if hasattr(os, "sysconf"):
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        import resource

        limits = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        soft, hard = ["unlimited" if n == resource.RLIM_INFINITY else n for n in limits]
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ram_total_bytes": total,
        "ram_available_bytes": available,
        "memlock_soft_bytes": soft,
        "memlock_hard_bytes": hard,
    }


def _gmi():
    path = shutil.which("mthreads-gmi")
    if not path:
        return {"path": None}
    try:
        result = subprocess.run(
            [path], check=False, capture_output=True, text=True, errors="replace", timeout=5
        )
        return {
            "path": path,
            "returncode": result.returncode,
            "output": (result.stdout + result.stderr).strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"path": path, "error": str(exc)}


def _speed_check(path):
    """A short buffered read and a synced write, not a sustained bandwidth test."""
    block = os.urandom(1024 * 1024)
    with tempfile.TemporaryFile(dir=path) as f:
        start = time.perf_counter()
        for _ in range(16):
            f.write(block)
        f.flush()
        os.fsync(f.fileno())
        write_time = time.perf_counter() - start
        f.seek(0)
        buf = bytearray(len(block))
        start = time.perf_counter()
        while f.readinto(buf):
            pass
        read_time = time.perf_counter() - start
    return {"write_mib_s": 16 / write_time, "read_mib_s": 16 / read_time}


def _storage(path, speed_check):
    report = {"path": str(path), "free_bytes": None}
    try:
        if not Path(path).is_dir():
            raise NotADirectoryError(f"{path} is missing or not a directory")
        report["free_bytes"] = shutil.disk_usage(path).free
        if speed_check:
            report.update(_speed_check(path))
    except OSError as exc:
        report["error"] = str(exc)
    return report


def _device(runtime, backend, index, warnings):
    info = {
        "index": index,
        "name": None,
        "arch": None,
        "vram_total_bytes": None,
        "vram_free_bytes": None,
    }

    def query(method):
        fn = getattr(runtime, method, None)
        if fn:
            try:
                return fn(index)
            except _RUNTIME_ERRORS as exc:
                warnings.append(f"{backend}:{index} {method}: {exc}")
        return None

    props = query("get_device_properties")
    info["name"] = getattr(props, "name", None) or query("get_device_name")
    info["vram_total_bytes"] = getattr(props, "total_memory", None)
    memory = query("mem_get_info")
    if memory:
        info["vram_free_bytes"], info["vram_total_bytes"] = memory
    capability = query("get_device_capability")
    if not capability and hasattr(props, "major") and hasattr(props, "minor"):
        capability = (props.major, props.minor)
    if capability:
        prefix = "mp" if backend == "musa" else "sm"
        info["arch"] = f"{prefix}_{capability[0]}{capability[1]}"
    return info


def _accelerators(packages, warnings):
    try:
        torch = import_module("torch")
    except _RUNTIME_ERRORS as exc:
        warnings.append(f"torch: {exc}")
        return "cpu", [], {"available": False, "error": "torch unavailable"}
    if packages["torch_musa"]["found"]:
        try:
            import_module("torch_musa")
        except _RUNTIME_ERRORS as exc:
            warnings.append(f"torch_musa: {exc}")
    backend, devices = "cpu", []
    for name in ("musa", "cuda"):
        runtime = getattr(torch, name, None)
        try:
            if runtime is not None and runtime.is_available():
                n = runtime.device_count()
                if n:
                    devices = [_device(runtime, name, i, warnings) for i in range(n)]
                    backend = name
                    break
        except _RUNTIME_ERRORS as exc:
            warnings.append(f"{name}: {exc}")
    try:
        pinned = {"available": torch.empty(1, pin_memory=True).is_pinned()}
    except _RUNTIME_ERRORS as exc:
        pinned = {"available": False, "error": str(exc)}
    return backend, devices, pinned


def _profile(backend, devices, goal):
    if backend == "cuda" and len(devices) >= 8:
        return "cuda-8x"
    if backend == "musa":
        for n in ((2, 1) if goal == "stream" else (8, 4)):
            if len(devices) >= n and all(
                "S5000" in (d["name"] or "").upper() and d["arch"] in ("mp_31", None)
                for d in devices[:n]
            ):
                if goal == "stream":
                    return f"s5000-{n}x-stream"
                return f"s5000-8x-{goal}" if n == 8 else "s5000-4x-compact"
    return "generic-fallback"


def diagnose(*, goal="quality", data_dir="/data", workspace_dir="/workspace", speed_check=False):
    warnings = []
    packages = _packages()
    backend, devices, pinned = _accelerators(packages, warnings)
    return {
        "host": _host(),
        "packages": packages,
        "mthreads-gmi": _gmi(),
        "backend": backend,
        "devices": devices,
        "pin_memory": pinned,
        "storage": [_storage(p, speed_check) for p in (data_dir, workspace_dir)],
        "recommended_profile": _profile(backend, devices, goal),
        "warnings": warnings,
    }
