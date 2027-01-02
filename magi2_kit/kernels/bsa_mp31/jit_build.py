"""Process-safe mcc JIT compiler and SHA-256 cache for forward-only bsa_mp31."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import shutil
import site
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

CSRC_DIR = Path(__file__).resolve().parent / "csrc"

_MUTLASS_HASH_HEADERS = (
    Path("mutlass/version.h"),
    Path("mutlass/mutlass.h"),
    Path("mute/arch/mma_mp31_sqmma.hpp"),
    Path("mute/arch/copy_mp31_tme.hpp"),
)

BASE_FLAGS = (
    "-std=c++17",
    "-fPIC",
    "-shared",
    "--offload-arch=mp_31",
    "-Od3",
    "-O2",
    "-DNDEBUG",
    "-fmusa-flush-denormals-to-zero",
    "-fno-strict-aliasing",
    "-fno-signed-zeros",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
)


def find_mcc() -> Optional[str]:
    env_mcc = os.environ.get("BSA_MP31_MCC") or os.environ.get("MCC")
    if env_mcc and Path(env_mcc).is_file():
        return env_mcc
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    candidate = musa_home / "bin" / "mcc"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("mcc")


def find_mutlass_include() -> Path:
    env_dir = os.environ.get("MUTLASS_INCLUDE_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    candidates = [
        Path("/usr/local/musa/include"),
        Path("/opt/mutlass/include"),
        Path("/usr/local/include/mutlass"),
    ]
    site_dirs = list(sys.path)
    if hasattr(site, "getsitepackages"):
        try:
            site_dirs.extend(site.getsitepackages())
        except Exception:
            pass
    for sp in site_dirs:
        if not sp:
            continue
        base = Path(sp)
        candidates.append(base / "mate" / "data" / "mutlass" / "include")
        candidates.append(base / "tilelang" / "3rdparty" / "mutlass" / "include")
    for pkg_name, rel in (
        ("mate", Path("data/mutlass/include")),
        ("tilelang", Path("3rdparty/mutlass/include")),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.origin:
                candidates.append(Path(spec.origin).resolve().parent / rel)
        except Exception:
            pass
    for c in candidates:
        if (c / "mute" / "arch" / "mma_mp31_sqmma.hpp").is_file():
            return c
    raise FileNotFoundError(
        "Could not locate MUTLASS/MuTe headers (mute/arch/mma_mp31_sqmma.hpp). "
        "Set MUTLASS_INCLUDE_DIR=/path/to/mutlass/include."
    )


def get_cache_dir() -> Path:
    override = os.environ.get("BSA_MP31_CACHE_DIR")
    if override:
        base = Path(override)
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "magi2_kit" / "bsa_mp31"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    return base


def _mutlass_header_files(inc: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for rel in _MUTLASS_HASH_HEADERS:
        p = inc / rel
        if p.is_file():
            found.append((rel.as_posix(), p))
    return found


def _hash_build(
    sources: Sequence[Path],
    headers: Sequence[Path],
    flags: Sequence[str],
    compiler: Path,
    extra_hashed_files: Sequence[tuple[str, Path]] = (),
) -> str:
    h = hashlib.sha256()
    resolved = compiler.resolve()
    stat = resolved.stat()
    h.update(repr((str(resolved), stat.st_size, stat.st_mtime_ns, tuple(flags))).encode())
    h.update(b"\0")
    for p in (*sources, *headers):
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    for label, p in extra_hashed_files:
        h.update(label.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def build(
    name: str,
    sources: Sequence[str | Path],
    compiler: str | Path,
    cache: Path,
    *,
    headers: Sequence[str | Path] = ("bsa_common.muh",),
    extra_flags: Sequence[str] = (),
    use_mutlass: bool = True,
    mutlass_include: Optional[Path] = None,
    force_rebuild: bool = False,
) -> Path:
    """Compile MUSA sources into a process-safe SHA-256 cached shared object."""
    import fcntl

    src_paths = [(CSRC_DIR / s if not Path(s).is_absolute() else Path(s)) for s in sources]
    hdr_paths = [(CSRC_DIR / h if not Path(h).is_absolute() else Path(h)) for h in headers]
    hdr_paths = [p for p in hdr_paths if p.is_file()]

    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    flags = [
        *BASE_FLAGS,
        f"-I{CSRC_DIR}",
        f"-I{musa_home}/include",
        f"-L{musa_home}/lib",
        "-lmusa",
        "-lmusart",
    ]
    extra_hashed: list[tuple[str, Path]] = []
    if use_mutlass:
        inc = mutlass_include if mutlass_include is not None else find_mutlass_include()
        flags.append(f"-I{inc}")
        extra_hashed = _mutlass_header_files(inc)
    flags.extend(extra_flags)

    compiler_path = Path(compiler)
    digest = _hash_build(src_paths, hdr_paths, flags, compiler_path, extra_hashed_files=extra_hashed)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = cache / f"{name}_{digest}.so"

    with (cache / f"{name}_{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if force_rebuild or not dest.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                tmp_so = Path(tmp) / f"{name}.so"
                cmd = [str(compiler_path), *(str(p) for p in src_paths), *flags, "-o", str(tmp_so)]
                res = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=300,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"mcc compilation failed for {name}:\nCMD: {cmd}\nOUTPUT:\n{res.stdout[-2000:]}"
                    )
                tmp_so.replace(dest)
    return dest


def compile_and_load(
    name: str,
    sources: Sequence[str | Path],
    *,
    headers: Sequence[str | Path] = ("bsa_common.muh",),
    extra_flags: Sequence[str] = (),
    use_mutlass: bool = True,
) -> ctypes.CDLL:
    compiler = find_mcc()
    if compiler is None:
        raise FileNotFoundError("mcc compiler not found in BSA_MP31_MCC, MCC, MUSA_HOME, or PATH")
    cache = get_cache_dir()
    so_path = build(
        name,
        sources,
        compiler,
        cache,
        headers=headers,
        extra_flags=extra_flags,
        use_mutlass=use_mutlass,
    )
    try:
        return ctypes.CDLL(str(so_path))
    except OSError:
        so_path = build(
            name,
            sources,
            compiler,
            cache,
            headers=headers,
            extra_flags=extra_flags,
            use_mutlass=use_mutlass,
            force_rebuild=True,
        )
        return ctypes.CDLL(str(so_path))
