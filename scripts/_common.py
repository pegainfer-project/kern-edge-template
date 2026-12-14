"""Shared stdlib-only helpers for kern-edge model repository scripts and tests.

Provides TOML loading, SHA-256 hashing, CUDA/CPU target detection and precedence
resolution (`CLI > env > machine.toml > model.toml > probe`), `kern-edge` binary
and `kern_edge_cpu_abi.h` discovery, and git submodule verification.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

X86_CPU_ISAS = frozenset(
    {
        "avx2",
        "avx_vnni",
        "avx512",
        "avx512_vnni",
        "avx512_bf16",
        "amx",
    }
)

ARM_CPU_ISAS = frozenset(
    {
        "neon",
        "bf16",
        "i8mm",
        "sve",
        "sve2",
    }
)

SUPPORTED_CPU_ISAS = frozenset({"scalar"}) | X86_CPU_ISAS | ARM_CPU_ISAS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def detect_cuda_arch(gpu_index: int = 0, *, check_env: bool = True) -> str:
    if check_env:
        env_arch = os.environ.get("KERN_EDGE_CUDA_ARCH", "").strip()
        if env_arch:
            return env_arch
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
                "-i",
                str(gpu_index),
            ],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            f"Failed to auto-detect CUDA compute capability for GPU {gpu_index} via `nvidia-smi` ({exc}); "
            "pass `--arch sm_XX`, `--machine machine.toml`, or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        ) from exc

    first = out.splitlines()[0].strip() if out else ""
    if (
        not first
        or first.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"}
        or "." not in first
    ):
        raise SystemExit(
            f"`nvidia-smi` returned unsupported compute capability `{first or '<empty>'}` for GPU {gpu_index} "
            "(common on integrated/UMA hosts); pass `--arch sm_XX`, `--machine machine.toml`, "
            "or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    major, minor = first.split(".", 1)
    if not (major.isdigit() and minor.isdigit()):
        raise SystemExit(
            f"Could not parse compute capability `{first}` from `nvidia-smi` for GPU {gpu_index}; "
            "pass `--arch sm_XX` or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    return f"sm_{major}{minor}"


def detect_cpu_isa(*, check_env: bool = True) -> str:
    if check_env:
        env_isa = os.environ.get("KERN_EDGE_CPU_ISA", "").strip()
        if env_isa:
            return env_isa

    arch = platform.machine().lower()
    cpuinfo_path = Path("/proc/cpuinfo")
    if not cpuinfo_path.is_file():
        return "scalar"
    text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")

    if arch in {"x86_64", "amd64"}:
        flags: set[str] = set()
        for line in text.splitlines():
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                break
        if "amx_tile" in flags and "amx_bf16" in flags:
            return "amx"
        for tok, isa in (
            ("avx512_bf16", "avx512_bf16"),
            ("avx512_vnni", "avx512_vnni"),
            ("avx512f", "avx512"),
            ("avx_vnni", "avx_vnni"),
            ("avx2", "avx2"),
        ):
            if tok in flags:
                return isa
        return "scalar"

    if arch in {"aarch64", "arm64"}:
        features: set[str] = set()
        for line in text.splitlines():
            if line.startswith("Features") and ":" in line:
                features = set(line.split(":", 1)[1].split())
                break
        for tok, isa in (
            ("sve2", "sve2"),
            ("sve", "sve"),
            ("i8mm", "i8mm"),
            ("bf16", "bf16"),
            ("asimd", "neon"),
            ("neon", "neon"),
        ):
            if tok in features:
                return isa
        return "scalar"

    return "scalar"


def is_host_compatible_isa(cpu_isa: str) -> bool:
    if cpu_isa == "scalar":
        return True
    arch = platform.machine().lower()
    if arch in {"x86_64", "amd64"}:
        return cpu_isa in X86_CPU_ISAS
    if arch in {"aarch64", "arm64"}:
        return cpu_isa in ARM_CPU_ISAS
    return False


def resolve_targets(
    machine_path: Path | None = None,
    arch_arg: str = "",
    cpu_isa_arg: str = "",
    gpu_index: int = 0,
    model_cfg: dict[str, Any] | None = None,
    *,
    need_gpu: bool = True,
) -> tuple[str, str]:
    """Resolve `(gpu_arch, cpu_isa)` using precedence: CLI > env > machine.toml > model.toml > probe."""
    machine_cfg: dict[str, Any] = {}
    if machine_path is not None:
        if not machine_path.is_file():
            raise SystemExit(f"Machine config not found: {machine_path}")
        try:
            machine_cfg = load_toml(machine_path)
        except Exception as exc:
            raise SystemExit(f"Invalid TOML in machine config `{machine_path}`: {exc}") from exc
    elif (ROOT / "machine.toml").is_file():
        try:
            machine_cfg = load_toml(ROOT / "machine.toml")
        except Exception as exc:
            raise SystemExit(f"Invalid TOML in `{ROOT / 'machine.toml'}`: {exc}") from exc

    if model_cfg is None:
        model_toml = ROOT / "model.toml"
        model_cfg = load_toml(model_toml) if model_toml.is_file() else {}
    model_targets = model_cfg.get("targets", {})

    env_arch = os.environ.get("KERN_EDGE_CUDA_ARCH", "").strip()
    env_isa = os.environ.get("KERN_EDGE_CPU_ISA", "").strip()

    cpu_isa = (
        cpu_isa_arg.strip()
        or env_isa
        or str(machine_cfg.get("host", {}).get("isa", "")).strip()
        or str(model_targets.get("default_cpu_isa", "")).strip()
        or detect_cpu_isa(check_env=False)
    )
    if cpu_isa not in SUPPORTED_CPU_ISAS:
        raise SystemExit(
            f"Unsupported CPU ISA `{cpu_isa}` (expected one of: {', '.join(sorted(SUPPORTED_CPU_ISAS))})."
        )

    gpu_arch = ""
    if need_gpu:
        gpu_arch = (
            arch_arg.strip()
            or env_arch
            or str(machine_cfg.get("gpu", {}).get("sm", "")).strip()
            or str(model_targets.get("default_gpu_arch", "")).strip()
            or detect_cuda_arch(gpu_index, check_env=False)
        )

    return gpu_arch, cpu_isa


def find_include_dir(explicit: str = "", *, required: bool = False) -> Path | None:
    if explicit:
        cand = Path(explicit)
        if (cand / "kern_edge_cpu_abi.h").is_file():
            return cand.resolve()
        if required:
            raise SystemExit(
                f"Explicit `--include-dir` does not contain `kern_edge_cpu_abi.h`: {explicit}"
            )
        return None

    candidates: list[Path] = []
    env_inc = os.environ.get("KERN_EDGE_INCLUDE", "").strip()
    if env_inc:
        candidates.append(Path(env_inc))
    candidates.append(ROOT / "include")
    candidates.append(ROOT.parent / "kern-edge" / "include")

    for cand in candidates:
        if (cand / "kern_edge_cpu_abi.h").is_file():
            return cand.resolve()

    if required:
        searched = ", ".join(str(c) for c in candidates)
        raise SystemExit(
            f"Could not locate `kern_edge_cpu_abi.h` (searched: {searched}). "
            "Pass `--include-dir <path>` or set `KERN_EDGE_INCLUDE`."
        )
    return None


def find_kern_edge_bin(explicit: str = "", *, required: bool = False) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"`--kern-edge-bin` not found: {explicit}")
        return p.resolve()

    env_bin = os.environ.get("KERN_EDGE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p.resolve()

    found = shutil.which("kern-edge")
    if found:
        return Path(found).resolve()

    sibling = ROOT.parent / "kern-edge" / "target" / "release" / "kern-edge"
    if sibling.is_file():
        return sibling.resolve()

    if required:
        raise SystemExit(
            "Could not locate `kern-edge` binary "
            "(set `KERN_EDGE_BIN`, pass `--kern-edge-bin`, or add to PATH)."
        )
    return None


def check_git_submodule(repo: Path, expected_rev: str, name: str) -> str | None:
    """Verify `repo` is an initialized git checkout at `expected_rev` (not parent repo HEAD)."""
    if not repo.is_dir():
        return f"missing upstream submodule `{name}` at `{repo}`"
    proc_top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if proc_top.returncode != 0 or Path(proc_top.stdout.strip()).resolve() != repo.resolve():
        return (
            f"upstream submodule `{name}` at `{repo}` is not an initialized git checkout "
            "(run `git submodule update --init --recursive`)"
        )
    proc_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if proc_head.returncode != 0:
        return f"failed to read git HEAD for submodule `{name}`: {proc_head.stderr.strip()}"
    actual = proc_head.stdout.strip()
    if actual != expected_rev:
        return f"upstream submodule `{name}` revision mismatch: expected {expected_rev}, got {actual}"
    return None
