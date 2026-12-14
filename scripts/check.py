#!/usr/bin/env python3
"""Pure-CPU static integrity and lint gate for kern-edge model packages.

Checks:
  1. Valid TOML/JSON syntax and required fields in model.toml, precision.toml,
     kernels.toml, kern-edge.toml.example, and upstreams.json.
  2. Pinned upstream submodule commits and prebuilt artifact SHA-256 hashes.
  3. Workload TOML schema (`[[scenarios]]` matching `kern-edge bench`).
  4. `clang-format --dry-run --Werror` on `kernels/cpu/` and `kernels/cuda/`.
  5. `clang-tidy` (C11/C++17) on `kernels/cpu/` against `kern_edge_cpu_abi.h`.
  6. Read-only Python syntax check (`ast.parse`, zero `__pycache__`) across `scripts/` and `tests/`.
  7. Compiled artifact SHA-256 verification against non-empty `kernels.toml` pins (when artifacts exist).
  8. `kern-edge verify --json` on any generated manifests under `artifacts/manifests/`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any

sys.dont_write_bytecode = True
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import (  # noqa: E402
    ROOT,
    check_git_submodule,
    find_include_dir,
    find_kern_edge_bin,
    is_host_compatible_isa,
    resolve_targets,
    sha256_file,
    tomllib,
)

ALLOWED_CONFIG_TOP_KEYS = {
    "default_target",
    "gpu",
    "machine",
    "nvme_dir",
    "kew_cache_dir",
    "kew_cache",
    "weights_dir",
    "weights",
    "tokenizer_dir",
    "tokenizer",
    "kernels_dir",
    "kernels",
    "ram_budget",
    "defaults",
    "targets",
}

ALLOWED_TARGET_KEYS = {
    "gpu",
    "manifest",
    "reference",
    "kernels",
    "kernels_dir",
    "weights",
    "weights_dir",
    "draft_weights",
    "kew_cache",
    "kew_cache_dir",
    "tokenizer",
    "tokenizer_dir",
    "machine",
    "workload",
    "nvme_dir",
    "ram_budget",
}

VALID_PHASES = {"prefill", "decode", "spec_decode"}


def validate_workloads(errors: list[str]) -> None:
    wdir = ROOT / "workloads"
    if not wdir.is_dir():
        errors.append("missing workloads/ directory")
        return
    toml_files = sorted(wdir.glob("*.toml"))
    if not toml_files:
        errors.append("no workload *.toml files found under workloads/")
        return
    for wf in toml_files:
        rel = wf.relative_to(ROOT)
        try:
            doc = tomllib.loads(wf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML in {rel}: {exc}")
            continue
        scenarios = doc.get("scenarios")
        if not isinstance(scenarios, list) or not scenarios:
            errors.append(f"{rel}: missing non-empty `[[scenarios]]` array")
            continue
        for idx, sc in enumerate(scenarios):
            if not isinstance(sc, dict):
                errors.append(f"{rel}: scenario #{idx} must be a table")
                continue
            name = sc.get("name")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{rel}: scenario #{idx} missing non-empty `name`")
            phase = sc.get("phase")
            if phase not in VALID_PHASES:
                errors.append(
                    f"{rel}: scenario #{idx} (`{name}`) has invalid phase `{phase}` "
                    f"(expected one of {sorted(VALID_PHASES)})"
                )
            rows = sc.get("rows", sc.get("tokens"))
            if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
                errors.append(f"{rel}: scenario #{idx} (`{name}`) must define positive integer `rows` or `tokens`")
            for field in ("seqs", "context"):
                val = sc.get(field)
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    errors.append(f"{rel}: scenario #{idx} (`{name}`) must define positive integer `{field}`")
            weight = sc.get("weight")
            if (
                not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or weight <= 0
            ):
                errors.append(f"{rel}: scenario #{idx} (`{name}`) must define positive finite numeric `weight`")
            for opt_field, min_val in (("warmup", 0), ("iters", 1)):
                if opt_field in sc and (
                    not isinstance(sc[opt_field], int)
                    or isinstance(sc[opt_field], bool)
                    or sc[opt_field] < min_val
                ):
                    errors.append(
                        f"{rel}: scenario #{idx} (`{name}`) `{opt_field}` must be integer >= {min_val}"
                    )


def validate_example_config(errors: list[str]) -> None:
    p = ROOT / "kern-edge.toml.example"
    if not p.is_file():
        errors.append("missing kern-edge.toml.example")
        return
    try:
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid TOML in kern-edge.toml.example: {exc}")
        return
    unknown_top = set(doc.keys()) - ALLOWED_CONFIG_TOP_KEYS
    if unknown_top:
        errors.append(f"kern-edge.toml.example has unknown top-level key(s): {sorted(unknown_top)}")
    defaults = doc.get("defaults")
    if isinstance(defaults, dict):
        unknown_def = set(defaults.keys()) - ALLOWED_TARGET_KEYS
        if unknown_def:
            errors.append(f"kern-edge.toml.example [defaults] has unknown key(s): {sorted(unknown_def)}")
    targets = doc.get("targets", {})
    if isinstance(targets, dict):
        for tname, tcfg in targets.items():
            if not isinstance(tcfg, dict):
                errors.append(f"kern-edge.toml.example [targets.{tname}] must be a table")
                continue
            unknown_t = set(tcfg.keys()) - ALLOWED_TARGET_KEYS
            if unknown_t:
                errors.append(f"kern-edge.toml.example [targets.{tname}] has unknown key(s): {sorted(unknown_t)}")


def _expected_pin(spec: dict[str, Any], key: str) -> str:
    raw = spec.get("sha256")
    if isinstance(raw, dict):
        return str(raw.get(key, "")).strip()
    return str(raw or "").strip()


def validate_compiled_artifact_pins(kcfg: dict[str, Any], errors: list[str]) -> None:
    kroot = ROOT / "artifacts" / "kernels"
    if not kroot.is_dir():
        return
    for triple_dir in sorted(p for p in kroot.iterdir() if p.is_dir() and "-" in p.name):
        gpu_arch, cpu_isa = triple_dir.name.split("-", 1)
        for mod_name, spec in kcfg.get("cuda_kernels", {}).items():
            want = _expected_pin(spec, gpu_arch)
            art = triple_dir / f"{mod_name}.cubin"
            if want and art.is_file():
                actual = sha256_file(art)
                if actual != want:
                    errors.append(
                        f"compiled CUDA artifact {art.relative_to(ROOT)} SHA-256 mismatch: "
                        f"expected {want}, got {actual}"
                    )
        for mod_name, spec in kcfg.get("cpu_kernels", {}).items():
            want = _expected_pin(spec, cpu_isa)
            art = triple_dir / f"{mod_name}.so"
            if want and art.is_file():
                actual = sha256_file(art)
                if actual != want:
                    errors.append(
                        f"compiled CPU artifact {art.relative_to(ROOT)} SHA-256 mismatch: "
                        f"expected {want}, got {actual}"
                    )


def _filter_clang_tidy_flags(extra_flags: list[Any]) -> list[str]:
    out: list[str] = []
    tokens = [str(fl) for fl in extra_flags]
    i = 0
    while i < len(tokens):
        fl = tokens[i]
        if fl in ("-L", "-l", "-Xlinker"):
            i += 2
            continue
        if fl == "-shared" or fl.startswith(("-Wl,", "-l", "-L", "-Xlinker=")):
            i += 1
            continue
        out.append(fl)
        i += 1
    return out


def run_clang_checks(
    errors: list[str],
    strict_lint: bool,
    include_dir: Path | None,
    kcfg: dict[str, Any],
    cpu_isa: str,
) -> None:
    cpu_dir = ROOT / "kernels" / "cpu"
    cpu_sources = (
        sorted(
            {
                p
                for pat in ("*.c", "*.cc", "*.cpp", "*.cxx", "*.h", "*.hpp", "*.hh", "*.hxx")
                for p in cpu_dir.rglob(pat)
                if p.is_file()
            }
        )
        if cpu_dir.is_dir()
        else []
    )
    cuda_dir = ROOT / "kernels" / "cuda"
    cuda_sources = (
        sorted(
            {
                p
                for pat in ("*.cu", "*.cuh")
                for p in cuda_dir.rglob(pat)
                if p.is_file()
            }
        )
        if cuda_dir.is_dir()
        else []
    )

    fmt_targets = cpu_sources + cuda_sources
    clang_format = shutil.which("clang-format")
    if fmt_targets:
        if clang_format:
            proc = subprocess.run(
                [clang_format, "--dry-run", "--Werror", *[str(p) for p in fmt_targets]],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                errors.append(f"clang-format failed:\n{proc.stderr.strip()}")
        elif strict_lint:
            errors.append("`clang-format` not found on PATH (--strict-lint)")

    raw_isa_flags = [str(f) for f in kcfg.get("cpu_flags", {}).get("isa", {}).get(cpu_isa, [])]
    if raw_isa_flags and not is_host_compatible_isa(cpu_isa):
        print(
            f"WARNING: skipping cross-arch ISA flags for `{cpu_isa}` on host `{platform.machine()}` during clang-tidy",
            file=sys.stderr,
        )
        isa_flags: list[str] = []
    else:
        isa_flags = raw_isa_flags

    # Build per-spec tidy tasks so multiple [cpu_kernels.*] sharing one source with
    # different defines/flags are all checked, plus any undeclared CPU translation units.
    tidy_tasks: list[tuple[str, Path, dict[str, Any]]] = []
    declared_resolved: set[Path] = set()
    for mod_name, spec in kcfg.get("cpu_kernels", {}).items():
        rel_src = spec.get("source")
        if not rel_src:
            continue
        src = ROOT / str(rel_src)
        if src.is_file() and src.suffix.lower() in {".c", ".cc", ".cpp", ".cxx"}:
            declared_resolved.add(src.resolve())
            tidy_tasks.append((mod_name, src, spec))

    for src in cpu_sources:
        if src.suffix.lower() in {".c", ".cc", ".cpp", ".cxx"} and src.resolve() not in declared_resolved:
            tidy_tasks.append((str(src.relative_to(ROOT)), src, {}))

    clang_tidy = shutil.which("clang-tidy")
    if tidy_tasks:
        if clang_tidy and include_dir is not None:
            for label, src, spec in tidy_tasks:
                is_cpp = src.suffix.lower() in {".cpp", ".cc", ".cxx"}
                std_flag = "-std=c++17" if is_cpp else "-std=c11"
                compile_flags: list[str] = [std_flag, *isa_flags]
                compile_flags.extend(_filter_clang_tidy_flags(spec.get("extra_flags", [])))
                for define in spec.get("defines", []):
                    compile_flags.append(f"-D{define}")
                compile_flags.append(f"-I{include_dir}")
                for inc in spec.get("includes", []):
                    compile_flags.append(f"-I{inc}")
                proc = subprocess.run(
                    [clang_tidy, str(src), "--", *compile_flags],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    errors.append(
                        f"clang-tidy failed on `{label}` ({src.relative_to(ROOT)}):\n"
                        f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
                    )
        elif strict_lint:
            if not clang_tidy:
                errors.append("`clang-tidy` not found on PATH (--strict-lint)")
            if include_dir is None:
                errors.append("`kern_edge_cpu_abi.h` not found for clang-tidy (--strict-lint)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU static checks for kern-edge model repo.")
    ap.add_argument("--strict-lint", action="store_true", help="Fail if clang-format/clang-tidy tools are missing")
    ap.add_argument("--include-dir", default="", help="Directory containing kern_edge_cpu_abi.h")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml passed to kern-edge verify")
    ap.add_argument("--cpu-isa", default="", help="Optional host CPU ISA tier for clang-tidy flags")
    args = ap.parse_args()

    errors: list[str] = []

    parsed_toml: dict[str, dict[str, Any]] = {}
    for rel in ("model.toml", "precision.toml", "kernels.toml"):
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"missing required config: {rel}")
            continue
        try:
            parsed_toml[rel] = tomllib.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML in {rel}: {exc}")

    # Validate kernel source files declared in kernels.toml
    kcfg = parsed_toml.get("kernels.toml", {})
    for section in ("cuda_kernels", "cpu_kernels"):
        for mod_name, spec in kcfg.get(section, {}).items():
            src = spec.get("source")
            if not src or not (ROOT / src).is_file():
                errors.append(f"kernels.toml [{section}.{mod_name}]: missing source file `{src}`")

    # Validate upstreams.json provenance & original_sha256 if non-empty
    upstreams_path = ROOT / "upstreams.json"
    if not upstreams_path.is_file():
        errors.append("missing upstreams.json")
    else:
        try:
            upstreams = json.loads(upstreams_path.read_text(encoding="utf-8"))
            if not isinstance(upstreams, dict):
                errors.append("upstreams.json must be a JSON object")
            else:
                for rel_file, meta in upstreams.items():
                    fp = ROOT / rel_file
                    if not fp.is_file():
                        errors.append(f"upstreams.json references missing file `{rel_file}`")
                        continue
                    if isinstance(meta, dict):
                        orig_sha = meta.get("original_sha256", "")
                        if orig_sha and not meta.get("adaptation"):
                            actual = sha256_file(fp)
                            if actual != orig_sha:
                                errors.append(
                                    f"upstreams.json `{rel_file}` SHA-256 differs from original_sha256 "
                                    "without an `adaptation` note"
                                )
        except Exception as exc:
            errors.append(f"invalid upstreams.json: {exc}")

    # Validate pinned git submodules and prebuilt artifacts
    for name, info in kcfg.get("upstreams", {}).items():
        rel = info.get("path")
        rev = info.get("revision")
        if rel and rev:
            err = check_git_submodule(ROOT / str(rel), str(rev), str(name))
            if err:
                errors.append(err)

    for name, info in kcfg.get("prebuilt", {}).items():
        p = ROOT / info.get("path", "")
        if not p.is_file():
            errors.append(f"missing prebuilt artifact `{name}`: {info.get('path')}")
        elif info.get("sha256") and sha256_file(p) != info["sha256"]:
            errors.append(f"prebuilt artifact `{name}` SHA-256 mismatch")

    validate_compiled_artifact_pins(kcfg, errors)
    validate_workloads(errors)
    validate_example_config(errors)

    try:
        _, cpu_isa = resolve_targets(
            machine_path=args.machine,
            cpu_isa_arg=args.cpu_isa,
            model_cfg=parsed_toml.get("model.toml", {}),
            need_gpu=False,
        )
    except SystemExit as exc:
        errors.append(str(exc))
        cpu_isa = "scalar"

    include_dir = find_include_dir(args.include_dir)
    if args.include_dir and include_dir is None:
        errors.append(f"explicit `--include-dir` does not contain `kern_edge_cpu_abi.h`: {args.include_dir}")
    run_clang_checks(errors, args.strict_lint, include_dir, kcfg, cpu_isa)

    # Read-only Python syntax check across scripts/ and tests/ (creates zero __pycache__)
    for sub in ("scripts", "tests"):
        target_dir = ROOT / sub
        if target_dir.is_dir():
            for py_file in sorted(target_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                try:
                    ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                except SyntaxError as exc:
                    errors.append(f"python syntax error in {py_file.relative_to(ROOT)}: {exc}")

    # Verify any generated manifests under artifacts/manifests/ (isolated from CWD kern-edge.toml)
    manifests_dir = ROOT / "artifacts" / "manifests"
    if manifests_dir.is_dir():
        manifests = sorted(manifests_dir.rglob("*.json"))
        if manifests:
            try:
                kern_edge = find_kern_edge_bin(args.kern_edge_bin)
            except SystemExit as exc:
                errors.append(str(exc))
                kern_edge = None
            if kern_edge is None:
                if not args.kern_edge_bin:
                    errors.append(
                        "generated manifests exist under artifacts/manifests/ but `kern-edge` binary was not found"
                    )
            else:
                eff_machine: Path | None = None
                if args.machine is not None:
                    if args.machine.is_file():
                        eff_machine = args.machine.resolve()
                elif (ROOT / "machine.toml").is_file():
                    eff_machine = (ROOT / "machine.toml").resolve()

                with tempfile.TemporaryDirectory(prefix="kern-edge-verify-") as tmpdir:
                    for mf in manifests:
                        triple_dir = mf.parent.name
                        kdir = ROOT / "artifacts" / "kernels" / triple_dir
                        cmd = [str(kern_edge), "verify", str(mf.resolve()), "--json"]
                        if kdir.is_dir():
                            cmd.extend(["--kernels", str(kdir.resolve())])
                        if eff_machine is not None:
                            cmd.extend(["--machine", str(eff_machine)])
                        proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True)
                        if proc.returncode != 0:
                            errors.append(
                                f"kern-edge verify failed on {mf.relative_to(ROOT)}:\n"
                                f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
                            )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        raise SystemExit(1)

    print("check.py: OK")


if __name__ == "__main__":
    main()
