#!/usr/bin/env python3
"""Emit 4-engine analytical `op_specs.json` (schema v1) for `system-roofline`.

Covers GPU VRAM, PCIe DMA/mailbox, CPU DRAM/compute, and NVMe I/O for every starter
operator in `scripts/gen.py` so roofline triage reports `0 NEEDS-SPEC`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import ROOT, load_toml  # noqa: E402


def build_base_ops(dim: int, num_layers: int) -> dict[str, dict[str, Any]]:
    """Analytical per-call 4-engine resource formulas for starter ops."""
    elem_b = 4  # f32 starter buffers
    return {
        "init_ram_weights": {
            "engine": "gpu",
            "op_class": "elementwise_write",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": num_layers * dim * 4,
            "pcie_bytes": num_layers * dim * elem_b,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "embed_step": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": "tokens * 12 + 8",
            "vram_bytes_write": f"tokens * {dim} * {elem_b} + 8",
            "flops": f"tokens * {dim} * 6",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "publish_layer": {
            "engine": "gpu",
            "op_class": "doorbell_publish",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim}",
            "pcie_bytes": f"tokens * {dim} * {elem_b} + 16",
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "shared_branch": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim} * 2",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "gpu",
            "op_class": "memop_wait",
            "dtype": "fp32",
            "launch_only": True,
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "combine_layer": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": f"2 * tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim} * 2",
            "pcie_bytes": f"tokens * {dim} * {elem_b}",
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_output": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_example_op": {
            "engine": "cpu",
            "op_class": "cpu_vector_op",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": f"(2 * tokens * {dim} + {dim}) * {elem_b}",
            "cpu_flops": f"tokens * {dim} * 2",
            "nvme_bytes": 0,
        },
    }


def eval_scenario_totals(dim: int, num_layers: int, rows: int, seqs: int) -> dict[str, dict[str, Any]]:
    """Exact per-scenario integer totals across all layers for one forward step."""
    tokens = rows * seqs
    elem_b = 4
    vec_b = tokens * dim * elem_b
    w_row_b = dim * elem_b

    return {
        "embed_step": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "per_scenario": True,
            "calls": 1,
            "launches_per_call": 1,
            "vram_bytes_read": tokens * 12 + 8,
            "vram_bytes_write": vec_b + 8,
            "flops": tokens * dim * 6,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "publish_layer": {
            "engine": "gpu",
            "op_class": "doorbell_publish",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": num_layers,
            "launches_per_call": num_layers,
            "vram_bytes_read": num_layers * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim,
            "pcie_bytes": num_layers * (vec_b + 16),
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "shared_branch": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": num_layers,
            "launches_per_call": num_layers,
            "vram_bytes_read": num_layers * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim * 2,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "gpu",
            "op_class": "memop_wait",
            "dtype": "fp32",
            "launch_only": True,
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": num_layers,
            "launches_per_call": num_layers,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": num_layers * 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "combine_layer": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "per_scenario": True,
            "calls": num_layers,
            "launches_per_call": num_layers,
            "vram_bytes_read": num_layers * 2 * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim * 2,
            "pcie_bytes": num_layers * vec_b,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_output": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "per_scenario": True,
            "calls": 1,
            "launches_per_call": 1,
            "vram_bytes_read": vec_b,
            "vram_bytes_write": vec_b,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_example_op": {
            "engine": "cpu",
            "op_class": "cpu_vector_op",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": num_layers,
            "launches_per_call": 0,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": num_layers * (2 * vec_b + w_row_b),
            "cpu_flops": num_layers * tokens * dim * 2,
            "nvme_bytes": 0,
        },
    }


def _load_workload_dims(workload_path: Path | None) -> dict[str, tuple[int, int, int]]:
    if workload_path is None or not workload_path.is_file():
        return {}
    wcfg = load_toml(workload_path)
    dims: dict[str, tuple[int, int, int]] = {}
    for sc in wcfg.get("scenarios", []):
        name = str(sc["name"])
        rows = int(sc.get("rows", sc.get("tokens", 1)))
        seqs = int(sc.get("seqs", 1))
        context = int(sc.get("context", 1))
        dims[name] = (rows, seqs, context)
    return dims


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit 4-engine op_specs.json (schema v1) for system-roofline.")
    ap.add_argument("--profile", default="default", help="Profile in model.toml (default: default)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional edge-1 manifest to cross-check op coverage")
    ap.add_argument(
        "--workload",
        type=Path,
        default=None,
        help="Workload TOML with [[scenarios]] (default: workloads/serve.toml)",
    )
    ap.add_argument("--bench", type=Path, default=None, help="Optional kern-edge bench JSON output (single or ABBA compare)")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".kern-edge" / "optimize" / "op_specs.json",
        help="Output op_specs.json path",
    )
    args = ap.parse_args()

    model_cfg = load_toml(ROOT / "model.toml")
    profiles = model_cfg.get("profiles", {})
    if args.profile not in profiles:
        avail = ", ".join(sorted(profiles))
        raise SystemExit(f"Unknown profile `{args.profile}` in model.toml (available: {avail}).")
    profile_cfg = profiles[args.profile]
    model_name = str(model_cfg.get("model", {}).get("name", "example-model"))
    dim = int(profile_cfg.get("dim", 1024))
    num_layers = int(profile_cfg.get("num_layers", 2))

    if args.manifest is not None:
        if not args.manifest.is_file():
            raise SystemExit(f"Manifest not found: {args.manifest}")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        consts = manifest.get("constants", {})
        dim = int(consts.get("DIM", dim))
        num_layers = int(consts.get("NUM_LAYERS", num_layers))
    else:
        manifest = None

    if args.bench is not None and not args.bench.is_file():
        raise SystemExit(f"Bench JSON not found: {args.bench}")
    if args.workload is not None and not args.workload.is_file():
        raise SystemExit(f"Workload TOML not found: {args.workload}")

    default_workload = ROOT / "workloads" / "serve.toml"
    eff_workload = args.workload if args.workload is not None else (default_workload if default_workload.is_file() else None)
    if args.bench is None and eff_workload is None:
        raise SystemExit(
            f"Default workload not found: {default_workload} (pass `--workload <path>` or `--bench <path>`)."
        )

    ops = build_base_ops(dim=dim, num_layers=num_layers)
    by_scenario: dict[str, dict[str, Any]] = {}
    scenario_dims: dict[str, tuple[int, int, int]] = {}

    if args.bench is not None:
        bench = json.loads(args.bench.read_text(encoding="utf-8"))
        workload_dims = _load_workload_dims(eff_workload)
        is_abba = bench.get("mode") == "abba_compare"
        for sc in bench.get("scenarios", []):
            name = str(sc["name"])
            if "rows" in sc and "seqs" in sc:
                rows = int(sc["rows"])
                seqs = int(sc["seqs"])
                context = int(sc.get("context", workload_dims.get(name, (rows, seqs, 1))[2]))
            elif name in workload_dims:
                rows, seqs, context = workload_dims[name]
            else:
                hint = (
                    " (ABBA `--compare` JSON omits `rows`/`seqs`; pass matching `--workload <workload.toml>`)"
                    if is_abba
                    else ""
                )
                raise SystemExit(
                    f"Scenario `{name}` in `{args.bench}` lacks `rows`/`seqs` and was not found in workload "
                    f"`{eff_workload}`{hint}."
                )
            by_scenario[name] = eval_scenario_totals(dim, num_layers, rows, seqs)
            scenario_dims[name] = (rows, seqs, context)
    elif eff_workload is not None:
        for name, (rows, seqs, context) in _load_workload_dims(eff_workload).items():
            by_scenario[name] = eval_scenario_totals(dim, num_layers, rows, seqs)
            scenario_dims[name] = (rows, seqs, context)

    if not by_scenario:
        raise SystemExit("No scenarios found in `--bench` JSON or `--workload` TOML.")

    if manifest is not None:
        manifest_ops = set(manifest.get("ops", {}).keys())
        missing = sorted(manifest_ops - set(ops.keys()))
        if missing:
            raise SystemExit(f"NEEDS-SPEC: manifest op(s) missing from op_specs.json: {', '.join(missing)}")

    scenarios_summary: dict[str, dict[str, Any]] = {}
    for sc_name, sc_ops in by_scenario.items():
        gpu_launches = sum(int(v["calls"]) for v in sc_ops.values() if v.get("engine") in ("gpu", "pcie", "dma"))
        rows, seqs, context = scenario_dims[sc_name]
        scenarios_summary[sc_name] = {
            "dtype": "fp32",
            "op_class": "elementwise_rw",
            "launches": gpu_launches,
            "vars": {
                "rows": rows,
                "seqs": seqs,
                "tokens": rows * seqs,
                "context": context,
            },
            "ops": [{"op": op_name, "calls": int(op_val["calls"])} for op_name, op_val in sc_ops.items()],
        }

    doc = {
        "schema_version": 1,
        "model": model_name,
        "profile": args.profile,
        "engines": ["gpu", "pcie", "cpu", "nvme"],
        "constants": {
            "DIM": dim,
            "NUM_LAYERS": num_layers,
        },
        "scenarios": scenarios_summary,
        "ops": ops,
        "patterns": {},
        "by_scenario": by_scenario,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(ops)} ops, {len(by_scenario)} scenarios, 0 NEEDS-SPEC)")


if __name__ == "__main__":
    main()
