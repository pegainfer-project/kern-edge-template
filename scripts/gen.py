#!/usr/bin/env python3
"""Self-contained `edge-1` manifest generator for kern-edge model packages.

Emits a valid `schema_version: "edge-1"` manifest into:
  `artifacts/manifests/<gpu_arch>-<cpu_isa>/<profile>.json`
and optionally writes gitignored `kern-edge.toml` (`--write-config`) and validates
the output via `kern-edge verify --json` (unless `--no-verify`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import (  # noqa: E402
    ROOT,
    find_kern_edge_bin,
    load_toml,
    resolve_targets,
    tomllib,
)


class ManifestBuilder:
    """Minimal self-contained builder for `schema_version: "edge-1"` manifests."""

    def __init__(self, model_name: str) -> None:
        self.doc: dict[str, Any] = {
            "schema_version": "edge-1",
            "model": model_name,
            "constants": {},
            "calib": {},
            "arenas": {},
            "vars": {},
            "states": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "workers": {},
            "programs": {},
        }

    def set_moe(self, num_experts_per_layer: int, top_k: int) -> None:
        self.doc["moe"] = {
            "num_experts_per_layer": num_experts_per_layer,
            "top_k": top_k,
        }

    def set_chat(self, tool_parser: str = "none", reasoning_parser: str = "none") -> None:
        self.doc["chat"] = {
            "tool_parser": tool_parser,
            "reasoning_parser": reasoning_parser,
        }

    def add_constant(self, name: str, value: int | float) -> None:
        self.doc["constants"][name] = value

    def add_calib(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["calib"][name] = spec

    def add_arena(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["arenas"][name] = spec

    def add_var(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["vars"][name] = spec

    def add_state(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["states"][name] = spec

    def add_buffer(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["buffers"][name] = spec

    def add_module(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["modules"][name] = spec

    def add_op(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["ops"][name] = spec

    def add_worker(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["workers"][name] = spec

    def add_program(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["programs"][name] = spec

    def build(self) -> dict[str, Any]:
        return self.doc


def build_layer_calls(num_layers: int) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = [
        {
            "label": "embed",
            "op": "embed_step",
            "update_on": ["max_ctx", "seqs"],
            "args": [
                {"buf": "token_ids"},
                {"buf": "position"},
                {"buf": "expert_cap"},
                {"state": "expert_cache"},
                {"buf": "x_buf"},
                {"var": "tokens"},
                {"constant": "DIM"},
            ],
        }
    ]

    for layer in range(num_layers):
        prev_idx = len(calls) - 1
        pub_idx = len(calls)
        calls.append(
            {
                "label": f"l{layer}.publish",
                "op": "publish_layer",
                "lane": 0,
                "triggers_worker": "cpu_worker",
                "bypass_signals": ["mb.done"],
                "args": [
                    {"buf": "x_buf"},
                    {"buf": "gpu_out"},
                    {"buf": "mb.io_x"},
                    {"buf": "mb.done"},
                    {"buf": "mb.ready"},
                    {"u32": layer},
                    {"var": "tokens"},
                    {"constant": "DIM"},
                ],
            }
        )
        shared_idx = len(calls)
        calls.append(
            {
                "label": f"l{layer}.shared",
                "op": "shared_branch",
                "lane": 1,
                "after": [prev_idx],
                "args": [
                    {"buf": "x_buf"},
                    {"buf": "shared_out"},
                    {"u32": layer},
                    {"var": "tokens"},
                    {"constant": "DIM"},
                ],
            }
        )
        calls.append(
            {
                "label": f"l{layer}.wait_cpu",
                "op": "wait_cpu_done",
                "lane": 0,
                "after": [pub_idx],
                "args": [{"buf": "mb.done"}],
            }
        )
        calls.append(
            {
                "label": f"l{layer}.combine",
                "op": "combine_layer",
                "lane": 0,
                "after": [shared_idx],
                "args": [
                    {"buf": "gpu_out"},
                    {"buf": "mb.io_y"},
                    {"buf": "shared_out"},
                    {"buf": "x_buf"},
                    {"var": "tokens"},
                    {"constant": "DIM"},
                ],
            }
        )

    calls.append(
        {
            "label": "copy_out",
            "op": "copy_output",
            "lane": 0,
            "args": [
                {"buf": "x_buf"},
                {"buf": "out_logits"},
                {"var": "tokens"},
                {"constant": "DIM"},
            ],
        }
    )
    return calls


def generate_starter_manifest(
    model_cfg: dict[str, Any],
    profile_name: str,
    profile_cfg: dict[str, Any],
    build_index: dict[str, Any],
    num_layers_override: int | None,
) -> dict[str, Any]:
    mods = build_index.get("modules", {})
    for req in ("example_gpu", "example_cpu"):
        if req not in mods:
            raise SystemExit(
                f"Module `{req}` missing from build_index.json; run `python3 scripts/build.py` first."
            )

    model_name = str(model_cfg.get("model", {}).get("name", "example-model"))
    if num_layers_override is not None:
        if num_layers_override <= 0:
            raise SystemExit(f"`--num-layers` must be a positive integer, got {num_layers_override}.")
        num_layers = num_layers_override
    else:
        num_layers = int(profile_cfg.get("num_layers", 2))
        if num_layers <= 0:
            raise SystemExit(f"Profile `{profile_name}` has invalid num_layers={num_layers} (must be > 0).")
    dim = int(profile_cfg.get("dim", 1024))
    max_seqs = int(profile_cfg.get("max_seqs", 1))
    if max_seqs <= 0:
        raise SystemExit(f"Profile `{profile_name}` has invalid max_seqs={max_seqs} (must be > 0).")
    max_tokens = int(profile_cfg.get("max_tokens", 64))
    if max_tokens < max_seqs:
        raise SystemExit(
            f"Profile `{profile_name}` has max_tokens={max_tokens} < max_seqs={max_seqs}."
        )
    max_context = int(profile_cfg.get("max_context", 8192))

    token_buckets = sorted({b for b in (1, 2, 4, 8, 16, 32, 64, max_tokens) if 1 <= b <= max_tokens})
    ctx_buckets = sorted({b for b in (1024, 2048, 4096, 8192, max_context) if 1 <= b <= max_context})

    mb = ManifestBuilder(f"{model_name}-{profile_name}")
    mb.set_moe(num_experts_per_layer=4, top_k=1)

    mb.add_constant("DIM", dim)
    mb.add_constant("NUM_LAYERS", num_layers)

    mb.add_calib(
        "FRAC_Q16",
        {
            "dtype": "u32",
            "default": 16384,
            "min": 0,
            "max": 65536,
            "role": "offload_frac_q16",
        },
    )
    mb.add_calib(
        "CPU_WORKERS",
        {
            "dtype": "u32",
            "default": 4,
            "min": 1,
            "max": 128,
            "role": "cpu_workers",
        },
    )

    mb.add_arena("vram", {"tier": "vram_static"})
    mb.add_arena("elastic", {"tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64})
    mb.add_arena(
        "ram_pool",
        {
            "tier": "host_pinned",
            "numa": "gpu_local",
            "pin_strategy": "pin_after_fill",
            "respect_ram_budget": True,
        },
    )
    mb.add_arena("mailbox", {"tier": "host_mapped", "numa": "gpu_local", "coherent": True})

    mb.add_var(
        "tokens",
        {
            "max": max_tokens,
            "role": "total_tokens",
            "graph_mode": "bucket",
            "buckets": token_buckets,
        },
    )
    mb.add_var(
        "seqs",
        {
            "max": max_seqs,
            "role": "num_seqs",
            "graph_mode": "update_node",
        },
    )
    mb.add_var(
        "max_ctx",
        {
            "max": max_context,
            "role": "max_context",
            "graph_mode": "update_node",
            "buckets": ctx_buckets,
        },
    )

    mb.add_state(
        "expert_cache",
        {
            "arena": "elastic",
            "kind": "byte_pool",
            "min_bytes": 67108864,
            "max_bytes": 134217728,
            "shrink_tail_first": True,
        },
    )

    mb.add_buffer(
        "token_ids",
        {"arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens"},
    )
    mb.add_buffer(
        "position",
        {"arena": "vram", "dtype": "i32", "shape": ["tokens"], "kind": "input", "fill": "position"},
    )
    mb.add_buffer(
        "expert_cap",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": [1],
            "kind": "input",
            "fill": "state_capacity",
            "domain": {"capacity_of": "expert_cache"},
        },
    )
    mb.add_buffer(
        "ram.weights",
        {
            "arena": "ram_pool",
            "dtype": "f32",
            "shape": ["NUM_LAYERS", "DIM"],
            "kind": "carry",
            "preserve_on_reset": True,
        },
    )
    mb.add_buffer("x_buf", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"})
    mb.add_buffer("gpu_out", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"})
    mb.add_buffer("shared_out", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"})
    mb.add_buffer(
        "out_logits",
        {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "output", "fill": "logits"},
    )
    mb.add_buffer(
        "mb.ready",
        {
            "arena": "mailbox",
            "dtype": "u64",
            "shape": [1],
            "align": 64,
            "reset_before_exec": 0,
            "kind": "workspace",
        },
    )
    mb.add_buffer(
        "mb.done",
        {
            "arena": "mailbox",
            "dtype": "u64",
            "shape": [1],
            "align": 64,
            "reset_before_exec": 0,
            "kind": "workspace",
        },
    )
    mb.add_buffer(
        "mb.io_x",
        {"arena": "mailbox", "dtype": "f32", "shape": ["tokens", "DIM"], "align": 64, "kind": "workspace"},
    )
    mb.add_buffer(
        "mb.io_y",
        {"arena": "mailbox", "dtype": "f32", "shape": ["tokens", "DIM"], "align": 64, "kind": "workspace"},
    )

    gpu_mod = mods["example_gpu"]
    cpu_mod = mods["example_cpu"]
    mb.add_module(
        "example_gpu",
        {"target": "cubin", "source": gpu_mod["artifact_filename"], "sha256": gpu_mod["sha256"]},
    )
    mb.add_module(
        "example_cpu",
        {"target": "cpu_cabi", "source": cpu_mod["artifact_filename"], "sha256": cpu_mod["sha256"]},
    )

    total_grid = [{"ceil_div": [{"mul": ["tokens", "DIM"]}, 256]}, 1, 1]

    mb.add_op(
        "init_ram_weights",
        {
            "params": ["out buffer<f32>@ram_pool", "u32", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "init_ram_weights",
                        "grid": [{"ceil_div": [{"mul": ["NUM_LAYERS", "DIM"]}, 256]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "embed_step",
        {
            "params": [
                "in buffer<i64>@vram",
                "in buffer<i32>@vram",
                "in buffer<u64>@vram",
                "inout state@elastic",
                "out buffer<f32>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "embed_step",
                        "params": ["bytes<56>"],
                        "grid": total_grid,
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "param": 6},
                                        {"at": 48, "var": "max_ctx"},
                                        {"at": 52, "var": "seqs"},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "publish_layer",
        {
            "params": [
                "in buffer<f32>@vram",
                "out buffer<f32>@vram",
                "out buffer<f32>@mailbox",
                "out buffer<u64>@mailbox",
                "out buffer<u64>@mailbox",
                "u32",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "publish_layer",
                        "params": ["bytes<56>"],
                        "grid": [1, 1, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "param": 6},
                                        {"at": 48, "param": 7},
                                        {"at": 52, "calib": "FRAC_Q16"},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "shared_branch",
        {
            "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32", "u32", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "shared_branch",
                        "grid": total_grid,
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "wait_cpu_done",
        {
            "params": ["in buffer<u64>@mailbox"],
            "impl": {"launches": [{"entry": "memop:wait_u64_ge", "args": [{"param": 0}, {"u64": 1}]}]},
        },
    )
    mb.add_op(
        "combine_layer",
        {
            "params": [
                "in buffer<f32>@vram",
                "in buffer<f32>@mailbox",
                "in buffer<f32>@vram",
                "out buffer<f32>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "combine_layer",
                        "grid": total_grid,
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "copy_output",
        {
            "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "copy_output",
                        "grid": total_grid,
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "cpu_example_op",
        {
            "params": [
                "in buffer<f32>@ram_pool",
                "in buffer<f32>@mailbox",
                "out buffer<f32>@mailbox",
                "u64",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_cpu",
                        "entry": "kern_cpu_example_op",
                        "params": ["bytes<40>"],
                        "args": [
                            {
                                "pack": {
                                    "size": 40,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "calib": "FRAC_Q16"},
                                        {"at": 36, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )

    mb.add_worker(
        "cpu_worker",
        {
            "device": "cpu",
            "numa": "gpu_local",
            "threads": {"calib": "CPU_WORKERS"},
            "spin_budget": 32768,
            "watch": {"buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": True},
            "reads": ["ram.weights", "mb.io_x"],
            "writes": ["mb.io_y"],
            "op": "cpu_example_op",
            "args": [
                {"buf": "ram.weights"},
                {"buf": "mb.io_x"},
                {"buf": "mb.io_y"},
                {"watch_value": True},
            ],
            "signal": {"buf": "mb.done", "mode": "store_release_u64", "value": 1},
        },
    )

    mb.add_program(
        "init",
        {
            "init": True,
            "calls": [
                {
                    "label": "init_weights",
                    "op": "init_ram_weights",
                    "preserve_on_reset": True,
                    "args": [
                        {"buf": "ram.weights"},
                        {"constant": "NUM_LAYERS"},
                        {"constant": "DIM"},
                    ],
                }
            ],
        },
    )

    step_calls = build_layer_calls(num_layers)
    mb.add_program(
        "prefill",
        {
            "step": {"max_seqs": max_seqs, "tokens_per_seq": "var"},
            "graph": True,
            "active_workers": ["cpu_worker"],
            "calls": step_calls,
        },
    )
    mb.add_program(
        "decode",
        {
            "step": {"max_seqs": max_seqs, "tokens_per_seq": 1},
            "graph": True,
            "active_workers": ["cpu_worker"],
            "calls": step_calls,
        },
    )
    return mb.build()


def rel_or_abs(path: Path, base: Path = ROOT) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def _toml_key(key: str) -> str:
    if key and all(ch.isalnum() or ch in {"_", "-"} for ch in key):
        return key
    return json.dumps(key)


def _toml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    raise TypeError(f"Unsupported TOML scalar value in kern-edge.toml: {val!r}")


def _render_kern_edge_toml(doc: dict[str, Any]) -> str:
    lines = ["# Auto-generated/merged by scripts/gen.py --write-config (gitignored)."]
    top_order = (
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
    )
    top_scalars = {k: v for k, v in doc.items() if k not in {"defaults", "targets"}}
    emitted: set[str] = set()
    for key in top_order:
        if key in top_scalars:
            lines.append(f"{_toml_key(key)} = {_toml_scalar(top_scalars[key])}")
            emitted.add(key)
    for key in sorted(top_scalars):
        if key not in emitted:
            lines.append(f"{_toml_key(key)} = {_toml_scalar(top_scalars[key])}")

    target_order = (
        "gpu",
        "manifest",
        "reference",
        "kernels",
        "kernels_dir",
        "weights",
        "weights_dir",
        "draft_weights",
        "tokenizer",
        "tokenizer_dir",
        "kew_cache",
        "kew_cache_dir",
        "machine",
        "workload",
        "nvme_dir",
        "ram_budget",
    )

    def _emit_table(header: str, tbl: dict[str, Any]) -> None:
        lines.append("")
        lines.append(f"[{header}]")
        done: set[str] = set()
        for key in target_order:
            if key in tbl:
                lines.append(f"{_toml_key(key)} = {_toml_scalar(tbl[key])}")
                done.add(key)
        for key in sorted(tbl):
            if key not in done:
                lines.append(f"{_toml_key(key)} = {_toml_scalar(tbl[key])}")

    defaults = doc.get("defaults")
    if isinstance(defaults, dict) and defaults:
        _emit_table("defaults", defaults)

    targets = doc.get("targets", {})
    if isinstance(targets, dict):
        for tname in sorted(targets):
            tcfg = targets[tname]
            if isinstance(tcfg, dict):
                _emit_table(f"targets.{_toml_key(tname)}", tcfg)

    rendered = "\n".join(lines) + "\n"
    tomllib.loads(rendered)
    return rendered


def write_kern_edge_toml(
    manifest_out: Path,
    kernels_dir: Path,
    profile_name: str,
    profile_cfg: dict[str, Any],
    machine_path: Path | None,
    checkpoint: Path | None,
    draft_weights: Path | None = None,
    kew_cache: Path | None = None,
    nvme_dir: Path | None = None,
    cfg_path: Path | None = None,
) -> Path:
    target_cfg_path = cfg_path if cfg_path is not None else (ROOT / "kern-edge.toml")
    base_dir = target_cfg_path.parent
    doc: dict[str, Any] = load_toml(target_cfg_path) if target_cfg_path.is_file() else {}

    doc.setdefault("gpu", 0)
    if profile_name != "default":
        doc["default_target"] = profile_name
    elif "default_target" in doc:
        doc.pop("default_target", None)

    if machine_path is not None and machine_path.is_file():
        doc["machine"] = rel_or_abs(machine_path, base=base_dir)
    elif "machine" not in doc and (ROOT / "machine.toml").is_file():
        doc["machine"] = rel_or_abs(ROOT / "machine.toml", base=base_dir)

    if nvme_dir is not None:
        doc["nvme_dir"] = rel_or_abs(nvme_dir, base=base_dir)

    targets = doc.setdefault("targets", {})
    if not isinstance(targets, dict):
        targets = {}
        doc["targets"] = targets

    existing_target = targets.get(profile_name)
    tcfg: dict[str, Any] = dict(existing_target) if isinstance(existing_target, dict) else {}
    tcfg["manifest"] = rel_or_abs(manifest_out, base=base_dir)
    tcfg.setdefault("reference", rel_or_abs(manifest_out, base=base_dir))
    tcfg.pop("kernels_dir", None)
    tcfg["kernels"] = rel_or_abs(kernels_dir, base=base_dir)
    if checkpoint is not None:
        tcfg.pop("weights_dir", None)
        tcfg.pop("tokenizer_dir", None)
        tcfg["weights"] = rel_or_abs(checkpoint, base=base_dir)
        tcfg["tokenizer"] = rel_or_abs(checkpoint, base=base_dir)
    if draft_weights is not None:
        tcfg["draft_weights"] = rel_or_abs(draft_weights, base=base_dir)
    if kew_cache is not None:
        tcfg.pop("kew_cache_dir", None)
        tcfg["kew_cache"] = rel_or_abs(kew_cache, base=base_dir)
    workload = str(profile_cfg.get("workload", "workloads/serve.toml"))
    if "workload" not in tcfg and (ROOT / workload).is_file():
        tcfg["workload"] = rel_or_abs(ROOT / workload, base=base_dir)

    targets[profile_name] = tcfg
    target_cfg_path.write_text(_render_kern_edge_toml(doc), encoding="utf-8")
    return target_cfg_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate and verify an edge-1 manifest.")
    ap.add_argument("--profile", default="default", help="Profile name in model.toml (default: default)")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--arch", default="", help="Target CUDA SM architecture (e.g. sm_89)")
    ap.add_argument("--cpu-isa", default="", help="Target host CPU ISA tier (e.g. avx512_vnni)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional model checkpoint directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft model weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional local .kew cache directory")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe spill scratch directory")
    ap.add_argument("--num-layers", type=int, default=None, help="Override layer count from profile")
    ap.add_argument("--build-index", type=Path, default=None, help="Optional explicit build_index.json path")
    ap.add_argument("--write-config", action="store_true", help="Write/merge local gitignored kern-edge.toml")
    ap.add_argument("--out", type=Path, default=None, help="Output manifest JSON path")
    ap.add_argument("--no-verify", action="store_true", help="Skip running `kern-edge verify --json`")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    args = ap.parse_args()

    if args.num_layers is not None and args.num_layers <= 0:
        raise SystemExit(f"`--num-layers` must be a positive integer, got {args.num_layers}.")

    model_cfg = load_toml(ROOT / "model.toml")
    profiles = model_cfg.get("profiles", {})
    if args.profile not in profiles:
        avail = ", ".join(sorted(profiles))
        raise SystemExit(f"Unknown profile `{args.profile}` in model.toml (available: {avail}).")
    profile_cfg = profiles[args.profile]

    gpu_arch, cpu_isa = resolve_targets(
        machine_path=args.machine,
        arch_arg=args.arch,
        cpu_isa_arg=args.cpu_isa,
        model_cfg=model_cfg,
    )
    target_triple = f"{gpu_arch}-{cpu_isa}"

    index_path = args.build_index or (ROOT / "build" / target_triple / "build_index.json")
    if not index_path.is_file():
        raise SystemExit(
            f"Missing build index `{index_path}`; run `python3 scripts/build.py --arch {gpu_arch} --cpu-isa {cpu_isa}` first."
        )
    build_index = json.loads(index_path.read_text(encoding="utf-8"))
    kernels_dir = ROOT / build_index["artifacts_dir"]

    manifest = generate_starter_manifest(
        model_cfg=model_cfg,
        profile_name=args.profile,
        profile_cfg=profile_cfg,
        build_index=build_index,
        num_layers_override=args.num_layers,
    )

    out_path = args.out or (ROOT / "artifacts" / "manifests" / target_triple / f"{args.profile}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {rel_or_abs(out_path)}")

    if args.write_config:
        cfg_path = write_kern_edge_toml(
            manifest_out=out_path,
            kernels_dir=kernels_dir,
            profile_name=args.profile,
            profile_cfg=profile_cfg,
            machine_path=args.machine,
            checkpoint=args.checkpoint,
            draft_weights=args.draft_weights,
            kew_cache=args.kew_cache,
            nvme_dir=args.nvme_dir,
        )
        print(f"Wrote config:   {rel_or_abs(cfg_path)}")

    if not args.no_verify:
        kern_edge = find_kern_edge_bin(args.kern_edge_bin)
        if kern_edge is None:
            raise SystemExit(
                "Could not locate `kern-edge` binary to verify manifest "
                "(pass `--kern-edge-bin`, set `KERN_EDGE_BIN`, add to `PATH`, or pass `--no-verify`)."
            )
        eff_machine = (
            args.machine.resolve()
            if (args.machine is not None and args.machine.is_file())
            else ((ROOT / "machine.toml").resolve() if (ROOT / "machine.toml").is_file() else None)
        )
        cmd = [
            str(kern_edge),
            "verify",
            str(out_path.resolve()),
            "--kernels",
            str(kernels_dir.resolve()),
            "--json",
        ]
        if eff_machine is not None:
            cmd.extend(["--machine", str(eff_machine)])
        if args.checkpoint is not None:
            cmd.extend(["--weights", str(args.checkpoint.resolve())])
        if args.draft_weights is not None:
            cmd.extend(["--draft-weights", str(args.draft_weights.resolve())])
        if args.kew_cache is not None:
            cmd.extend(["--kew-cache", str(args.kew_cache.resolve())])
        with tempfile.TemporaryDirectory(prefix="kern-edge-verify-") as tmpdir:
            proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"`kern-edge verify` failed:\n{proc.stdout}\n{proc.stderr}")
        print(f"Verified:       {proc.stdout.strip()}")


if __name__ == "__main__":
    main()
