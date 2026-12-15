# kern-edge-template

Model-agnostic, hardware-agnostic starter template for `kern-edge` model packages
(`VRAM <-> DRAM <-> NVMe`, single-machine edge inference).

A freshly cloned repository compiles a working dual-engine starter skeleton (CUDA `.cubin` +
CPU `cpu_cabi` `.so` via `<kern_edge_cpu_abi.h>`), generates a verified `edge-1` manifest, and
runs end-to-end on any supported GPU + CPU host with zero external model weights.

## Environment Setup (One-Time Per Model Repo)

Create a local `.venv` with `uv` once after instantiating a new `kern-edge-<model>` repository
(requires Python `>= 3.11` with stdlib `tomllib`).
All Python dependencies are declared in `pyproject.toml` (`numpy`, `ml-dtypes`, `safetensors`,
`pyarrow`, `pytest`, `jsonschema`, `pyyaml`) — zero PyTorch, zero `transformers`, and zero
mandatory `lm-eval`. Once installed, no additional Python packages are needed for
`kern-edge-bringup`, `system-roofline`, or `kern-edge-optimize`.

```bash
uv sync --python 3.12
source .venv/bin/activate
```

(Optional extra: `uv pip install 'lm-eval>=0.4'` only if you later run non-GSM8K benchmarks via
`tests/e2e/run_eval.py --mode server --lm-eval`.)

## Quickstart

```bash
# 1. Calibrate local machine once (optional; auto-detected if omitted)
kern-edge calibrate --gpu 0 --out machine.toml

# 2. Compile starter GPU (.cubin) + CPU (cpu_cabi .so) kernels
.venv/bin/python scripts/build.py

# 3. Generate verified edge-1 manifest and local kern-edge.toml
.venv/bin/python scripts/gen.py --write-config

# 4. Run pure-CPU static, lint, and script unit tests
.venv/bin/python scripts/check.py --strict-lint
.venv/bin/python -B -m unittest discover -s tests/scripts -p 'test_*.py'

# 5. Run L0 unit tests (CPU 112B KernCpuCtx + GPU .cubin) and L1 runtime invariants
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_example_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/invariants/test_invariants.py

# 6. Run single-graph replay smoke test
flock /tmp/kern-edge-gpu0.lock kern-edge run --program decode --steps 5 --dump-tensors build/smoke_out
```

## Repository Layout

- `pyproject.toml` — One-time Python `>= 3.11` environment dependencies (`numpy`, `ml-dtypes`, `safetensors`, `pyarrow`, `pytest`, `jsonschema`, `pyyaml`) shared by all repo scripts, tests, and skills.
- `model.toml` — Model identity, shared `[geometry]`, supported GPU/CPU `[targets]` (including `sm_121`), and thin `[profiles.*]` deltas (`default`, `block0`, `uva`, `dma`, `spec_decode`).
- `precision.toml` — 8-section model-agnostic storage, startup-derived quantization, KV/auxiliary cache, recurrent-state, and compute precision policy using strict `edge-1` `DType` spellings.
- `kernels.toml` — Dual-target AOT build manifest (`[cuda_kernels.*]` and `[cpu_kernels.*]`), per-ISA flags, forbidden SASS/ISA guards, and SHA-256 pins.
- `kern-edge.toml.example` — Template for local gitignored `kern-edge.toml` workspace bindings.
- `kernels/cuda/` — CUDA kernel sources compiled to reproducible SHA-256 pinned `.cubin` artifacts.
- `kernels/cpu/` — Host C11/C++17 `cpu_cabi` kernel sources linked against `<kern_edge_cpu_abi.h>` (112B `KernCpuCtx` + optional `<entry>__abi_args_size`).
- `scripts/` — Self-contained Python `>= 3.11` stdlib-only tooling (`_common.py`, `build.py`, `gen.py` incl. `--write-workloads`, `check.py`, `pack.py`, `emit_op_specs.py`).
- `workloads/` — Strictly monotonic `kern-edge bench` `[[scenarios]]` definitions (`serve.toml` and `guard.toml`).
- `tests/` — Verification suites: `scripts/` (pure-CPU script unit tests), `unit/` (L0 pure-NumPy/112B C-ABI/CUDA), `invariants/` (L1 runtime invariants), and `e2e/` (L2 built-in GSM8K/MCQ/exact & server evaluator).
- `upstreams.json` — Provenance and SHA-256 ledger for any copied or adapted external source files.
- `third_party/`, `prebuilt/`, `results/` — Pinned submodules, optional prebuilt binaries, and compact benchmark/eval summaries.

## Customization Workflow

1. Create `.venv` once (`uv sync --python 3.12`), update `[model]`/`[geometry]` in `model.toml`, `precision.toml`, and `kernels.toml`, and regenerate monotonic `10.0`-normalized workloads via `python3 scripts/gen.py --write-workloads`.
2. Implement or extract GPU `.cu` and CPU `.c`/`.cpp` kernels under `kernels/cuda/` and `kernels/cpu/`, verifying each op in L0 (`tests/unit/`) against pure FP32/FP64 NumPy math.
3. Replace the starter graph in `scripts/gen.py` with your `edge-1` manifest profiles (`block0` 4-layer bring-up slice first, then full-layer `uva`/`dma`/`spec_decode`).
4. Pass pure-CPU `scripts/check.py --strict-lint`, L1 `tests/invariants/test_invariants.py`, and L2 evaluation (`tests/e2e/run_eval.py --mode batch --dataset <dir_or_file> --chat --resume` with `--limit 200` for fast iteration and `--limit 0` for full acceptance against published reference scores; natively reads `.parquet`, `.jsonl`, or HF dataset directories excluding `train*` splits, reporting accuracy + `mean_accept_len` + `effective_tok_s`), debugging any mismatch with `kern-edge dump --after <label>:<buf> --out <dir>` and L0 tests.
5. Freeze the SHA-256 baseline anchor (`kern-edge test logits record`), then optimize across Tier A (macro topology) and Tier B (micro kernels) using `scripts/emit_op_specs.py`, `kern-edge test span`, `kern-edge test logits check`, and `kern-edge bench --compare <cand> --abba-rounds 2`.
