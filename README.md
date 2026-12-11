# kern-edge-template

Model-agnostic, hardware-agnostic starter template for `kern-edge` model packages
(`VRAM <-> DRAM <-> NVMe`, single-machine edge inference).

A freshly cloned repository compiles a working dual-engine starter skeleton (CUDA `.cubin` +
CPU `cpu_cabi` `.so` via `<kern_edge_cpu_abi.h>`), generates a verified `edge-1` manifest, and
runs end-to-end on any supported GPU + CPU host with zero external model weights.

## Quickstart

```bash
# 1. Calibrate local machine once (optional; auto-detected if omitted)
kern-edge calibrate --gpu 0 --out machine.toml

# 2. Compile starter GPU (.cubin) + CPU (cpu_cabi .so) kernels
python3 scripts/build.py

# 3. Generate verified edge-1 manifest and local kern-edge.toml
python3 scripts/gen.py --write-config

# 4. Run pure-CPU static & lint checks
python3 scripts/check.py --strict-lint

# 5. Run L0 unit tests (CPU 96B KernCpuCtx + GPU .cubin) and L1 runtime invariants
flock /tmp/kern-edge-gpu0.lock python3 tests/unit/test_example_ops.py
flock /tmp/kern-edge-gpu0.lock python3 tests/invariants/test_invariants.py

# 6. Run single-graph replay smoke test
flock /tmp/kern-edge-gpu0.lock kern-edge run --program decode --steps 5 --dump-tensors build/smoke_out
```

## Repository Layout

- `model.toml` — Model identity, checkpoint reference, supported GPU/CPU targets, and manifest profiles (`default`, `block0`, `uva`, `dma`, `spec_decode`).
- `precision.toml` — Weight, quantization, activation, KV-cache, recurrent-state, and compute accumulation precision policy.
- `kernels.toml` — Dual-target AOT build manifest (`[cuda_kernels.*]` and `[cpu_kernels.*]`), per-ISA flags, forbidden SASS/ISA guards, and SHA-256 pins.
- `kern-edge.toml.example` — Template for local gitignored `kern-edge.toml` workspace bindings.
- `kernels/cuda/` — CUDA kernel sources compiled to reproducible SHA-256 pinned `.cubin` artifacts.
- `kernels/cpu/` — Host C11/C++17 `cpu_cabi` kernel sources linked against `<kern_edge_cpu_abi.h>`.
- `scripts/` — Self-contained Python stdlib tooling (`build.py`, `gen.py`, `check.py`, `pack.py`, `record_oracle.py`, `emit_op_specs.py`).
- `workloads/` — `kern-edge bench` `[[scenarios]]` definitions (`serve.toml` and `guard.toml`).
- `tests/` — 3-tier verification: `unit/` (L0), `invariants/` (L1), and `e2e/` (L2).
- `upstreams.json` — Provenance and SHA-256 ledger for any copied or adapted external source files.
- `third_party/`, `prebuilt/`, `results/` — Pinned submodules, optional prebuilt binaries, and compact benchmark summaries.

## Customization Workflow

1. Update `model.toml`, `precision.toml`, and `kernels.toml` for your model architecture.
2. Implement or extract GPU `.cu` and CPU `.c`/`.cpp` kernels under `kernels/cuda/` and `kernels/cpu/`.
3. Replace the starter graph in `scripts/gen.py` with your `edge-1` manifest profiles (`block0` 4-layer bringup slice first, then full-layer `uva`/`dma`/`spec_decode`).
4. Dump a 4-layer oracle (`scripts/record_oracle.py`) and verify layer-by-layer with `kern-edge dump` + `kern-edge test logits check --compare-all-tensors`.
5. Pass all three verification tiers (`tests/unit/`, `tests/invariants/`, `tests/e2e/`), then optimize across Tier A (macro topology) and Tier B (micro kernels) using `scripts/emit_op_specs.py`, `kern-edge test span`, `kern-edge test logits`, and `kern-edge bench --compare --abba-rounds 2`.
