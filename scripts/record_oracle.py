#!/usr/bin/env python3
"""4-layer Hugging Face `.npy` oracle dumper skeleton for kern-edge bringup.

Produces an oracle directory containing:
  - `metadata.json` (`model`, `prompt_tokens`, `decode_tokens`, `generated_tokens`, `tensors`)
  - `prefill_last_logits.npy` and `step_<k>_logits.npy` (and optional per-layer `.npy` dumps)

Compatible with:
  `kern-edge test logits check --ref-dir <ORACLE_DIR> --compare-all-tensors`

Usage:
  # Real Hugging Face checkpoint (requires `torch`, `transformers`, `numpy`):
  python3 scripts/record_oracle.py --checkpoint /path/to/checkpoint \\
      --num-layers 4 --prompt "Hello" --decode-steps 8 --out build/oracle_4l

  # Starter synthetic oracle (zero weights, pure NumPy):
  python3 scripts/record_oracle.py --synthetic --num-layers 2 --decode-steps 4 --out build/oracle_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_tokens_csv(raw: str) -> list[int]:
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def save_npy_and_entry(
    out_dir: Path,
    name: str,
    arr: Any,
    dtype_label: str,
    step: int | None = None,
    is_logits: bool = False,
) -> dict[str, Any]:
    import numpy as np  # lazy import so pure-CPU check.py works without numpy

    filename = f"{name}.npy"
    out_path = out_dir / filename
    np.save(out_path, arr)
    raw = arr.tobytes()
    entry: dict[str, Any] = {
        "name": name,
        "file": filename,
        "dtype": dtype_label,
        "shape": [int(d) for d in arr.shape],
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }
    if step is not None:
        entry["step"] = step
    if is_logits:
        entry["is_logits"] = True
    return entry


def record_synthetic_oracle(
    out_dir: Path,
    prompt_tokens: list[int],
    num_layers: int,
    decode_steps: int,
    dim: int = 1024,
) -> dict[str, Any]:
    """Emit analytical starter-skeleton `.npy` oracle without external weights."""
    import numpy as np

    def eval_token(tok: int, pos: int, max_ctx: int) -> np.ndarray:
        idx = np.arange(dim, dtype=np.float32)
        x = (
            np.float32(tok + pos) * np.float32(0.01)
            + idx * np.float32(0.001)
            + np.float32(max_ctx) * np.float32(0.0001)
        )
        for layer in range(num_layers):
            w = np.float32(layer + 1) * np.float32(0.5) + (idx % 7).astype(np.float32) * np.float32(0.125)
            gpu = x * np.float32(1.0 + 0.25 * (layer + 1))
            cpu = x * w + np.float32((layer + 1) * 0.25)
            shared = x * np.float32(0.5) + np.float32(layer + 1)
            x = gpu + cpu + shared
        return x

    tensors: list[dict[str, Any]] = []
    ctx_bucket = 1024
    prefill_last = eval_token(prompt_tokens[-1], len(prompt_tokens) - 1, ctx_bucket)
    tensors.append(save_npy_and_entry(out_dir, "prefill_last_logits", prefill_last, "f32", is_logits=True))

    generated: list[int] = []
    next_tok = int(np.argmax(prefill_last))
    for step in range(decode_steps):
        generated.append(next_tok)
        pos = len(prompt_tokens) + step
        logits = eval_token(next_tok, pos, ctx_bucket)
        tensors.append(save_npy_and_entry(out_dir, f"step_{step}_logits", logits, "f32", step=step, is_logits=True))
        next_tok = int(np.argmax(logits))

    return {
        "model": "example-model-synthetic-oracle",
        "num_layers": num_layers,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": generated,
        "generated_tokens": generated,
        "tensors": tensors,
    }


def record_hf_oracle(
    checkpoint: Path,
    out_dir: Path,
    prompt: str,
    prompt_tokens: list[int] | None,
    num_layers: int,
    decode_steps: int,
    dtype_name: str,
    device: str,
) -> dict[str, Any]:
    """Capture 4-layer (or N-layer) HF Transformers oracle `.npy` tensors.

    Replace or extend layer hooks below when adapting to a specific model architecture.
    """
    try:
        import numpy as np
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency for HF oracle capture ({exc}). "
            "Install `torch`, `transformers`, and `numpy`, or pass `--synthetic`."
        ) from exc

    torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=False)
    if hasattr(config, "num_hidden_layers") and num_layers > 0:
        config.num_hidden_layers = min(int(config.num_hidden_layers), num_layers)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    if prompt_tokens is None:
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        config=config,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=False,
    )
    model.eval()

    captured_layers: dict[str, np.ndarray] = {}
    hooks = []
    layers = getattr(getattr(model, "model", model), "layers", [])
    for layer_idx, layer_mod in enumerate(layers):
        def _make_hook(idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                hidden = out[0] if isinstance(out, tuple) else out
                captured_layers[f"layer_{idx}_out"] = hidden[:, -1, :].detach().to(torch.float32).cpu().numpy()[0]
            return _hook
        hooks.append(layer_mod.register_forward_hook(_make_hook(layer_idx)))

    tensors: list[dict[str, Any]] = []
    generated: list[int] = []
    try:
        with torch.no_grad():
            input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
            out = model(input_ids=input_ids, use_cache=True)
            past_kv = out.past_key_values
            prefill_logits = out.logits[0, -1, :].detach().to(torch.float32).cpu().numpy()
            tensors.append(save_npy_and_entry(out_dir, "prefill_last_logits", prefill_logits, "f32", is_logits=True))
            for lname, larr in sorted(captured_layers.items()):
                tensors.append(save_npy_and_entry(out_dir, f"prefill_{lname}", larr, "f32"))

            next_tok = int(np.argmax(prefill_logits))
            for step in range(decode_steps):
                generated.append(next_tok)
                captured_layers.clear()
                step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                out = model(input_ids=step_ids, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                step_logits = out.logits[0, -1, :].detach().to(torch.float32).cpu().numpy()
                tensors.append(
                    save_npy_and_entry(out_dir, f"step_{step}_logits", step_logits, "f32", step=step, is_logits=True)
                )
                for lname, larr in sorted(captured_layers.items()):
                    tensors.append(save_npy_and_entry(out_dir, f"step_{step}_{lname}", larr, "f32", step=step))
                next_tok = int(np.argmax(step_logits))
    finally:
        for h in hooks:
            h.remove()

    return {
        "model": checkpoint.name,
        "num_layers": len(layers),
        "prompt_tokens": prompt_tokens,
        "decode_tokens": generated,
        "generated_tokens": generated,
        "tensors": tensors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Record 4-layer HF (or synthetic) .npy oracle tensors.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to local HF checkpoint directory")
    ap.add_argument("--out", type=Path, required=True, help="Output oracle directory")
    ap.add_argument("--num-layers", type=int, default=4, help="Number of layers to capture (default: 4)")
    ap.add_argument("--prompt", default="Hello world", help="Prompt text when --tokens is omitted")
    ap.add_argument("--tokens", default=None, help="Comma-separated prompt token IDs")
    ap.add_argument("--decode-steps", type=int, default=8, help="Number of greedy decode steps to record")
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="HF load dtype")
    ap.add_argument("--device", default="cpu", help="Torch device (e.g. cpu, cuda:0)")
    ap.add_argument("--synthetic", action="store_true", help="Emit starter analytical oracle without HF weights")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    prompt_tokens = parse_tokens_csv(args.tokens) if args.tokens else None

    if args.synthetic:
        toks = prompt_tokens or [10, 11, 12, 13]
        meta = record_synthetic_oracle(args.out, toks, args.num_layers, args.decode_steps)
    else:
        if args.checkpoint is None or not args.checkpoint.is_dir():
            raise SystemExit("Pass `--checkpoint <dir>` pointing to a local HF checkpoint, or pass `--synthetic`.")
        meta = record_hf_oracle(
            checkpoint=args.checkpoint,
            out_dir=args.out,
            prompt=args.prompt,
            prompt_tokens=prompt_tokens,
            num_layers=args.num_layers,
            decode_steps=args.decode_steps,
            dtype_name=args.dtype,
            device=args.device,
        )

    meta_path = args.out / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote oracle ({len(meta['tensors'])} tensors) -> {meta_path}")


if __name__ == "__main__":
    main()
