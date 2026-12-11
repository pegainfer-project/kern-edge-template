#!/usr/bin/env python3
"""L2 end-to-end evaluation harness for kern-edge model packages.

Supports two execution modes:
  1. Offline batch (`--mode batch`):
     Invokes `kern-edge run --prompts-jsonl <INPUT> --out-jsonl <OUTPUT> [--resume]`
     for deterministic, crash-resumable dataset evaluation without HTTP overhead.
  2. Live HTTP server (`--mode server`):
     Queries a running `kern-edge serve` instance via OpenAI `/v1/chat/completions`,
     Anthropic `/v1/messages`, or `lm-eval` (`--lm-eval --tasks gsm8k`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def find_kern_edge_bin(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"`--kern-edge-bin` not found: {explicit}")
        return p
    env_bin = os.environ.get("KERN_EDGE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    found = shutil.which("kern-edge")
    if found:
        return Path(found)
    sibling = ROOT.parent / "kern-edge" / "target" / "release" / "kern-edge"
    if sibling.is_file():
        return sibling
    raise SystemExit("Could not locate `kern-edge` binary (set `KERN_EDGE_BIN`, pass `--kern-edge-bin`, or add to PATH).")


def run_batch_mode(args: argparse.Namespace) -> None:
    if args.prompts_jsonl is None:
        raise SystemExit("`--mode batch` requires `--prompts-jsonl <path>`.")
    if not args.prompts_jsonl.is_file():
        raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")

    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    kern_edge = find_kern_edge_bin(args.kern_edge_bin)
    cmd: list[str] = [str(kern_edge)]
    if args.config is not None:
        cmd.extend(["--config", str(args.config)])
    if args.target is not None:
        cmd.extend(["--target", args.target])
    cmd.extend(["run", "--prompts-jsonl", str(args.prompts_jsonl), "--out-jsonl", str(out_jsonl)])

    if args.resume:
        cmd.append("--resume")
    if args.chat:
        cmd.append("--chat")
    if args.no_think:
        cmd.append("--no-think")
    if args.speculative:
        cmd.append("--speculative")
    for flag, val in (
        ("--manifest", args.manifest),
        ("--kernels", args.kernels),
        ("--weights", args.weights),
        ("--tokenizer", args.tokenizer),
        ("--machine", args.machine),
        ("--gpu", args.gpu),
        ("--steps", args.max_tokens),
        ("--temperature", args.temperature),
    ):
        if val is not None:
            cmd.extend([flag, str(val)])

    print("Running:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, cwd=ROOT, check=True)

    records = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_tok = sum(int(r.get("decode_tokens", 0)) for r in records)
    mean_tps = (
        sum(float(r.get("decode_tok_s", 0.0)) for r in records) / len(records)
        if records
        else 0.0
    )
    summary = {
        "mode": "batch",
        "prompts_jsonl": str(args.prompts_jsonl),
        "out_jsonl": str(out_jsonl),
        "completed": len(records),
        "total_decode_tokens": total_tok,
        "mean_decode_tok_s": round(mean_tps, 2),
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_server_mode(args: argparse.Namespace) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_url = args.url.rstrip("/")

    if args.lm_eval:
        if not shutil.which("lm_eval"):
            raise SystemExit("`lm_eval` not found on PATH; install `lm-eval` (`pip install '.[eval]'`).")
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/v1/chat/completions"
        model_args = (
            f"model={args.model},base_url={endpoint},"
            f"num_concurrent={args.concurrent},tokenized_requests=False"
        )
        cmd = [
            "lm_eval",
            "--model",
            "local-chat-completions",
            "--model_args",
            model_args,
            "--tasks",
            args.tasks,
            "--num_fewshot",
            str(args.num_fewshot),
            "--apply_chat_template",
            "--output_path",
            str(args.out),
        ]
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        print("Running:", " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, cwd=ROOT, check=True)
        return

    if args.prompts_jsonl is None:
        raise SystemExit("`--mode server` requires either `--prompts-jsonl <path>` or `--lm-eval`.")
    if not args.prompts_jsonl.is_file():
        raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")

    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    prompts = [
        json.loads(line)
        for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        prompts = prompts[: args.limit]

    results: list[dict[str, Any]] = []
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(prompts):
            rec_id = item.get("id", idx)
            text = str(item["prompt"])
            max_toks = int(item.get("max_tokens", args.max_tokens or 128))
            temp = float(item.get("temperature", args.temperature if args.temperature is not None else 0.0))

            if args.api == "anthropic":
                endpoint = base_url if base_url.endswith("/v1/messages") else f"{base_url}/v1/messages"
                headers = {
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                }
                payload: dict[str, Any] = {
                    "model": args.model,
                    "max_tokens": max_toks,
                    "temperature": temp,
                    "messages": [{"role": "user", "content": text}],
                }
                resp = post_json(endpoint, payload, headers, timeout=args.timeout)
                blocks = resp.get("content", [])
                generated_text = "".join(
                    str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                )
            else:
                endpoint = (
                    base_url if base_url.endswith("/v1/chat/completions") else f"{base_url}/v1/chat/completions"
                )
                headers = {"Content-Type": "application/json"}
                payload = {
                    "model": args.model,
                    "max_tokens": max_toks,
                    "temperature": temp,
                    "messages": [{"role": "user", "content": text}],
                }
                resp = post_json(endpoint, payload, headers, timeout=args.timeout)
                choices = resp.get("choices", [])
                generated_text = (
                    str(choices[0].get("message", {}).get("content", "")) if choices else ""
                )

            rec = {"id": rec_id, "generated_text": generated_text, "response": resp}
            results.append(rec)
            fout.write(json.dumps(rec) + "\n")

    summary = {
        "mode": "server",
        "api": args.api,
        "url": base_url,
        "model": args.model,
        "completed": len(results),
        "out_jsonl": str(out_jsonl),
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Level 2 evaluation runner (offline batch or live HTTP server).")
    ap.add_argument("--mode", choices=("batch", "server"), default="batch", help="Execution mode")
    ap.add_argument("--prompts-jsonl", type=Path, default=None, help="Input prompts JSONL file")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Output generations JSONL file")
    ap.add_argument("--out", type=Path, default=Path("results/eval.json"), help="Summary JSON output path")
    ap.add_argument("--resume", action="store_true", help="Resume interrupted batch run (`--mode batch`)")
    ap.add_argument("--chat", action="store_true", help="Apply HF chat template in batch mode")
    ap.add_argument("--no-think", action="store_true", help="Disable thinking tags in batch mode")
    ap.add_argument("--speculative", action="store_true", help="Enable speculative decoding in batch mode")
    ap.add_argument("--config", type=Path, default=None, help="Optional kern-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target name in kern-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path")
    ap.add_argument("--kernels", type=Path, default=None, help="Optional kernels directory")
    ap.add_argument("--weights", type=Path, default=None, help="Optional weights directory")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer directory")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max decode tokens per prompt")
    ap.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    # Server mode options
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of `kern-edge serve`")
    ap.add_argument("--api", choices=("openai", "anthropic"), default="openai", help="HTTP endpoint schema")
    ap.add_argument("--model", default="default", help="Model name sent to server API")
    ap.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    ap.add_argument("--lm-eval", action="store_true", help="Delegate to `lm_eval` against OpenAI endpoint")
    ap.add_argument("--tasks", default="gsm8k", help="lm-eval task list")
    ap.add_argument("--num-fewshot", type=int, default=8, help="lm-eval few-shot count")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of evaluated prompts (0 = all)")
    ap.add_argument("--concurrent", type=int, default=1, help="Concurrent HTTP requests for lm-eval")
    args = ap.parse_args()

    if args.mode == "batch":
        run_batch_mode(args)
    else:
        run_server_mode(args)


if __name__ == "__main__":
    main()
