#!/usr/bin/env python3
"""L2 end-to-end evaluation harness for kern-edge model packages.

Supports two execution modes and built-in progressive GSM8K grading (zero PyTorch):
  1. Offline batch (`--mode batch`):
     Invokes `kern-edge run --prompts-jsonl <INPUT> --out-jsonl <OUTPUT> [--resume]`
     for deterministic, crash-resumable dataset evaluation without HTTP overhead.
  2. Live HTTP server (`--mode server`):
     Queries a running `kern-edge serve` instance via OpenAI `/v1/chat/completions`,
     Anthropic `/v1/messages`, or optional `lm-eval` (`--lm-eval --tasks <list>`).

Progressive GSM8K bring-up ladder (`--dataset <gsm8k_dir_or_file>`):
  - Fast iteration:   `--limit 200`  (rapid debug loop catching template/norm/RoPE/MoE bugs)
  - Full acceptance:  `--limit 0`    (full test set, e.g. 1,319 items, vs published model-card / technical-report reference score)
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = str(ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import find_kern_edge_bin  # noqa: E402

DEFAULT_GSM8K_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final numeric answer after `#### ` on the last line.\n\n"
    "Question: {question}"
)

_NUM_BODY = r"(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_FRAC_RE = re.compile(
    rf"(-?)\\(?:d|t)?frac\s*\{{\s*(-?{_NUM_BODY})\s*\}}\s*\{{\s*(-?{_NUM_BODY})\s*\}}"
)
_FRAC_TOKEN = (
    rf"(?<![A-Za-z0-9_])-?\\(?:d|t)?frac\s*\{{\s*-?{_NUM_BODY}\s*\}}\s*\{{\s*-?{_NUM_BODY}\s*\}}"
)
_NUM_TOKEN = rf"(?<![A-Za-z0-9_])(?:-[ \t]*\\?[\$£€]|\\?[\$£€][ \t]*-?|-[ \t]*)?{_NUM_BODY}(?:/{_NUM_BODY})?"
_TOKEN_RE = re.compile(rf"(?:{_FRAC_TOKEN}|{_NUM_TOKEN})")

_PHRASE_VAL = rf"(?:{_FRAC_TOKEN}|(?:-[ \t]*\\?[\$£€]|\\?[\$£€][ \t]*-?|-[ \t]*)?{_NUM_BODY}(?:/{_NUM_BODY})?)"
_FINAL_PHRASE_RE = re.compile(
    rf"(?:(?:final\s+answer|the\s+answer\s+is)[ \t]*(?:is|=|:)?[ \t]*(?:\*\*|\*|`|\$)*({_PHRASE_VAL})(?![ \t]*\))"
    rf"|(?<![A-Za-z])answer[ \t]*(?:is|=|:)[ \t]*(?:\*\*|\*|`|\$)*({_PHRASE_VAL})(?![ \t]*\)|\.\s+[A-Za-z]))",
    re.IGNORECASE,
)


def canonical_id_key(val: Any) -> str:
    return json.dumps(val, sort_keys=True, separators=(",", ":"))


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks before extracting final answers."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    # Handle chat templates that append `<think>\n` in the prompt so only `</think>` appears in output.
    close_matches = list(re.finditer(r"</think>", cleaned, flags=re.IGNORECASE))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]
    # Handle truncated unclosed `<think>` if non-empty text precedes it.
    open_match = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
    if open_match:
        prefix = cleaned[: open_match.start()].strip()
        if prefix:
            cleaned = prefix
    return cleaned.strip()


def extract_boxed_contents(text: str) -> list[str]:
    """Extract all `\\boxed{...}` payloads handling balanced nested braces."""
    results: list[str] = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos < 0:
            break
        start = pos + len(marker)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            ch = text[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            results.append(text[start : cur - 1])
            idx = cur
        else:
            break
    return results


def parse_decimal(raw: str) -> Decimal | None:
    """Parse a normalized numeric token or simple fraction into a `Decimal`."""
    if not raw:
        return None
    s = raw.strip()
    frac_m = _FRAC_RE.search(s)
    if frac_m:
        sign = Decimal(-1) if frac_m.group(1) == "-" else Decimal(1)
        num = parse_decimal(frac_m.group(2))
        den = parse_decimal(frac_m.group(3))
        if num is not None and den is not None and den != 0:
            return (sign * num) / den
        return None
    s = s.replace("\\$", "").replace(",", "").replace("$", "").replace("£", "").replace("€", "").strip()
    s = re.sub(r"^-\s+", "-", s)
    s = s.rstrip(".,;:!?%")
    if len(s) > 128:
        return None
    if "/" in s:
        parts = s.split("/", 1)
        try:
            num = Decimal(parts[0].strip())
            den = Decimal(parts[1].strip())
            if den != 0:
                return num / den
        except (InvalidOperation, ValueError):
            return None
        return None
    try:
        val = Decimal(s)
        return val if val.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def format_decimal(val: Decimal) -> str | None:
    if not val.is_finite():
        return None
    try:
        norm = val.normalize()
        if norm == norm.to_integral_value():
            return str(int(norm))
        return format(norm, "f").rstrip("0").rstrip(".")
    except (InvalidOperation, ValueError, OverflowError):
        return None


def extract_number_from_fragment(fragment: str, *, take_first: bool) -> str | None:
    frag = fragment.strip()
    matches = _TOKEN_RE.findall(frag)
    if not matches:
        return None
    ordered = matches if take_first else list(reversed(matches))
    for candidate in ordered:
        val = parse_decimal(candidate)
        if val is not None:
            formatted = format_decimal(val)
            if formatted is not None:
                return formatted
    return None


def _looks_like_gsm8k_hash_answer(fragment: str) -> bool:
    """Return True if a `#### ...` payload looks like a numeric GSM8K answer rather than a Markdown heading."""
    frag = fragment.strip()
    if not frag:
        return False
    # Strip leading Markdown emphasis/code wrappers (e.g. `#### **42**`, `#### \`42\``).
    frag = re.sub(r"^(?:\*\*|\*|`)+", "", frag).strip()
    if not frag:
        return False
    # Reject Markdown headings like `#### Step 2: ...`, `#### 1. First step`, `#### Final Solution`.
    if re.match(r"^[A-Za-z]", frag) or re.match(r"^\d+[.)]\s+[A-Za-z]", frag):
        return False
    return True


def extract_gold_answer(raw: Any) -> str | None:
    """Extract canonical numeric ground truth from GSM8K `answer` / `gold` field."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    hashes = re.findall(r"(?<!#)####(?!#)[ \t]*([^\n]+)", text)
    for frag in reversed(hashes):
        if _looks_like_gsm8k_hash_answer(frag):
            ans = extract_number_from_fragment(frag, take_first=True)
            if ans is not None:
                return ans
    return extract_number_from_fragment(text, take_first=False)


def extract_predicted_answer(text: str) -> str | None:
    """Extract canonical numeric prediction from model output."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    # 1. Standard GSM8K `#### <number>` delimiter (ignoring Markdown headings like `#### Step 2:`)
    hashes = re.findall(r"(?<!#)####(?!#)[ \t]*([^\n]+)", cleaned)
    for frag in reversed(hashes):
        if _looks_like_gsm8k_hash_answer(frag):
            ans = extract_number_from_fragment(frag, take_first=True)
            if ans is not None:
                return ans

    # 2. LaTeX `\boxed{...}`
    boxed = extract_boxed_contents(cleaned)
    if boxed:
        ans = extract_number_from_fragment(boxed[-1], take_first=False)
        if ans is not None:
            return ans

    # 3. Explicit final-answer phrasing
    phrases = [m.group(1) or m.group(2) for m in _FINAL_PHRASE_RE.finditer(cleaned)]
    if phrases:
        ans = extract_number_from_fragment(phrases[-1], take_first=True)
        if ans is not None:
            return ans

    # 4. Standard GSM8K fallback: final numeric literal in cleaned text
    return extract_number_from_fragment(cleaned, take_first=False)


def numbers_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    p_val = parse_decimal(pred)
    g_val = parse_decimal(gold)
    if p_val is None or g_val is None:
        return False
    return abs(p_val - g_val) <= Decimal("1e-6")


def resolve_dataset_files(dataset_path: Path) -> list[Path]:
    """Resolve a dataset file (`.jsonl`/`.parquet`) or HF dataset directory to ordered shard files."""
    if dataset_path.is_file():
        return [dataset_path]
    if not dataset_path.is_dir():
        raise SystemExit(f"Dataset path not found: {dataset_path}")

    for base in (dataset_path / "main", dataset_path):
        if not base.is_dir():
            continue
        for pattern in ("test*.parquet", "*.parquet", "test*.jsonl", "*.jsonl"):
            found = sorted(p for p in base.glob(pattern) if p.is_file())
            if found:
                return found

    raise SystemExit(
        f"No `.parquet` or `.jsonl` dataset files found under directory: {dataset_path}"
    )


def iter_dataset_rows(files: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    """Read raw rows from `.jsonl` or `.parquet` shard files."""
    rows: list[tuple[str, dict[str, Any]]] = []
    for path in files:
        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ModuleNotFoundError as exc:
                raise SystemExit(
                    f"Reading Parquet dataset `{path}` requires `pyarrow` "
                    "(run `uv sync --python 3.12`)."
                ) from exc
            table = pq.read_table(path)
            for idx, obj in enumerate(table.to_pylist()):
                rows.append((f"{path}:{idx + 1}", obj))
        else:
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                rows.append((f"{path}:{idx + 1}", json.loads(line)))
    return rows


def load_gsm8k_dataset(
    dataset_path: Path,
    limit: int,
    template: str,
    raw_question: bool,
) -> list[dict[str, Any]]:
    """Load GSM8K records from `.jsonl`, `.parquet`, or a HF dataset directory."""
    files = resolve_dataset_files(dataset_path)
    raw_rows = iter_dataset_rows(files)

    items: list[dict[str, Any]] = []
    for loc, obj in raw_rows:
        raw_id = obj.get("id")
        rec_id = raw_id if raw_id is not None else len(items)

        if "prompt" in obj and obj["prompt"] is not None:
            prompt_text = str(obj["prompt"])
        elif "question" in obj and obj["question"] is not None:
            q_text = str(obj["question"]).strip()
            prompt_text = q_text if raw_question else template.format(question=q_text)
        else:
            raise SystemExit(f"{loc}: record must contain `question` or `prompt`")

        raw_gold = None
        for key in ("answer", "gold", "expected", "target"):
            if key in obj and obj[key] is not None:
                raw_gold = obj[key]
                break
        gold = extract_gold_answer(raw_gold)
        if gold is None:
            raise SystemExit(
                f"{loc}: could not parse numeric ground truth from `answer`/`gold`/`expected`/`target`"
            )

        items.append({"id": rec_id, "prompt": prompt_text, "gold": gold})
        if limit > 0 and len(items) >= limit:
            break

    if not items:
        raise SystemExit(f"Dataset is empty: {dataset_path}")
    return items


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def prepare_resume_jsonl(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Load existing JSONL for `--resume`, truncating any incomplete trailing line safely.

    Mirrors `kern-edge run --resume` (`batch.rs`): invalid UTF-8 or malformed JSON on the
    final line is truncated in place with a warning; corruption on earlier lines fails closed.
    Returns `(records, needs_leading_newline)`.
    """
    if not path.is_file():
        return [], False

    raw = path.read_bytes()
    records: list[dict[str, Any]] = []
    valid_prefix_bytes = 0
    had_truncated_tail = False

    offset = 0
    line_no = 0
    total_len = len(raw)
    while offset < total_len:
        nl_idx = raw.find(b"\n", offset)
        line_end = (nl_idx + 1) if nl_idx >= 0 else total_len
        is_last = line_end == total_len
        line_no += 1

        raw_line = raw[offset:line_end]
        try:
            line_str = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            if is_last:
                had_truncated_tail = True
                print(
                    f"warning: truncating incomplete UTF-8 trailing line {line_no} in `{path}` during --resume: {exc}",
                    file=sys.stderr,
                )
                break
            raise SystemExit(f"{path}:{line_no}: invalid UTF-8 in existing `--out-jsonl`: {exc}") from exc

        stripped = line_str.strip()
        if not stripped:
            valid_prefix_bytes = line_end
            offset = line_end
            continue

        try:
            val = json.loads(stripped)
        except json.JSONDecodeError as exc:
            if is_last:
                had_truncated_tail = True
                print(
                    f"warning: truncating incomplete trailing line {line_no} in `{path}` during --resume: {exc}",
                    file=sys.stderr,
                )
                break
            raise SystemExit(f"{path}:{line_no}: corrupted JSONL line in existing `--out-jsonl`: {exc}") from exc

        if isinstance(val, dict):
            records.append(val)
        valid_prefix_bytes = line_end
        offset = line_end

    if had_truncated_tail:
        with path.open("r+b") as fout:
            fout.truncate(valid_prefix_bytes)

    retained = raw[:valid_prefix_bytes]
    needs_leading_newline = len(retained) > 0 and not retained.endswith(b"\n")
    return records, needs_leading_newline


def grade_dataset_records(
    dataset_items: list[dict[str, Any]],
    out_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Grade model outputs against GSM8K ground truth (ordered by dataset slice)."""
    by_id: dict[str, dict[str, Any]] = {}
    for rec in out_records:
        if "id" in rec:
            by_id[canonical_id_key(rec["id"])] = rec

    matched_records: list[dict[str, Any]] = []
    correct = 0
    extracted = 0
    sample_failures: list[dict[str, Any]] = []

    for item in dataset_items:
        key = canonical_id_key(item["id"])
        rec = by_id.get(key)
        if rec is None:
            if len(sample_failures) < 10:
                sample_failures.append(
                    {"id": item["id"], "gold": item["gold"], "pred": None, "finish_reason": "missing"}
                )
            continue

        matched_records.append(rec)
        gen_text = str(rec.get("generated_text") or "")
        pred = extract_predicted_answer(gen_text)
        if pred is not None:
            extracted += 1
        if numbers_equal(pred, item["gold"]):
            correct += 1
        elif len(sample_failures) < 10:
            tail = gen_text[-240:] if len(gen_text) > 240 else gen_text
            sample_failures.append(
                {
                    "id": item["id"],
                    "gold": item["gold"],
                    "pred": pred,
                    "finish_reason": rec.get("finish_reason", ""),
                    "decode_tokens": int(rec.get("decode_tokens", 0)),
                    "tail": tail,
                }
            )

    total = len(dataset_items)
    completed = len(matched_records)
    accuracy = (correct / total) if total > 0 else 0.0
    total_tok = sum(int(r.get("decode_tokens", 0)) for r in matched_records)
    tps_vals = [float(r["decode_tok_s"]) for r in matched_records if "decode_tok_s" in r]
    mean_tps = (sum(tps_vals) / len(tps_vals)) if tps_vals else 0.0
    acc_vals = [float(r["mean_accept_len"]) for r in matched_records if float(r.get("mean_accept_len", 0.0)) > 0.0]
    mean_accept = (sum(acc_vals) / len(acc_vals)) if acc_vals else 0.0

    metrics: dict[str, Any] = {
        "dataset": "gsm8k",
        "total": total,
        "completed": completed,
        "correct": correct,
        "extracted": extracted,
        "accuracy": round(accuracy, 4),
        "accuracy_pct": round(accuracy * 100.0, 2),
        "total_decode_tokens": total_tok,
        "mean_decode_tok_s": round(mean_tps, 2),
        "sample_failures": sample_failures,
    }
    if mean_accept > 0.0:
        metrics["mean_accept_len"] = round(mean_accept, 3)
    return metrics


def prepare_batch_prompts_file(
    args: argparse.Namespace,
    out_jsonl: Path,
    dataset_items: list[dict[str, Any]] | None,
) -> Path:
    """Create or locate the prompts JSONL consumed by `kern-edge run --prompts-jsonl`."""
    if dataset_items is not None:
        prompts_path = out_jsonl.with_name(f"{out_jsonl.stem}.prompts.jsonl")
        with prompts_path.open("w", encoding="utf-8") as fout:
            for item in dataset_items:
                rec: dict[str, Any] = {"id": item["id"], "prompt": item["prompt"]}
                if args.system is not None:
                    rec["system"] = args.system
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return prompts_path

    if args.prompts_jsonl is None:
        raise SystemExit("`--mode batch` requires `--dataset <gsm8k_dir_or_file>` or `--prompts-jsonl <path>`.")
    if not args.prompts_jsonl.is_file():
        raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")

    if args.limit > 0:
        lines = [ln for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sliced = lines[: args.limit]
        prompts_path = out_jsonl.with_name(f"{out_jsonl.stem}.prompts.jsonl")
        prompts_path.write_text("\n".join(sliced) + "\n", encoding="utf-8")
        return prompts_path

    return args.prompts_jsonl


def run_batch_mode(args: argparse.Namespace) -> dict[str, Any]:
    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    dataset_items: list[dict[str, Any]] | None = None
    if args.dataset is not None:
        dataset_items = load_gsm8k_dataset(
            args.dataset,
            limit=args.limit,
            template=args.prompt_template,
            raw_question=args.raw_question,
        )

    t0 = time.monotonic()
    if not args.score_only:
        prompts_path = prepare_batch_prompts_file(args, out_jsonl, dataset_items)

        # Sensible deterministic defaults for GSM8K dataset runs when not explicitly overridden.
        max_tokens = args.max_tokens if args.max_tokens is not None else (1024 if dataset_items is not None else None)
        temperature = (
            args.temperature if args.temperature is not None else (0.0 if dataset_items is not None else None)
        )

        kern_edge = find_kern_edge_bin(args.kern_edge_bin, required=True)
        assert kern_edge is not None
        cmd: list[str] = [str(kern_edge)]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        if args.target is not None:
            cmd.extend(["--target", args.target])
        cmd.extend(["run", "--prompts-jsonl", str(prompts_path), "--out-jsonl", str(out_jsonl)])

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
            ("--draft-weights", args.draft_weights),
            ("--kew-cache", args.kew_cache),
            ("--tokenizer", args.tokenizer),
            ("--machine", args.machine),
            ("--gpu", args.gpu),
            ("--ram-budget", args.ram_budget),
            ("--nvme-dir", args.nvme_dir),
            ("--system", args.system if dataset_items is None else None),
            ("--steps", max_tokens),
            ("--temperature", temperature),
            ("--seed", args.seed),
        ):
            if val is not None:
                cmd.extend([flag, str(val)])

        print("Running:", " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, cwd=ROOT, check=True)
    else:
        if dataset_items is None:
            raise SystemExit("`--score-only` requires `--dataset <gsm8k_dir_or_file>` and an existing `--out-jsonl`.")
        if not out_jsonl.is_file():
            raise SystemExit(f"`--score-only` requires an existing `--out-jsonl` file: {out_jsonl}")

    elapsed_s = round(time.monotonic() - t0, 2)
    records = load_jsonl_records(out_jsonl)

    if dataset_items is not None:
        summary: dict[str, Any] = {
            "mode": "batch",
            "dataset_path": str(args.dataset),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
            **grade_dataset_records(dataset_items, records),
        }
    else:
        total_tok = sum(int(r.get("decode_tokens", 0)) for r in records)
        mean_tps = (
            sum(float(r.get("decode_tok_s", 0.0)) for r in records) / len(records)
            if records
            else 0.0
        )
        summary = {
            "mode": "batch",
            "prompts_jsonl": str(args.prompts_jsonl),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "completed": len(records),
            "total_decode_tokens": total_tok,
            "mean_decode_tok_s": round(mean_tps, 2),
            "elapsed_s": elapsed_s,
        }

    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_server_mode(args: argparse.Namespace) -> dict[str, Any]:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_url = args.url.rstrip("/")

    def _join_api(suffix: str) -> str:
        if base_url.endswith(suffix):
            return base_url
        if base_url.endswith("/v1") and suffix.startswith("/v1/"):
            return f"{base_url}{suffix[3:]}"
        return f"{base_url}{suffix}"

    if args.lm_eval:
        if not shutil.which("lm_eval"):
            raise SystemExit("`lm_eval` not found on PATH; install optional `lm-eval` (`uv pip install 'lm-eval>=0.4'`).")
        endpoint = _join_api("/v1/chat/completions")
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
        return {"mode": "server", "lm_eval": True, "out": str(args.out)}

    dataset_items: list[dict[str, Any]] | None = None
    prompts: list[dict[str, Any]]
    if args.dataset is not None:
        dataset_items = load_gsm8k_dataset(
            args.dataset,
            limit=args.limit,
            template=args.prompt_template,
            raw_question=args.raw_question,
        )
        prompts = [{"id": it["id"], "prompt": it["prompt"]} for it in dataset_items]
    elif args.prompts_jsonl is not None:
        if not args.prompts_jsonl.is_file():
            raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")
        prompts = load_jsonl_records(args.prompts_jsonl)
        if args.limit > 0:
            prompts = prompts[: args.limit]
    else:
        raise SystemExit(
            "`--mode server` requires `--dataset <gsm8k_dir_or_file>`, `--prompts-jsonl <path>`, or `--lm-eval`."
        )

    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        if dataset_items is None:
            raise SystemExit("`--score-only` requires `--dataset <gsm8k_dir_or_file>` and an existing `--out-jsonl`.")
        if not out_jsonl.is_file():
            raise SystemExit(f"`--score-only` requires an existing `--out-jsonl` file: {out_jsonl}")
        existing_records = load_jsonl_records(out_jsonl)
        needs_leading_newline = False
    elif args.resume:
        existing_records, needs_leading_newline = prepare_resume_jsonl(out_jsonl)
    else:
        existing_records = []
        needs_leading_newline = False

    done_ids = {canonical_id_key(r["id"]) for r in existing_records if "id" in r}

    t0 = time.monotonic()
    if not args.score_only:
        default_max_toks = args.max_tokens if args.max_tokens is not None else (1024 if dataset_items else 128)
        default_temp = args.temperature if args.temperature is not None else 0.0
        mode_flag = "a" if args.resume and out_jsonl.is_file() else "w"
        with out_jsonl.open(mode_flag, encoding="utf-8") as fout:
            if mode_flag == "a" and needs_leading_newline:
                fout.write("\n")
                fout.flush()
            for idx, item in enumerate(prompts):
                raw_id = item.get("id")
                rec_id = raw_id if raw_id is not None else idx
                if args.resume and canonical_id_key(rec_id) in done_ids:
                    continue
                text = str(item["prompt"])
                max_toks = int(item.get("max_tokens", default_max_toks))
                temp = float(item.get("temperature", default_temp))
                eff_system = item.get("system") if item.get("system") is not None else args.system
                eff_seed = item.get("seed") if item.get("seed") is not None else args.seed
                eff_no_think = bool(item.get("no_think", args.no_think))

                if args.api == "anthropic":
                    endpoint = _join_api("/v1/messages")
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
                    if eff_system is not None:
                        payload["system"] = str(eff_system)
                    if eff_seed is not None:
                        payload["seed"] = int(eff_seed)
                    if eff_no_think:
                        payload["thinking"] = {"type": "disabled"}
                    resp = post_json(endpoint, payload, headers, timeout=args.timeout)
                    blocks = resp.get("content", [])
                    generated_text = "".join(
                        str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                    )
                    finish_reason = str(resp.get("stop_reason") or "")
                    decode_tokens = int(resp.get("usage", {}).get("output_tokens", 0))
                else:
                    endpoint = _join_api("/v1/chat/completions")
                    headers = {"Content-Type": "application/json"}
                    messages: list[dict[str, str]] = []
                    if eff_system is not None:
                        messages.append({"role": "system", "content": str(eff_system)})
                    messages.append({"role": "user", "content": text})
                    payload = {
                        "model": args.model,
                        "max_tokens": max_toks,
                        "temperature": temp,
                        "messages": messages,
                    }
                    if eff_seed is not None:
                        payload["seed"] = int(eff_seed)
                    if eff_no_think:
                        payload["enable_thinking"] = False
                    resp = post_json(endpoint, payload, headers, timeout=args.timeout)
                    choices = resp.get("choices", [])
                    msg = choices[0].get("message", {}) if choices else {}
                    generated_text = str(msg.get("content") or "")
                    finish_reason = str(choices[0].get("finish_reason") or "") if choices else ""
                    decode_tokens = int(resp.get("usage", {}).get("completion_tokens", 0))

                rec = {
                    "id": rec_id,
                    "generated_text": generated_text,
                    "finish_reason": finish_reason,
                    "decode_tokens": decode_tokens,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    elapsed_s = round(time.monotonic() - t0, 2)
    records = load_jsonl_records(out_jsonl)

    if dataset_items is not None:
        summary: dict[str, Any] = {
            "mode": "server",
            "api": args.api,
            "url": base_url,
            "model": args.model,
            "dataset_path": str(args.dataset),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
            **grade_dataset_records(dataset_items, records),
        }
    else:
        summary = {
            "mode": "server",
            "api": args.api,
            "url": base_url,
            "model": args.model,
            "limit": args.limit,
            "completed": len(records),
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
        }

    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Level 2 evaluation runner with built-in progressive GSM8K grading (offline batch or live server)."
    )
    ap.add_argument("--mode", choices=("batch", "server"), default="batch", help="Execution mode")
    ap.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="GSM8K dataset path (`.jsonl`, `.parquet`, or HF dataset directory) for built-in accuracy grading",
    )
    ap.add_argument("--prompts-jsonl", type=Path, default=None, help="Raw input prompts JSONL file")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Output generations JSONL file")
    ap.add_argument("--out", type=Path, default=Path("results/eval.json"), help="Summary JSON output path")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate first N items (0 = full dataset; e.g. 200 for fast iteration, 0 for full acceptance)",
    )
    ap.add_argument(
        "--prompt-template",
        default=DEFAULT_GSM8K_TEMPLATE,
        help="Format string with `{question}` when converting GSM8K `question` fields",
    )
    ap.add_argument(
        "--raw-question",
        action="store_true",
        help="Send dataset `question` verbatim without wrapping in `--prompt-template`",
    )
    ap.add_argument("--system", default=None, help="Optional system prompt")
    ap.add_argument("--resume", action="store_true", help="Resume interrupted run skipping completed IDs")
    ap.add_argument(
        "--score-only",
        action="store_true",
        help="Grade existing `--out-jsonl` against `--dataset` without running inference",
    )
    ap.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Optional accuracy floor in [0.0, 1.0]; exit non-zero if accuracy < min-accuracy",
    )
    ap.add_argument("--chat", action="store_true", help="Apply HF chat template in batch mode")
    ap.add_argument("--no-think", action="store_true", help="Disable thinking mode (batch and server modes)")
    ap.add_argument("--speculative", action="store_true", help="Enable speculative decoding in batch mode")
    ap.add_argument("--config", type=Path, default=None, help="Optional kern-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target name in kern-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path")
    ap.add_argument("--kernels", type=Path, default=None, help="Optional kernels directory")
    ap.add_argument("--weights", type=Path, default=None, help="Optional weights directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional .kew cache directory")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer directory")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index")
    ap.add_argument("--ram-budget", default=None, help="Optional host RAM budget (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe scratch directory")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max decode tokens per prompt (default 1024 for --dataset)")
    ap.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    # Server mode options
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of `kern-edge serve`")
    ap.add_argument("--api", choices=("openai", "anthropic"), default="openai", help="HTTP endpoint schema")
    ap.add_argument("--model", default="default", help="Model name sent to server API")
    ap.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    ap.add_argument("--lm-eval", action="store_true", help="Delegate to optional `lm_eval` against OpenAI endpoint")
    ap.add_argument("--tasks", default="gsm8k", help="lm-eval task list")
    ap.add_argument("--num-fewshot", type=int, default=8, help="lm-eval few-shot count")
    ap.add_argument("--concurrent", type=int, default=1, help="Concurrent HTTP requests for lm-eval")
    args = ap.parse_args()

    # Resolve all CLI Path args before spawning subprocesses with cwd=ROOT.
    for attr in (
        "dataset",
        "prompts_jsonl",
        "out_jsonl",
        "out",
        "config",
        "manifest",
        "kernels",
        "weights",
        "draft_weights",
        "kew_cache",
        "tokenizer",
        "machine",
        "nvme_dir",
    ):
        val = getattr(args, attr)
        if isinstance(val, Path):
            setattr(args, attr, val.resolve())

    if args.min_accuracy is not None and not (0.0 <= args.min_accuracy <= 1.0):
        raise SystemExit(
            f"`--min-accuracy` must be in [0.0, 1.0] (got {args.min_accuracy}); "
            "pass a fraction such as 0.85, not a percentage."
        )

    summary = run_batch_mode(args) if args.mode == "batch" else run_server_mode(args)

    if args.min_accuracy is not None:
        if "accuracy" not in summary:
            raise SystemExit(
                "`--min-accuracy` requires a graded `--dataset` run (summary has no `accuracy` metric)."
            )
        acc = float(summary["accuracy"])
        if acc < args.min_accuracy:
            raise SystemExit(
                f"GSM8K accuracy {acc:.4f} ({summary['correct']}/{summary['total']}) "
                f"is below --min-accuracy {args.min_accuracy:.4f}"
            )


if __name__ == "__main__":
    main()
