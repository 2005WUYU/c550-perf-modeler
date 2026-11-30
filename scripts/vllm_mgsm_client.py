"""Measure a vLLM service on the Chinese MGSM-Rev2 test set using streamed answers."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

DATA_SOURCE = (
    "https://raw.githubusercontent.com/google-research-datasets/MGSM-Rev2/"
    "5f091edeae66ebc605ac4f98dca07a6c345f0060/MGSM-Rev2/mgsm_zh.tsv"
)
INSTRUCTION = "请解答下面的数学题。最后单独写一行“答案：数值”，用阿拉伯数字，不带单位。"
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def final_number(text):
    lines = text.strip().splitlines()
    last = lines[-1].strip() if lines else ""
    match = re.fullmatch(r"(?:答案\s*[：:]\s*)?(" + NUMBER + r")[。.]?", last)
    return Decimal(match[1].replace(",", "")) if match else None


def read_questions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        return [(index, prompt, answer) for index, (prompt, answer) in enumerate(rows, 1)]


def generate(base_url, model, item, max_tokens, origin, cache_salt=None):
    question_id, question, expected = item
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": INSTRUCTION + "\n" + question}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    request = Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = last = None
    finish = None
    usage = {}
    fragments = []
    started = perf_counter()
    with urlopen(request, timeout=300) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", ()):
                delta = choice["delta"]
                if delta.get("reasoning_content"):
                    raise ValueError("Service emitted reasoning tokens with enable_thinking=False")
                if delta.get("content"):
                    last = perf_counter()
                    if first is None:
                        first = last
                    fragments.append(delta["content"])
                finish = choice.get("finish_reason") or finish
    end = perf_counter()
    if first is None or finish is None or "completion_tokens" not in usage:
        raise ValueError(f"Question {question_id} returned an incomplete stream or missing token usage")
    count = usage["completion_tokens"]
    text = "".join(fragments)
    answer = final_number(text)
    return {
        "id": question_id,
        "request_start_s": started - origin,
        "request_end_s": end - origin,
        "ttft_ms": (first - started) * 1000,
        "tpot_ms": (last - first) * 1000 / (count - 1) if count > 1 else None,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": count,
        "finish_reason": finish,
        "output": text,
        "answer": str(answer) if answer is not None else None,
        "expected": expected,
        "correct": answer == Decimal(expected.replace(",", "")),
    }


def summarize(args, questions, rows, duration):
    completed = [row for row in rows if "error" not in row]
    correct = sum(row["correct"] for row in completed)
    tokens = sum(row["completion_tokens"] for row in completed)

    def p50(field):
        values = [row[field] for row in completed if row[field] is not None]
        return median(values) if values else None

    return {
        "model": args.model,
        "source": DATA_SOURCE,
        "license": "CC BY-SA 4.0",
        "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
        "question_ids": [item[0] for item in questions],
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "enable_thinking": False,
        "cache_salt": args.cache_salt,
        "instruction": INSTRUCTION,
        "wall_s": duration,
        "requested": len(rows),
        "completed": len(completed),
        "correct": correct,
        "accuracy": correct / len(questions),
        "length_stops": sum(row["finish_reason"] == "length" for row in completed),
        "unparsed": sum(row["answer"] is None for row in completed),
        "output_tokens": tokens,
        "output_tokens_per_s": tokens / duration,
        "ttft_ms_p50": p50("ttft_ms"),
        "tpot_ms_p50": p50("tpot_ms"),
        "timing_scope": (
            "Client receipt of visible text. TPOT uses first to last text chunk "
            "divided by generated tokens minus one."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON summary; sibling JSONL contains responses")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--ids", help="Comma-separated one-based question IDs for a diagnostic window")
    parser.add_argument("--cache-salt", help="A separate prefix-cache namespace for this pass")
    args = parser.parse_args()
    questions = read_questions(args.dataset)
    if args.ids:
        questions = [questions[int(index) - 1] for index in args.ids.split(",")]

    rows = []
    origin = perf_counter()
    with args.output.with_suffix(".jsonl").open("x", encoding="utf-8", buffering=1) as log:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(generate, args.base_url, args.model, item, args.max_tokens, origin, args.cache_salt): item[0]
                for item in questions
            }
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as error:
                    row = {"id": futures[future], "error": str(error)}
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)

    report = summarize(args, questions, rows, perf_counter() - origin)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("question_ids", "instruction")}, ensure_ascii=False))
    return int(report["completed"] != len(questions))


if __name__ == "__main__":
    raise SystemExit(main())
