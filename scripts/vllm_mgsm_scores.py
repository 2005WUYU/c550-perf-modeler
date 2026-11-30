"""Score final-line numeric answers after rendering simple Markdown decoration."""
import argparse
from collections import Counter
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re

from vllm_mgsm_client import final_number


def unstyle(text):
    text = text.strip()
    for mark in ("**", "__", "*", "_", "`"):
        if text.startswith(mark) and text.endswith(mark) and len(text) > 2 * len(mark):
            return unstyle(text[len(mark):-len(mark)])
    return text


def answer_value(text):
    lines = text.strip().splitlines()
    last = lines[-1].strip() if lines else ""
    last = re.sub(r"^#{1,6}\s+", "", last)
    last = re.sub(r"^答案\s*[：:]\s*", "", unstyle(last))
    return final_number(unstyle(last))


def score(path):
    with gzip.open(path, "rt") as src:
        rows = [json.loads(line) for line in src]
    counts = Counter()
    changed = []
    for row in rows:
        if "output" not in row:
            counts["request_error"] += 1
            continue
        value = answer_value(row["output"])
        correct = value == Decimal(row["expected"].replace(",", ""))
        counts["strict_correct"] += int(row["correct"])
        counts["formatted_correct"] += int(correct)
        counts["formatted_unparsed"] += int(value is None)
        if value is not None and row["answer"] is None:
            changed.append({"id": row["id"], "answer": str(value), "correct": correct,
                            "expected": row["expected"], "finish_reason": row["finish_reason"]})
    return {"requests": len(rows), **counts, "recovered_final_numbers": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("responses", nargs="+", type=Path)
    args = parser.parse_args()
    result = {
        "criterion": "Numeric equality on the final nonempty line. Strip Markdown heading and "
                     "balanced emphasis/code markers, then the optional answer label.",
        "arms": {p.name: score(p) for p in args.responses},
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
