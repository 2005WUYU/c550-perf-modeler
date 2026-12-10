"""Compare matched requests and graph outputs for two full vLLM runs."""
import argparse
from decimal import Decimal
import gzip
import json
from pathlib import Path
from statistics import median

from vllm_mgsm_client import final_number
from vllm_mgsm_scores import answer_value


def responses(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return {row["id"]: row for row in map(json.loads, stream)}


def grade(row):
    """Score both protocols from the original response, including Markdown in the last line."""
    expected = Decimal(row["expected"].replace(",", ""))
    strict = final_number(row["output"])
    numeric = answer_value(row["output"])
    lines = row["output"].strip().splitlines()
    return {
        "last_line": lines[-1] if lines else "",
        "strict_answer": str(strict) if strict is not None else None,
        "numeric_answer": str(numeric) if numeric is not None else None,
        "strict_correct": strict == expected,
        "numeric_correct": numeric == expected,
    }


def paired_scores(pairs):
    questions = []
    for a, b in pairs:
        if Decimal(a["expected"].replace(",", "")) != Decimal(b["expected"].replace(",", "")):
            raise ValueError(f"Question {a['id']} has different gold answers across runs")
        questions.append({
            "id": a["id"], "expected": a["expected"], "identical_text": a["output"] == b["output"],
            "native": grade(a), "candidate": grade(b),
        })
    grading = {}
    for rule in ("strict", "numeric"):
        flag = rule + "_correct"
        answer = rule + "_answer"
        grading[rule] = {
            "both_correct": sum(q["native"][flag] and q["candidate"][flag] for q in questions),
            "correct_native_only": [q["id"] for q in questions if q["native"][flag] and not q["candidate"][flag]],
            "correct_candidate_only": [q["id"] for q in questions if q["candidate"][flag] and not q["native"][flag]],
            "same_answer": sum(
                q["native"][answer] is not None and q["candidate"][answer] is not None
                and Decimal(q["native"][answer]) == Decimal(q["candidate"][answer]) for q in questions
            ),
        }
    return grading, questions


def compare(native, candidate, *, include_questions=False):
    pairs = [
        (native[index], candidate[index])
        for index in sorted(native.keys() & candidate.keys())
        if "error" not in native[index] and "error" not in candidate[index]
    ]
    identical = [(a, b) for a, b in pairs if a["output"] == b["output"]]
    grading, questions = paired_scores(pairs)
    counts = {
        "complete_pairs": len(pairs),
        "identical_text": len(identical),
        "same_completion_length": sum(a["completion_tokens"] == b["completion_tokens"] for a, b in pairs),
        "same_parsed_final_answer": grading["strict"]["same_answer"],
        "correct_native_only": grading["strict"]["correct_native_only"],
        "correct_candidate_only": grading["strict"]["correct_candidate_only"],
    }
    deltas = {}
    for field in ("ttft_ms", "tpot_ms"):
        values = [b[field] - a[field] for a, b in identical if a[field] is not None and b[field] is not None]
        deltas[field] = {"pairs": len(values), "median_candidate_minus_native_ms": median(values) if values else None}
    result = {"counts": counts, "identical_text_paired_latency": deltas, "grading": grading}
    if include_questions:
        result["questions"] = questions
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = compare(responses(args.native), responses(args.candidate))
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
