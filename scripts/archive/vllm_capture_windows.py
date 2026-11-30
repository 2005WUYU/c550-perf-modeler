"""Capture both TP rank timelines and matched input/output metadata on a vLLM service."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen


def control(base_url, action):
    request = Request(f"{base_url.rstrip('/')}/{action}", method="POST")
    with urlopen(request, timeout=180) as response:
        response.read()


def run_requests(args, directory, name, question_ids, concurrency, tokens):
    client = Path(__file__).with_name("vllm_mgsm_client.py")
    cmd = [sys.executable, str(client), "--base-url", args.base_url, "--dataset", str(args.dataset),
         "--model", args.model, "--ids", ",".join(map(str, question_ids)),
         "--concurrency", str(concurrency), "--max-tokens", str(tokens),
         "--output", str(directory / f"{name}.json")]
    if args.cache_salt:
        cmd.extend(["--cache-salt", args.cache_salt])
    subprocess.run(cmd, check=True)


def collect(args, name, ids, concurrency, tokens):
    out = args.work_dir / "windows" / f"{args.mode}-{name}"
    out.mkdir(parents=True, exist_ok=False)
    profile_dir = args.work_dir / "profiles"
    metadata_flag = args.work_dir / "contracts" / "active"
    before = set(profile_dir.rglob("*.gz"))

    if args.mode == "metadata":
        metadata_flag.touch()
        try:
            run_requests(args, out, name, ids, concurrency, tokens)
        finally:
            metadata_flag.unlink(missing_ok=True)
        return
    if args.mode in ("contract", "mapping"):
        metadata_flag.touch()
    try:
        control(args.base_url, "start_profile")
        try:
            run_requests(args, out, name, ids, concurrency, tokens)
        finally:
            control(args.base_url, "stop_profile")
    finally:
        if args.mode in ("contract", "mapping"):
            metadata_flag.unlink(missing_ok=True)

    files = []
    for source in sorted(set(profile_dir.rglob("*.gz")) - before):
        relative = source.relative_to(profile_dir)
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        files.append(str(relative))
    print(json.dumps({"window": name, "question_ids": ids, "traces": files, "mode": args.mode}), flush=True)


def collect_metadata(args):
    out = args.work_dir / "windows" / "routes"
    out.mkdir(parents=True, exist_ok=False)
    active = args.work_dir / "contracts" / "active"
    routing = args.work_dir / "contracts" / "routing"
    routing.touch()
    active.touch()
    try:
        run_requests(args, out, "routes", [156, 108], 2, 4)
    finally:
        active.unlink(missing_ok=True)
        routing.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["routing", "metadata", "contract", "native", "candidate", "combined", "kv", "mapping"])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    parser.add_argument("--window", choices=["b1", "b2", "b4"], action="append")
    parser.add_argument("--cache-salt", help="Independent prefix-cache namespace for this pass")
    args = parser.parse_args()

    if args.mode == "routing":
        collect_metadata(args)
        return
    windows = [
        ("b1", [87, 132], 1, 20),
        ("b2", [23, 92, 146, 209], 2, 24),
        ("b4", [61, 75, 90, 121, 167, 184, 193, 239], 4, 24),
    ]
    if args.mode == "mapping":
        windows = [
            ("b1", [87], 1, 4),
            ("b2", [23, 92], 2, 4),
            ("b4", [61, 75, 90, 121], 4, 4),
        ]
    for name, ids, concurrency, tokens in windows:
        if args.window is None or name in args.window:
            collect(args, name, ids, concurrency, tokens)


if __name__ == "__main__":
    main()
