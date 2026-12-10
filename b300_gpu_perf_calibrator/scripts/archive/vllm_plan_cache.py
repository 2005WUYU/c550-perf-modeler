"""Persist a public-contract prediction in the work directory of this vLLM experiment."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter


class ScheduleCache:
    def __init__(self, root, operator, sources, rank):
        fingerprint = sha256()
        files = [
            root / "profiles/c550_operator_profile.json",
            root / "perf_modeler/operator_entry.py",
            *sources,
        ]
        for section in ("core", "schemas", "extractor"):
            files.extend(sorted((root / "perf_modeler" / section).glob("*.py")))
        for path in files:
            fingerprint.update(
                str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0"
            )
        self.directory = root / "plans" / fingerprint.hexdigest() / operator
        self.directory.mkdir(exist_ok=True, parents=True)
        self.timing_log = self.directory / f"worker-{rank}-{os.getpid()}.jsonl"

    def get(self, key, price):
        digest = sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        result_path = self.directory / (digest + ".json")
        if result_path.exists():
            saved = json.loads(result_path.read_text())
            return tuple(saved) if saved is not None else None
        start = perf_counter()
        selected = price()
        elapsed = perf_counter() - start
        # Workers may simultaneously see a new contract. Both estimates use
        # identical inputs and code. Publish only the complete JSON result.
        temporary = self.directory / f"{digest}-{os.getpid()}.tmp"
        temporary.write_text(json.dumps(selected))
        temporary.replace(result_path)
        with self.timing_log.open("a") as log:
            print(
                json.dumps(
                    {
                        "contract": key,
                        "signature": selected,
                        "planner_seconds": elapsed,
                    },
                    separators=(",", ":"),
                ),
                file=log,
            )
        return selected

    def binary(self, signature, compile_in):
        name = "-".join(map(str, signature))
        target = self.directory / (name + ".so")
        if not target.exists():
            staging = self.directory / f"build-{name}-{os.getpid()}"
            compiled = compile_in(staging)
            compiled.replace(target)
        return target
