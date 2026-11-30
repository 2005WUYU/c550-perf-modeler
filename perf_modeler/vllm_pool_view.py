"""Read the full-pool summary and load detailed forecasts on demand."""

import gzip
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

EVIDENCE = Path(__file__).resolve().parents[1] / "build/operator_evidence"
ACTIVE_POOL = EVIDENCE / "vllm-pool-current.json"


def pool_name(round_number=None):
    if round_number is not None:
        return f"vllm-pool-{round_number:d}"
    if ACTIVE_POOL.exists():
        return json.loads(ACTIVE_POOL.read_bytes())["bundle"]
    return "vllm-pool-98971"


@lru_cache(maxsize=1)
def _summary(path, mtime):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def pool_summary(round_number=None):
    path = EVIDENCE / (pool_name(round_number) + ".json.gz")
    return _summary(path, path.stat().st_mtime_ns)


def pool_program(program_id, round_number=None):
    if len(program_id) != 64 or any(c not in "0123456789abcdef" for c in program_id):
        return None
    with ZipFile(EVIDENCE / (pool_name(round_number) + "-programs.zip")) as archive:
        try:
            return json.loads(archive.read(program_id + ".json"))
        except KeyError:
            return None
