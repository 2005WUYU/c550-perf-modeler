"""Install a measured operator implementation on the normal vLLM worker before model loading.

Set VLLM_CANDIDATE_MODULE to a Python module exporting install(worker). That function
must retain any dispatch registrations for the lifetime of the worker, or return the
objects that own them. The normal vLLM service does not load this module.
"""
import importlib
import json
import os
from pathlib import Path


def __getattr__(name):
    if name != "CandidateWorker":
        raise AttributeError(name)

    module, _, class_name = os.environ["VLLM_CANDIDATE_BASE"].rpartition(".")
    original = getattr(importlib.import_module(module), class_name)

    class CandidateWorker(original):
        def init_device(self, *args, **kwargs):
            result = super().init_device(*args, **kwargs)
            candidate = importlib.import_module(os.environ["VLLM_CANDIDATE_MODULE"])
            self._operator_registrations = candidate.install(self)

            record = {
                "rank": self.rank,
                "process": os.getpid(),
                "base": os.environ["VLLM_CANDIDATE_BASE"],
                "candidate_module": candidate.__name__,
            }
            directory = Path(os.environ["VLLM_CANDIDATE_RECORDS"])
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"candidate-worker-{self.rank}-{os.getpid()}.json"
            path.write_text(json.dumps(record, indent=2) + "\n")
            return result

    return CandidateWorker
