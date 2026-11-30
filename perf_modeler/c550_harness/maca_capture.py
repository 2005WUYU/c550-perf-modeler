"""Capture using one MACA stream on C550 nodes that also serve other jobs."""
import ctypes
import os
from contextlib import contextmanager


@contextmanager
def maca_stream(torch_mod, device):
    runtime = ctypes.CDLL(os.path.join(os.getenv("MACA_PATH", "/opt/maca"), "lib", "libmcruntime.so"))
    handle = ctypes.c_void_p()
    status = runtime.mcStreamCreateWithFlags(ctypes.byref(handle), 1)
    if status != 0:
        raise RuntimeError(f"mcStreamCreateWithFlags returned {status}")
    try:
        yield torch_mod.cuda.ExternalStream(handle.value, device=device)
    finally:
        status = runtime.mcStreamDestroy(handle)
        if status != 0:
            raise RuntimeError(f"mcStreamDestroy returned {status}")


@contextmanager
def capture_single_stream(torch_mod, stream, graph):
    with torch_mod.cuda.stream(stream):
        graph.capture_begin()
        try:
            yield
        finally:
            graph.capture_end()


_worker_streams = {}


def worker_stream(torch_mod, device):
    key = str(device)
    if key not in _worker_streams:
        owner = maca_stream(torch_mod, device)
        _worker_streams[key] = (owner, owner.__enter__())
    return _worker_streams[key][1]


def close_worker_streams():
    while _worker_streams:
        _, (owner, stream) = _worker_streams.popitem()
        owner.__exit__(None, None, None)
