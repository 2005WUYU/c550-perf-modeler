"""Run the normal CLI in an isolated GPU worker; leave after its files are closed."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.cli import main

from perf_modeler.c550_harness.maca_capture import close_worker_streams

code = main()
close_worker_streams()
sys.stdout.flush()
sys.stderr.flush()
# MACA 3.7 may block reacquiring its shared queue pool during PyTorch's destructor
# chain, after all events, native streams and output files have already closed.
os._exit(int(code or 0))
