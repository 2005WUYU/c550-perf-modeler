"""Pin each torchrun worker before importing torch or initializing MACA queues."""
import os
import sys
from pathlib import Path

rank = int(os.environ["LOCAL_RANK"])
visible = os.getenv("MACA_VISIBLE_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES")
physical = visible.split(",")[rank] if visible else str(rank)
os.environ.update(MACA_VISIBLE_DEVICES=physical,CUDA_VISIBLE_DEVICES=physical,
                  C550_LOCAL_RANK=str(rank),LOCAL_RANK="0")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from perf_modeler.cli import main
sys.exit(main())
