"""Launch with torchrun to isolate each GPU before importing the framework."""
import os
import sys
from pathlib import Path
rank=int(os.environ["LOCAL_RANK"])
os.environ.update(MACA_VISIBLE_DEVICES=str(rank),CUDA_VISIBLE_DEVICES=str(rank),C550_LOCAL_RANK=str(rank),LOCAL_RANK="0")
script=Path(__file__).with_name("dist_native_smoke.py")
exec(compile(script.read_bytes(),str(script),"exec"))
