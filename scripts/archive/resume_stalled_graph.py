"""Resume one worker after an observed driver capture timeout, keeping its Event result."""
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

shard = int(sys.argv[1])
container = sys.argv[2]
card = shard % 8
rank = shard // 8
root = Path("/workspace/c550-perf-modeler")
base = root / "build/layout24"
log = base / "logs" / f"single_{shard}.log"
report = base / "shards" / f"c550_shard_{shard}.json"
where = Path(str(report) + ".cases")
seen = {}
while not report.is_file():
    text = log.read_text(errors="replace")
    matches = list(re.finditer(r"^\[\d+ \d+/\d+\] (\S+) (\S+)$", text, re.M))
    if matches:
        match = matches[-1]
        op, config = match.groups()
        tail = text[match.end():]
        if tail.count("ioctl create queue block timeout") >= 2:
            query = subprocess.run(["docker", "top", container, "-eo", "pid,args"], capture_output=True, text=True)
            pattern = r"^\s*(\d+)\s+\S*python -u scripts/run_single_worker\.py run-suite .*--shard-id " + str(shard) + r" "
            pid_line = re.search(pattern, query.stdout, re.M)
            if pid_line:
                pid = int(pid_line.group(1))
                stack = subprocess.run(["py-spy","dump","-p",str(pid)], capture_output=True, text=True)
                if "capture_end" in stack.stdout and seen.get((op,config)) != pid:
                    seen[(op,config)] = pid
                    marker = where / f"{shard:02d}-{op}-{config}.graph-timeout.txt"
                    marker.write_text("Driver queue creation repeatedly timed out at Graph capture_end.\n" +
                                      tail[-900:] + "\n" + stack.stdout)
                    print(f"shard {shard} deferring graph {op} {config} pid {pid}",flush=True)
                    os.kill(pid,signal.SIGKILL)
                    subprocess.run(["docker","exec","-d","-w",str(root),"-e","TORCH_DEVICE_BACKEND_AUTOLOAD=0",
                                    "-e",f"NODE_RANK={rank}","-e","C550_PYTHON=/opt/conda/bin/python",
                                    "-e","C550_SINGLE_CAPTURE_STREAM=1","-e",f"C550_CARDS={card}",
                                    "-e","C550_SHARD_DIR=build/layout24/shards","-e","C550_LOG_DIR=build/layout24/logs",
                                    "-e","OMP_NUM_THREADS=1",container,"bash","scripts/run_single_node.sh"],check=True)
    time.sleep(5)
