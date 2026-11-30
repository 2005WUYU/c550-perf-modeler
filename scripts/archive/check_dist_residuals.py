"""Identify remaining threads of the exact host MCCL test PIDs and lower their CPU priority."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import socket

host=socket.gethostname()
out=[]
for directory in ("mccl-world16", "mccl-world16-rail1"):
    folder=Path("build/distributed")/directory
    for log in sorted(folder.glob("rank*.log")):
        raw=log.read_text(errors="replace")
        match=re.search(re.escape(host)+r":(\d+):\d+\s+\[",raw)
        if not match: continue
        pid=int(match.group(1))
        root=Path(f"/proc/{pid}")
        row={"rank":int(log.stem[4:]),"source":str(log),"tgid":pid,"threads":[]}
        out.append(row)
        try:
            stat=(root/"stat").read_text()
            name=stat[stat.find("(")+1:stat.rfind(")")]
            state=stat[stat.rfind(")")+2]
            cmdline=(root/"cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")
        except FileNotFoundError:
            row["state"]="exited"
            continue
        row.update(name=name,leader_state=state,cmdline=cmdline)
        # Both the MCCL-emitted host PID & this test executable's Linux comm must agree.
        # A dying Linux threaded process retains the executable's truncated comm.
        if name!="native_collectiv"[:15] or (cmdline and "build/distributed/native_collective_check " not in cmdline):
            row["state"]="pid_owned_by_other_command"
            continue
        if state!="Z" and not log.with_suffix(".exit").exists():
            row["state"]="runner_active"
            continue
        row["state"]="residual"
        for task in (root/"task").iterdir():
            tid=int(task.name)
            try:
                status=(task/"status").read_text()
                ts=re.search(r"^State:\s+(.*)$",status,re.M).group(1)
                rec={"tid":tid,"state":ts,"nice_before":os.getpriority(os.PRIO_PROCESS,tid),
                     "scheduler_before":os.sched_getscheduler(tid)}
                row["threads"].append(rec)
                if not ts.startswith("Z"):
                    try:
                        os.setpriority(os.PRIO_PROCESS,tid,19)
                        os.sched_setscheduler(tid,os.SCHED_IDLE,os.sched_param(0))
                        rec["action"]="nice19_sched_idle"
                    except OSError as e: rec["error"]=str(e)
                rec["nice_after"]=os.getpriority(os.PRIO_PROCESS,tid)
                rec["scheduler_after"]=os.sched_getscheduler(tid)
            except (ProcessLookupError,FileNotFoundError):
                continue
dest=Path("build/distributed/evidence")/host.split("-")[-1]/"native-mccl-processes.json"
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(json.dumps({"host":host,"recorded_at":datetime.now(timezone.utc).isoformat(),"runs":out},indent=2))
print({r["state"]:sum(x["state"]==r["state"] for x in out) for r in out})
