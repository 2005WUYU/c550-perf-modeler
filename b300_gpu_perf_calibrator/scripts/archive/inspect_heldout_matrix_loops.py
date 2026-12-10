"""Count archived target LLVM load intrinsics along the actual constant-bound K loops."""
import base64
import gzip
import hashlib
import json
import math
import operator
import re
from collections import Counter
from pathlib import Path

from replay_matrix_issue import ROOT, llvm_source, loads_by_lane_width
from perf_modeler.c550_harness.operator_trace import extract_invocations


def instructions(block):
    return Counter({"ldg_" + width + "B": n for width, n in loads_by_lane_width(block).items()}) + Counter({
        "mma": len(re.findall(r'call [^\n]*?@llvm\.mxc\.mma\.', block)),
        "barrier_shared": block.count("call void @llvm.mxc.barrier.shared()"),
        "llvm_shared_reads": sum(" = load " in l and "addrspace(3)" in l for l in block.splitlines()),
        "llvm_shared_writes": sum("store " in l and "ptr addrspace(3)" in l for l in block.splitlines())})


def dynamic_ir_counts(source):
    name, arguments, body = re.search(r'define cc101 void @(\w+)\(([^\n]*)\)[^\n]*\{(.*?)^\}', source, re.S | re.M).groups()
    entry = str(max(map(int, re.findall(r'%(\d+)', arguments))) + 1)
    parts = re.split(r'^(\d+):', body, flags=re.M)
    blocks = {entry: parts[0], **dict(zip(parts[1::2], parts[2::2]))}
    counts = Counter()
    visits = Counter()
    symbol = {}
    def value(token):
        return symbol.get(token) if token.startswith("%") else int(token)
    block, pred = entry, None
    while block:
        lines = blocks[block]
        visits[block] += 1
        counts.update(instructions(lines))
        for dest, pairs in re.findall(r'(%\d+) = phi i(?:32|64) ([^\n]+)', lines):
            values = {label: v for v, label in re.findall(r'\[ ([%\d-]+), %(\d+) \]', pairs)}
            symbol[dest] = value(values[pred])
        operations = {"add": operator.add, "sub": operator.sub, "eq": operator.eq, "ne": operator.ne}
        for dest, op, a, b in re.findall(r'(%\d+) = (?:icmp )?(add|sub|eq|ne) (?:nuw |nsw )*i(?:32|64) ([%\d-]+), ([%\d-]+)', lines):
            a, b = value(a), value(b)
            symbol[dest] = operations[op](a, b) if a is not None and b is not None else None
        unconditional = re.search(r'br label %(\d+)', lines)
        conditional = re.search(r'br i1 (%\d+), label %(\d+), label %(\d+)', lines)
        if unconditional:
            next_block = unconditional[1]
        elif conditional:
            cond = value(conditional[1])
            if cond is None:
                # Some edge lanes skip output conversion/stores. Follow the common
                # suffix only if both remaining branches have no load or MMA issues.
                pending = list(conditional.groups()[1:])
                touched = set()
                while pending:
                    label = pending.pop()
                    if label in touched:
                        continue
                    touched.add(label)
                    stat = instructions(blocks[label])
                    if stat["mma"] or any(k.startswith("ldg_") for k in stat):
                        raise ValueError(f"data-dependent arm in {name} contains load/MMA")
                    pending.extend(re.findall(r'label %(\d+)', blocks[label]))
                break
            next_block = conditional[2] if cond else conditional[3]
        else:
            break
        pred, block = block, next_block
    return name, dict(visits), dict(counts)


def main():
    raw = ROOT / "build/operator_evidence/source-79143-raw.json.gz"
    data = json.loads(gzip.decompress(raw.read_bytes()))
    results = []
    for case in data["cases"]:
        if "projection" not in case["case_id"]:
            continue
        for implementation, row in case["implementations"].items():
            if not row.get("compiler"):
                continue
            marks = case["markers"][implementation]
            invocations = extract_invocations(case["trace_events"], marks)
            events = invocations[marks[0]]
            kernels = []
            for archive, event in zip(row["compiler"], events):
                digest = archive["binaries"]["mcfatbin"]["sha256"]
                bundle = base64.b64decode(data["compiler_binaries_base64"][digest])
                ir, target = llvm_source(bundle)
                name, visits, counts = dynamic_ir_counts(ir)
                args = event["details"]
                wave_blocks = math.prod(args["grid"]) * math.ceil(math.prod(args["block"]) / 64)
                reads = sum(v for key, v in counts.items() if key.startswith("ldg_"))
                kernels.append(dict(kernel=name, artifact_sha256=digest, target=target, grid=args["grid"], block=args["block"],
                                    basic_block_visits=visits, target_intrinsics_per_wave=counts,
                                    movement="LDG via GPR to shared" if counts.get("llvm_shared_writes") else "LDG via GPR",
                                    target_bsm_intrinsic="ldg" in ir and bool(re.search(r'call [^\n]*@llvm\.mxc\.[^(]*bsm', ir)),
                                    global_wave_loads=wave_blocks * reads))
            sdk = row["isolated_counters"]["sdk_counts"]
            results.append(dict(case_id=case["case_id"], implementation=implementation, kernels=kernels,
                                forecast_global_load_requests=sum(k["global_wave_loads"] for k in kernels),
                                measured_global_load_requests=sdk["global_load_requests"], measured_inst_executed=sdk["inst_executed"]))
    out = raw.with_name("source-79143-lowering.json")
    out.write_text(json.dumps(dict(source=str(raw.relative_to(ROOT)), sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                   scope="Post-measurement target LLVM replay; static wave load requests vs whole closure PMU, no refitting", cases=results),
                   ensure_ascii=False, indent=2) + "\n")
    for r in results:
        print(r["case_id"],r["implementation"],r["forecast_global_load_requests"],r["measured_global_load_requests"],
              [(k["kernel"], k["target_bsm_intrinsic"]) for k in r["kernels"]])


if __name__ == "__main__":
    main()
