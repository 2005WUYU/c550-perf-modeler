"""Enumerate MoE child calls with routing counts captured inside their own parent forward."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import ceil, prod
from itertools import accumulate
from pathlib import Path
import tarfile

from source_operator_round import DEFAULT_PROFILE, ROOT
from perf_modeler.core.grouped_matrix import grouped_matrix_work
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType

ROUND = "vllm-expert-routing-98935"
EVIDENCE = ROOT / "build/operator_evidence"
ARCHIVE = EVIDENCE / "vllm-moe-98901-expert-capture.tar.gz"
ALIGN = "_moe_C::moe_align_block_size"
GEMM = "vllm::mctlassEx_fused_moe_bf16_gemm"


def materialize():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    expression = read_tensor_function("def expert_mm(a,b,ends):\n    return torch._grouped_mm(a,b,ends)")
    histograms, contracts, cases = {}, {}, []
    counts, by_rank = Counter(), Counter()
    grouped_work_totals = Counter()
    covered_spans = set()
    with tarfile.open(ARCHIVE) as archive:
        members = [m for m in archive if m.name.startswith("inner-context/contracts/contracts-")
                   and m.name.endswith(".json.gz")]
        def sequence(member):
            rank, pid, step = Path(member.name).name.removeprefix("contracts-").split(".")[0].split("-")
            return int(rank), int(pid), int(step)
        for member in sorted(members, key=sequence):
            span = json.loads(gzip.decompress(archive.extractfile(member).read()))
            blocks = {}
            for ordinal, call in enumerate(span["calls"]):
                contract = span["contracts"][call["id"]]
                op = contract["schema"].split("(",1)[0]
                if op not in (ALIGN,GEMM):
                    continue
                parent = call["parent"]
                histogram = {int(e):v for e,v in span["expert_histograms"][parent].items() if v}
                counts[op] += 1
                by_rank[(span["rank"],op)] += 1
                covered_spans.add(member.name)
                session_parent = f"rank{span['rank']}/{parent}"
                histograms[session_parent] = histogram
                contracts[call["id"]] = contract
                args = contract["args"]
                assignments = sum(histogram.values())
                details = dict(archive_member=member.name, rank=span["rank"], worker_pid=span["pid"],
                               step=span["step"], phase=span["phase"], span_start_ns=span["start_ns"],
                               call_ordinal_zero_based=ordinal, marker=call["marker"], parent=parent,
                               contract_id=call["id"], histogram_ref=session_parent,
                               total_routing_assignments=assignments, nonempty_experts=len(histogram),
                               kernel_time_us=None, source_ordered_topk_ids=None)
                if op == ALIGN:
                    ids, experts, block, sorted_ids, expert_ids, padded, mapping = args
                    if mapping is not None or prod(ids["shape"]) != assignments:
                        raise ValueError(f"Alignment has a different routing domain at {call['marker']}")
                    pad = sum(ceil(n/block)*block for n in histogram.values())
                    blocks[parent] = (block, call["marker"])
                    details.update(expert_count=experts, row_block=block, row_buffer_capacity=sorted_ids["shape"][0],
                                   total_padded_rows=pad, padding_rows=pad-assignments,
                                   allocated_expert_block_entries=expert_ids["shape"][0],
                                   nonempty_expert_blocks=pad//block, actual_sorted_token_ids=None,
                                   actual_expert_ids_order=None, actual_num_tokens_post_pad=None)
                    strategy = "由同一次路由各专家行数推导有效块和填充行数"
                    shapes = [*ids["shape"], block]
                else:
                    m,n,k,experts,capacity,topk = args[:6]
                    block, align_marker = blocks[parent]
                    if assignments != args[6]["shape"][0]*topk or max(histogram)>=experts:
                        raise ValueError(f"Grouped projection and its router disagree at {call['marker']}")
                    lengths = [histogram.get(e, 0) for e in range(experts)]
                    kt = extract_kernel_spec(expression, {
                        "a": {"shape":[assignments,k], "dtype":"bf16"},
                        "b": {"shape":[experts,k,n], "dtype":"bf16",
                              "strides":[args[7]["stride"][i] for i in (0,2,1)]},
                        "ends": {"shape":[experts], "dtype":"int32", "values":list(accumulate(lengths))},
                    })
                    tag, = kt.tags["ragged_grouped_mm"]
                    if tag["group_lengths"] != lengths or tag["group_mnk"] != [None,n,k]:
                        raise ValueError(f"KernelSpec and recorded expert counts disagree at {call['marker']}")
                    work = grouped_matrix_work(histogram.values(), n, k, DType.BF16, profile,
                                               distinct_input_rows=m, row_tile=block,
                                               packed_row_capacity=capacity, weight_output=args[16])
                    candidate = work["selected"]
                    details.update(K=k,N=n,M_argument=m, declared_topk=topk, expert_count=experts,
                                   kernelspec_semantics=tag["mode"], kernelspec_logical_flops=tag["logical_mma_flops"],
                                   semantic_packing="按专家计数构造的逻辑紧凑行矩阵。原生 token 读取顺序未知。",

                                   routed_weight_epilogue=args[16], align_marker=align_marker,
                                   row_block=block, row_buffer_capacity=capacity,
                                   total_padded_rows=candidate["padded_rows"], padding_rows=candidate["padding_rows"],
                                   nonempty_expert_blocks=candidate["active_expert_blocks"],
                                   useful_flops=work["useful_flops"],
                                   row_padded_logical_flops=2*candidate["padded_rows"]*n*k,
                                   candidate_padded_flops=candidate["padded_flops"],
                                   candidate_column_tile=candidate["block_n"],
                                   realized_native_tile=None, actual_token_addresses=None)
                    grouped_work_totals.update(assignments=assignments,useful_flops=work["useful_flops"],
                                               row_padding=candidate["padding_rows"])
                    strategy = "ragged_grouped_mm，每个非空专家计算 [M_e,K] × [K,N]"
                    shapes = [m,n,k]
                case_id = f"r{span['rank']}-p{span['pid']}-s{span['step']}-i{ordinal}"
                cases.append(dict(case_id=case_id,op=op,shapes=shapes,dtype="bf16" if op==GEMM else "int32",
                                  prediction=dict(predicted_us=None,events=[],policy={"工作量口径":strategy}),
                                  actual=dict(events=[],samples_us=[],details=details)))
    summary = dict(round_id=ROUND, archive=str(ARCHIVE.relative_to(ROOT)), archive_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(),
                   archive_partition="inner-context/contracts", captured_members=len(covered_spans),
                   matched_forwards=len(histograms), distinct_contracts=len(contracts), total_calls=len(cases),
                   calls_per_op=counts, calls_per_rank={str(rank):{op:by_rank[rank,op] for op in (ALIGN,GEMM)}
                                                        for rank in sorted({rank for rank,_ in by_rank})},
                   aggregate_grouped_work=dict(grouped_work_totals),
                   ordering="按 rank、worker PID、step 和该 step 中 Dispatcher 的序号排列。各 rank 独立。",
                   semantics="M_e 来自本次 router 的直方图。align 的 block_size 来自其实际输入。"
                             "每个专家行数分别向上对齐；GEMM 的列分块仅用于候选工作量。")
    path = EVIDENCE / f"{ROUND}-calls.json.gz"
    with gzip.open(path,"wt",encoding="utf-8") as f:
        json.dump(dict(summary=summary,cases=cases,histograms=histograms,contracts=contracts),
                  f,ensure_ascii=False,separators=(",",":"))
    summary["case_artifact"] = str(path.relative_to(ROOT))
    (EVIDENCE/f"{ROUND}-summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    manifest = dict(round_id=ROUND,device="C550",
                    description="MoE 同次前向的专家行数与原始调用 · 2,304 个 GEMM 和 1,152 个路由对齐",
                    notes=[summary["semantics"],summary["ordering"],
                           "存档给出每个专家的路由行数。具体 token 顺序、输出索引的值和逐核时间没有随该批契约保存。"],
                    case_artifact=path.name, summary=summary, cases=[dict(case_id=c["case_id"]) for c in cases])
    (ROOT/"build/operator_rounds"/f"{ROUND}.json").write_text(json.dumps(manifest,ensure_ascii=False,separators=(",",":"))+"\n")
    print(summary["calls_per_op"], summary["calls_per_rank"], len(histograms), len(contracts))


if __name__ == "__main__":
    materialize()
