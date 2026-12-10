"""Build an operator timeline and a duration-free dispatch inventory from rank traces."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perf_modeler.core.comm_overlap_model import estimate_comm_device_kernel_us, mccl_protocol_from_symbol
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind


def peer_timing(rank_kernels):
    """Pair ranks by collective submission order on this host's Kineto clock."""
    start_spreads, end_spreads, last_rank_durations = [], [], []
    last_rank_is_shortest = 0
    for events in zip(*rank_kernels, strict=True):
        starts = [event["ts"] for event in events]
        ends = [event["ts"] + event["dur"] for event in events]
        last_rank = max(events, key=lambda event: event["ts"])
        start_spreads.append(max(starts) - min(starts))
        end_spreads.append(max(ends) - min(ends))
        last_rank_durations.append(last_rank["dur"])
        last_rank_is_shortest += last_rank["dur"] == min(event["dur"] for event in events)
    return {
        "同次调用数": len(start_spreads),
        "各卡开始跨度中位数 (μs)": round(median(start_spreads), 3),
        "各卡结束跨度中位数 (μs)": round(median(end_spreads), 3),
        "最晚开始的卡的设备耗时中位数 (μs)": round(median(last_rank_durations), 3),
        "最晚开始的卡用时最短的次数": last_rank_is_shortest,
    }


def make_case(rank, item, profile, forecasts):
    op = item["op"]
    elements = item["elements"]
    world = rank["world"]
    prim = op.replace("_", "")
    size = elements * 2
    payload = size * world if op == "all_gather" else size
    stage = StageNode("collective", op, StageKind.COLLECTIVE_COMM, (), comm_primitive=prim, comm_world_size=world)
    samples = item["kernels"]
    event = samples[len(samples) // 2]
    symbol = event["name"]
    protocol = mccl_protocol_from_symbol(symbol)
    # Prior shape-only model, plus conditional estimates. The tree LL implementation
    # has no dedicated latency model; its generic LL estimate is explicitly labeled.
    prior = estimate_comm_device_kernel_us(stage, payload, profile)
    body = estimate_comm_device_kernel_us(stage, payload, profile, protocol=protocol)
    geometry = dict(event["args"], kineto_ts_us=event["ts"])
    policy = {"派发符号": symbol, "核名解析": protocol, "旧无符号预测 (μs)": round(prior, 3),
              "每卡输入 (B)": size, "计价载荷 (B)": payload, "来源": "独立探针的实际 MCCL 派发符号，硬件微探针计价"}
    if "_TREE_" in symbol.upper():
        policy["模型覆盖"] = "通用 LL 估算。树形归约的逐级时延模型待验证。"
    durations = [e["dur"] for e in samples]
    analysis = f"实测核体中位数 {median(durations):.3f} μs。旧无符号预测 {prior:.3f} μs。"
    if forecasts:
        forecast = forecasts[op, elements]
        body = forecast["kernel_us"]
        protocol = forecast["protocol_forecast"]
        policy = {"事前协议": protocol, "事前依据": forecast["resolved_shape"], "实测派发符号": symbol}
        label = "事前未能确定协议，采用默认模型估计" if protocol == "auto" else "事前派发预测 " + protocol
        analysis = f"{label}。预测 {body:.3f} μs，设备核中位数 {median(durations):.3f} μs。"
    return {
        "case_id": f"r{rank['rank']}-{op}-{elements}", "op": op, "shapes": {"单卡输入": [elements]},
        "dtype": "bf16", "actual": {"samples_us": durations,
            "events": [{"name": symbol, "start_us": 0, "duration_us": event["dur"],
                        "stream": geometry["stream"], "details": geometry}],
            "details": {"rank": rank["rank"], "物理 GPU": rank["physical_gpu"], "PyTorch": rank["pytorch"],
                        "取样": f"3 次预热，连续 eager 提交 {len(samples)} 次。展示顺序中间一次，计时保留各 rank 到达偏差。",
                        "正确性": "所有输出元素与已知 rank 和或按 rank 排列的输入一致。"}},
        "prediction": {"predicted_us": round(body, 3),
                       "events": [{"name": protocol + " " + op, "start_us": 0, "duration_us": round(body, 3),
                                   "details": policy}], "policy": policy},
        "analysis": analysis
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"build/operator_rounds/111-mccl-dispatch.json")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--library-info", type=Path, help="MCCL release and tuning-file metadata from the measured node")
    parser.add_argument("--forecast", type=Path, help="score the shape-only predictions recorded before capture")
    args = parser.parse_args()
    forecast_doc = json.loads(args.forecast.read_text()) if args.forecast else {}
    forecasts = {(c["op"], c["elements"]): c for c in forecast_doc.get("cases", [])}
    profile = HardwareProfile.load_json(str(ROOT / "profiles/c550_measured_profile.json"))
    cases = []
    symbols = defaultdict(set)
    for path in args.archives:
        peers = defaultdict(list)
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                rank = json.load(archive.extractfile(member))
                for item in rank["cases"]:
                    case = make_case(rank, item, profile, forecasts)
                    cases.append(case)
                    key = item["op"], item["elements"] * 2
                    symbols[key].update(e["name"] for e in item["kernels"])
                    peers[key].append((case, item["kernels"]))
        for group in peers.values():
            summary = peer_timing([kernels for _, kernels in group])
            for case, _ in group:
                case["actual"]["details"]["同序号调用的跨卡时间对照"] = summary
    report = {"round_id": args.out.stem, "device": "MetaX C550 · .111 · TP4",
              "description": "MACA 3.7 MCCL C API 默认派发，四卡 BF16。独立消息长度与对齐度对照。",
              "notes": ["只设置启动通信器的网卡和日志级别。通信算法和协议由 MCCL 自行选择。",
                        "每个 rank 的时间坐标单独归零。跨卡开始和结束跨度来自同机 Kineto 时间戳，按各 rank 的集合通信提交顺序配对。"],
              "sources": [str(p) for p in args.archives], "cases": cases}
    library = json.loads(args.library_info.read_text()) if args.library_info else None
    if library:
        report["library"] = library
    if args.forecast:
        report["description"] = "独立留出消息的事前派发与设备时长预测，同一次 C550 探针核验。auto 表示协议未决。"
        report["sources"].append(str(args.forecast))
        report["forecast_utc"] = forecast_doc["generated_utc"]
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.inventory:
        entries = [{"op": op, "bytes_per_rank": size, "symbols": sorted(names)}
                   for (op, size), names in sorted(symbols.items())]
        dispatch = {"device": "MetaX C550", "arch": "xcore1002", "software": "MACA 3.7",
                    "link": "metaxlink", "world": rank["world"], "dtype": "bf16",
                    "observations": entries, "sources": report["sources"]}
        if library:
            dispatch["library"] = library
        args.inventory.write_text(json.dumps(dispatch, indent=2) + "\n")
    print(len(cases), "rank-local cases")


if __name__ == "__main__":
    main()
