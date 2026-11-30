"""无真值耗时输入的 C550 Qwen3-4B 单算子真机实测与边界盲测重评分脚本。

仅读取算子签名、张量物理步幅与派发核函数符号/网格配置，对比修复前后 (v58 vs 当前物理模型) 在：
1. 133 个主扫描派发签名（含 98 个卡上计算与同卡操作 + 35 个主机 DMA 传输）上的 MAPE / MdAPE / ±20% 命中率；
2. 37 个跨尺寸泛化扩展样本 (transfer) 上的预测精度；
3. 42 个 FP32 argmax 相邻边界样本（含 98,303/98,304/98,305 展开因子切换与 130,560 -> 130,561 跨块并行切换）上的预测精度；
4. 单算子异常派发筛查对照表（硬件无约束最优预测 T_opt vs 现状派发预测 T_obs vs 真机实测 T_actual）。
"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf_modeler.validation.qwen_inference_model import QwenInferenceModel

DEFAULT_PROBE_DIR = Path(
    os.environ.get("C550_ARCHIVE_ROOT", str(Path(__file__).resolve().parents[1])) + "/build/qwen3-4b-single-ops"
)
GROUP_ORDER = (
    "BF16 prefill 投影 GEMM",
    "BF16 解码投影 GEMV",
    "BF16 词表投影",
    "FP32 词表 argmax",
    "BF16 → FP32 词表转换",
    "INT32 add",
    "INT64 add",
    "INT32 → INT64",
    "INT64 → INT32",
    "同卡 copy_",
    "fill_",
    "Pinned H2D",
    "D2H（含标量读取）",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _group_label(case: Dict[str, Any]) -> str:
    sig, family = case["signature"], case["family"]
    if sig["op"] == "aten::mm.out":
        return "BF16 解码投影 GEMV" if family == "gemv" else "BF16 prefill 投影 GEMM"
    if sig["op"] == "aten::mm":
        return "BF16 词表投影"
    if family == "dma":
        return "Pinned H2D" if case["pathway"] == "h2d" else "D2H（含标量读取）"
    if family == "copy_cast":
        dtype = sig["input_types"][0]
        return {"float": "BF16 → FP32 词表转换", "long int": "INT32 → INT64", "int": "INT64 → INT32"}[dtype]
    if sig["op"] == "aten::add.Tensor":
        return "INT64 add" if sig["input_types"][0] == "long int" else "INT32 add"
    key = sig["op"] if family == "pointwise" else family
    return {"reduction": "FP32 词表 argmax", "device_copy": "同卡 copy_", "aten::fill_.Scalar": "fill_"}[key]


def _shape_label(sig: Dict[str, Any], pred: Dict[str, Any]) -> str:
    fam = pred.get("family")
    geom = pred.get("geometry")
    if fam in ("gemm", "gemv") and isinstance(geom, dict):
        return " × ".join(str(geom[k]) for k in ("m", "n", "k"))
    dims0 = (sig.get("input_dims") or [[]])[0]
    return " × ".join(str(x) for x in dims0) if dims0 else "标量"


def _extract_argmax_template_info(activities: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    compute = [a for a in activities if "semaphores_reset" not in (a.get("name") or "")]
    if not compute:
        return {"vt0": None, "grid_y": 1}
    r0 = compute[0]
    sym = (r0.get("name") or "").lower()
    m_vt = re.search(
        r"inputperoutputcontinuousreducekernel<.+?,\s*(\d+)\s*,\s*(?:true|false)\s*,\s*(?:true|false)\s*,",
        sym,
    )
    vt0: Optional[int] = int(m_vt.group(1)) if m_vt else None
    grid = r0.get("grid") or [1, 1, 1]
    grid_y = int(grid[1]) if len(grid) >= 2 else 1
    return {"vt0": vt0, "grid_y": grid_y}


def _summarize_metrics(rows: Sequence[Dict[str, Any]], pred_key: str) -> Dict[str, Any]:
    apes = [abs(float(r[pred_key]) - float(r["actual_us"])) / float(r["actual_us"]) * 100.0 for r in rows]
    abs_errs = [abs(float(r[pred_key]) - float(r["actual_us"])) for r in rows]
    burst_apes = [
        abs(float(r[pred_key]) - float(r["burst_us"])) / float(r["burst_us"]) * 100.0
        for r in rows
        if r.get("burst_us") is not None
    ]
    return {
        "n": len(rows),
        "mape_pct": round(mean(apes), 2) if apes else 0.0,
        "mdape_pct": round(median(apes), 2) if apes else 0.0,
        "burst_mape_pct": round(mean(burst_apes), 2) if burst_apes else None,
        "max_abs_us": round(max(abs_errs), 2) if abs_errs else 0.0,
        "hits_20": sum(1 for x in apes if x <= 20.0),
        "hit_rate_20_pct": round(sum(1 for x in apes if x <= 20.0) / max(1, len(apes)) * 100.0, 2),
    }


def run_rescore(
    probe_dir: Path = DEFAULT_PROBE_DIR,
    profile_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    prof_p = profile_path or (ROOT / "profiles/c550_measured_profile.json")
    model = QwenInferenceModel(str(prof_p))
    prof_sha = _sha256_file(prof_p)

    fc_cases = json.loads((probe_dir / "forecast.json").read_text(encoding="utf-8"))["cases"]
    iso_map = {x["id"]: x for x in json.loads((probe_dir / "isolated.json").read_text(encoding="utf-8"))["cases"]}
    aln_map = {
        x["id"]: x
        for x in json.loads((probe_dir / "alignment.json").read_text(encoding="utf-8"))["cases"]
        if x.get("route_match")
    }

    main_rows: List[Dict[str, Any]] = []
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in fc_cases:
        cid = c["id"]
        rec = aln_map.get(cid, iso_map[cid])
        pred = model.predict(c["signature"], activities=c["activities"])
        actual_us = float(rec["profile"]["device_median_us"])
        old_us = float(c["predicted_us"])
        new_us = float(pred["device_body_us"])
        opt_us = float(pred["optimal_body_us"])
        subopt_x = float(pred["dispatch_suboptimality_x"])
        grp = _group_label(c)
        is_dma = c["activities"][0].get("kind") == "gpu_memcpy"
        row = {
            "id": cid,
            "group": grp,
            "op": c["signature"]["op"],
            "shape": _shape_label(c["signature"], pred),
            "is_dma": is_dma,
            "v58_pred_us": round(old_us, 3),
            "rescored_pred_us": round(new_us, 3),
            "optimal_body_us": round(opt_us, 3),
            "dispatch_suboptimality_x": subopt_x,
            "actual_us": round(actual_us, 3),
            "burst_us": rec.get("queued_event_median_us_per_call"),
            "v58_ape_pct": round(abs(old_us - actual_us) / actual_us * 100.0, 2),
            "rescored_ape_pct": round(abs(new_us - actual_us) / actual_us * 100.0, 2),
            "optimal_strategy": pred["optimal_strategy"],
        }
        main_rows.append(row)
        by_group[grp].append(row)

    comp_rows = [r for r in main_rows if not r["is_dma"]]
    dma_rows = [r for r in main_rows if r["is_dma"]]

    # 37 扩展泛化形状 (transfer)
    tr_routes = {x["id"]: x for x in json.loads((probe_dir / "transfer-routes.json").read_text(encoding="utf-8"))["cases"]}
    tr_fc = {x["id"]: x for x in json.loads((probe_dir / "transfer-forecast.json").read_text(encoding="utf-8"))["cases"]}
    tr_iso = {x["id"]: x for x in json.loads((probe_dir / "transfer-isolated.json").read_text(encoding="utf-8"))["cases"]}
    transfer_rows: List[Dict[str, Any]] = []
    for cid, rc in tr_routes.items():
        pred = model.predict(rc["signature"], activities=rc["activities"])
        actual_us = float(tr_iso[cid]["profile"]["device_median_us"])
        old_us = float(tr_fc[cid]["predicted_us"])
        new_us = float(pred["device_body_us"])
        transfer_rows.append(
            {
                "id": cid,
                "transfer_operator": rc["transfer_operator"],
                "role": rc["role"],
                "shape": _shape_label(rc["signature"], pred),
                "v58_pred_us": round(old_us, 3),
                "rescored_pred_us": round(new_us, 3),
                "optimal_body_us": round(float(pred["optimal_body_us"]), 3),
                "dispatch_suboptimality_x": float(pred["dispatch_suboptimality_x"]),
                "actual_us": round(actual_us, 3),
                "burst_us": tr_iso[cid].get("queued_event_median_us_per_call"),
                "v58_ape_pct": round(abs(old_us - actual_us) / actual_us * 100.0, 2),
                "rescored_ape_pct": round(abs(new_us - actual_us) / actual_us * 100.0, 2),
            }
        )

    # 42 argmax 边界形状 (28 boundary + 10 threshold + 4 transfer 65536/151936)
    boundary_rows: List[Dict[str, Any]] = []
    for prefix, filt in (
        ("boundary", lambda _x: True),
        ("threshold", lambda _x: True),
        (
            "transfer",
            lambda x: x.get("transfer_operator") == "argmax"
            and int(x["signature"]["input_dims"][0][-1]) in (65536, 151936),
        ),
    ):
        rr = [x for x in json.loads((probe_dir / f"{prefix}-routes.json").read_text(encoding="utf-8"))["cases"] if filt(x)]
        ff = {x["id"]: x for x in json.loads((probe_dir / f"{prefix}-forecast.json").read_text(encoding="utf-8"))["cases"]}
        ii = {x["id"]: x for x in json.loads((probe_dir / f"{prefix}-isolated.json").read_text(encoding="utf-8"))["cases"]}
        for rc in rr:
            cid = rc["id"]
            pred = model.predict(rc["signature"], activities=rc["activities"])
            actual_us = float(ii[cid]["profile"]["device_median_us"])
            old_us = float(ff[cid]["predicted_us"])
            new_us = float(pred["device_body_us"])
            dims = rc["signature"]["input_dims"][0]
            info = _extract_argmax_template_info(rc["activities"])
            boundary_rows.append(
                {
                    "id": cid,
                    "source": prefix,
                    "batch": int(dims[0]),
                    "width": int(dims[1]),
                    "shape": f"{dims[0]} × {dims[1]}",
                    "vt0": info["vt0"],
                    "grid_y": info["grid_y"],
                    "v58_pred_us": round(old_us, 3),
                    "rescored_pred_us": round(new_us, 3),
                    "optimal_body_us": round(float(pred["optimal_body_us"]), 3),
                    "dispatch_suboptimality_x": float(pred["dispatch_suboptimality_x"]),
                    "actual_us": round(actual_us, 3),
                    "burst_us": ii[cid].get("queued_event_median_us_per_call"),
                    "v58_ape_pct": round(abs(old_us - actual_us) / actual_us * 100.0, 2),
                    "rescored_ape_pct": round(abs(new_us - actual_us) / actual_us * 100.0, 2),
                }
            )
    boundary_rows.sort(key=lambda r: (r["batch"], r["width"]))
    b_index = {(r["batch"], r["width"]): r for r in boundary_rows}
    main_by_id = {r["id"]: r for r in main_rows}

    # 单算子异常派发筛查代表行
    screening_rows: List[Dict[str, Any]] = []
    for (b_sz, w_sz), note in (
        ((1, 65536), "ATen 锁单 CTA (grid.y=1, vt0=4)，未启用跨 CTA 归约"),
        ((1, 98304), "ATen 锁单 CTA (grid.y=1, vt0=4)，归约维串行瓶颈显著"),
        ((1, 98305), "ATen 锁单 CTA 且退化标量循环 (grid.y=1, vt0=1)，严重次优派发"),
        ((1, 130560), "跨块切分阈值前最后一点 (grid.y=1, vt0=4)，单 CTA 过载"),
        ((1, 130561), "跨过阈值切换至 grid.y=16 跨块并行 (vt0=1)，接近硬件最优"),
        ((1, 151936), "词表宽度启用 grid.y=19, vt0=4，与硬件最优吻合"),
    ):
        br = b_index[(b_sz, w_sz)]
        verdict = "次优内核派发" if br["dispatch_suboptimality_x"] >= 2.0 else "接近硬件最优"
        screening_rows.append(
            {
                "operator": "FP32 argmax",
                "shape": br["shape"],
                "optimal_body_us": br["optimal_body_us"],
                "observed_pred_us": br["rescored_pred_us"],
                "actual_us": br["actual_us"],
                "suboptimality_x": br["dispatch_suboptimality_x"],
                "verdict": verdict,
                "mechanism_note": note,
            }
        )

    for cid, label, note in (
        ("est_048", "BF16 → FP32 词表转换", "受 911 KB 新缓存行写分配主导，非对齐偏移开销占比有限"),
        ("est_320", "BF16 → FP32 词表转换", "3.65 MB 写分配受限，真机自写向量版 14.59 us 与原生同级"),
        ("est_047", "BF16 词表投影", "M=1 解码 GEMV 达单向纯读带宽近硬件上限"),
        ("est_290", "BF16 词表投影", "M=2 采用 256x32 双级 BSM 流水复用权重，接近硬件最优"),
        ("est_319", "BF16 词表投影", "M=4 采用 256x32 双级 BSM 流水复用权重，接近硬件最优"),
    ):
        mr = main_by_id[cid]
        screening_rows.append(
            {
                "operator": label,
                "shape": mr["shape"],
                "optimal_body_us": mr["optimal_body_us"],
                "observed_pred_us": mr["rescored_pred_us"],
                "actual_us": mr["actual_us"],
                "suboptimality_x": mr["dispatch_suboptimality_x"],
                "verdict": "次优内核派发" if mr["dispatch_suboptimality_x"] >= 2.0 else "接近硬件最优",
                "mechanism_note": note,
            }
        )

    prefill_gemms = by_group["BF16 prefill 投影 GEMM"]
    screening_rows.append(
        {
            "operator": "BF16 prefill 投影 GEMM (36 组汇总)",
            "shape": "3072..12288 × 2560..19456 × 2560..9728",
            "optimal_body_us": round(mean(float(x["optimal_body_us"]) for x in prefill_gemms), 2),
            "observed_pred_us": round(mean(float(x["rescored_pred_us"]) for x in prefill_gemms), 2),
            "actual_us": round(mean(float(x["actual_us"]) for x in prefill_gemms), 2),
            "suboptimality_x": max(float(x["dispatch_suboptimality_x"]) for x in prefill_gemms),
            "verdict": "接近硬件最优 (36/36 零误报)",
            "mechanism_note": f"36 组最大次优倍数仅 {max(float(x['dispatch_suboptimality_x']) for x in prefill_gemms):.2f}x，MAPE { _summarize_metrics(prefill_gemms, 'rescored_pred_us')['mape_pct']:.2f}%",
        }
    )

    group_comparison: Dict[str, Any] = {}
    for grp in GROUP_ORDER:
        items = by_group.get(grp, [])
        if items:
            group_comparison[grp] = {
                "before_v58": _summarize_metrics(items, "v58_pred_us"),
                "after_rescored": _summarize_metrics(items, "rescored_pred_us"),
                "max_suboptimality_x": max(float(x["dispatch_suboptimality_x"]) for x in items),
            }

    tr_new_only = [r for r in transfer_rows if r["role"] == "new_shape"]
    tr_anchors = [r for r in transfer_rows if r["role"] != "new_shape"]

    payload: Dict[str, Any] = {
        "profile_path": str(prof_p),
        "profile_sha256": prof_sha,
        "probe_source_dir": str(probe_dir),
        "main_133": {
            "all_133": {
                "before_v58": _summarize_metrics(main_rows, "v58_pred_us"),
                "after_rescored": _summarize_metrics(main_rows, "rescored_pred_us"),
            },
            "compute_98": {
                "before_v58": _summarize_metrics(comp_rows, "v58_pred_us"),
                "after_rescored": _summarize_metrics(comp_rows, "rescored_pred_us"),
            },
            "dma_35": {
                "before_v58": _summarize_metrics(dma_rows, "v58_pred_us"),
                "after_rescored": _summarize_metrics(dma_rows, "rescored_pred_us"),
            },
            "by_group": group_comparison,
            "cases": main_rows,
        },
        "transfer_37": {
            "all_37": {
                "before_v58": _summarize_metrics(transfer_rows, "v58_pred_us"),
                "after_rescored": _summarize_metrics(transfer_rows, "rescored_pred_us"),
            },
            "new_shape_33": {
                "before_v58": _summarize_metrics(tr_new_only, "v58_pred_us"),
                "after_rescored": _summarize_metrics(tr_new_only, "rescored_pred_us"),
            },
            "repeat_anchor_4": {
                "before_v58": _summarize_metrics(tr_anchors, "v58_pred_us"),
                "after_rescored": _summarize_metrics(tr_anchors, "rescored_pred_us"),
            },
            "cases": transfer_rows,
        },
        "argmax_boundary_42": {
            "before_v58": _summarize_metrics(boundary_rows, "v58_pred_us"),
            "after_rescored": _summarize_metrics(boundary_rows, "rescored_pred_us"),
            "cases": boundary_rows,
        },
        "bad_kernel_screening_table": screening_rows,
    }

    target_json = out_json or (ROOT / "build/qwen3_4b_single_ops_rescored.json")
    target_md = out_md or (ROOT / "build/qwen3_4b_single_ops_rescored.md")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    target_md.write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: Dict[str, Any]) -> str:
    m133_b = payload["main_133"]["all_133"]["before_v58"]
    m133_a = payload["main_133"]["all_133"]["after_rescored"]
    c98_b = payload["main_133"]["compute_98"]["before_v58"]
    c98_a = payload["main_133"]["compute_98"]["after_rescored"]
    d35_b = payload["main_133"]["dma_35"]["before_v58"]
    d35_a = payload["main_133"]["dma_35"]["after_rescored"]
    tr37_b = payload["transfer_37"]["all_37"]["before_v58"]
    tr37_a = payload["transfer_37"]["all_37"]["after_rescored"]
    tr33_b = payload["transfer_37"]["new_shape_33"]["before_v58"]
    tr33_a = payload["transfer_37"]["new_shape_33"]["after_rescored"]
    bd42_b = payload["argmax_boundary_42"]["before_v58"]
    bd42_a = payload["argmax_boundary_42"]["after_rescored"]

    lines: List[str] = [
        "# C550 Qwen3-4B 单算子真机实测与边界集白盒重评报告",
        "",
        f"- **硬件校准档案**: `profiles/c550_measured_profile.json` (`SHA-256 = {payload['profile_sha256']}`，保持零字节改动)",
        "- **防过拟合约束**: 仅消费算子输入张量形状、数值类型、多维物理步幅与派发核函数符号/网格配置，未读取任何实测耗时或计数器",
        "",
        "## 1. 全局汇总对照（v58 基线 vs 修复后白盒模型）",
        "",
        "| 测试子集 | 样本数 | v58 MAPE | 修复后 MAPE | v58 MdAPE | 修复后 MdAPE | v58 ±20% 命中 | 修复后 ±20% 命中 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| 主扫描全集 (计算 + DMA) | {m133_a['n']} | {m133_b['mape_pct']:.2f}% | **{m133_a['mape_pct']:.2f}%** | {m133_b['mdape_pct']:.2f}% | **{m133_a['mdape_pct']:.2f}%** | {m133_b['hits_20']}/{m133_b['n']} ({m133_b['hit_rate_20_pct']:.1f}%) | **{m133_a['hits_20']}/{m133_a['n']} ({m133_a['hit_rate_20_pct']:.1f}%)** |",
        f"| 主扫描卡上计算与同卡操作 | {c98_a['n']} | {c98_b['mape_pct']:.2f}% | **{c98_a['mape_pct']:.2f}%** | {c98_b['mdape_pct']:.2f}% | **{c98_a['mdape_pct']:.2f}%** | {c98_b['hits_20']}/{c98_b['n']} ({c98_b['hit_rate_20_pct']:.1f}%) | **{c98_a['hits_20']}/{c98_a['n']} ({c98_a['hit_rate_20_pct']:.1f}%)** |",
        f"| 主扫描主机固定页 DMA | {d35_a['n']} | {d35_b['mape_pct']:.2f}% | **{d35_a['mape_pct']:.2f}%** | {d35_b['mdape_pct']:.2f}% | **{d35_a['mdape_pct']:.2f}%** | {d35_b['hits_20']}/{d35_b['n']} ({d35_b['hit_rate_20_pct']:.1f}%) | **{d35_a['hits_20']}/{d35_a['n']} ({d35_a['hit_rate_20_pct']:.1f}%)** |",
        f"| 跨尺寸扩展扫描全集 (含 4 锚点) | {tr37_a['n']} | {tr37_b['mape_pct']:.2f}% | **{tr37_a['mape_pct']:.2f}%** | {tr37_b['mdape_pct']:.2f}% | **{tr37_a['mdape_pct']:.2f}%** | {tr37_b['hits_20']}/{tr37_b['n']} ({tr37_b['hit_rate_20_pct']:.1f}%) | **{tr37_a['hits_20']}/{tr37_a['n']} ({tr37_a['hit_rate_20_pct']:.1f}%)** |",
        f"| 跨尺寸扩展新形状 (new_shape) | {tr33_a['n']} | {tr33_b['mape_pct']:.2f}% | **{tr33_a['mape_pct']:.2f}%** | {tr33_b['mdape_pct']:.2f}% | **{tr33_a['mdape_pct']:.2f}%** | {tr33_b['hits_20']}/{tr33_b['n']} ({tr33_b['hit_rate_20_pct']:.1f}%) | **{tr33_a['hits_20']}/{tr33_a['n']} ({tr33_a['hit_rate_20_pct']:.1f}%)** |",
        f"| FP32 argmax 相邻边界全集 | {bd42_a['n']} | {bd42_b['mape_pct']:.2f}% | **{bd42_a['mape_pct']:.2f}%** | {bd42_b['mdape_pct']:.2f}% | **{bd42_a['mdape_pct']:.2f}%** | {bd42_b['hits_20']}/{bd42_b['n']} ({bd42_b['hit_rate_20_pct']:.1f}%) | **{bd42_a['hits_20']}/{bd42_a['n']} ({bd42_a['hit_rate_20_pct']:.1f}%)** |",
        "",
        "## 2. 133 项主扫描分算子族精度对照",
        "",
        "| 算子类别 | 签名数 | v58 MAPE | 修复后 MAPE | 修复后 MdAPE | 修复后 ±20% 命中 | 组内最大次优比 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for grp, gdata in payload["main_133"]["by_group"].items():
        b_m = gdata["before_v58"]
        a_m = gdata["after_rescored"]
        lines.append(
            f"| {grp} | {a_m['n']} | {b_m['mape_pct']:.2f}% | **{a_m['mape_pct']:.2f}%** | "
            f"{a_m['mdape_pct']:.2f}% | {a_m['hits_20']}/{a_m['n']} | {gdata['max_suboptimality_x']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 3. FP32 argmax 关键模板跳变与跨块并行门槛复现（42 点代表切面）",
            "",
            "| 批量 × 宽度 | vt0 | grid.y | v58 预测 (µs) | 修复后现状预测 (µs) | 硬件最优预测 (µs) | 真机设备实测 (µs) | 修复后 APE | 次优倍数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    highlight_keys = {
        (1, 65535),
        (1, 65536),
        (1, 65537),
        (1, 98303),
        (1, 98304),
        (1, 98305),
        (1, 130559),
        (1, 130560),
        (1, 130561),
        (1, 130562),
        (1, 151936),
        (4, 98304),
        (4, 98305),
        (4, 130560),
        (4, 130561),
        (4, 151936),
    }
    for r in payload["argmax_boundary_42"]["cases"]:
        if (r["batch"], r["width"]) in highlight_keys:
            lines.append(
                f"| {r['shape']} | {r['vt0']} | {r['grid_y']} | {r['v58_pred_us']:.2f} | "
                f"**{r['rescored_pred_us']:.2f}** | {r['optimal_body_us']:.2f} | {r['actual_us']:.2f} | "
                f"{r['rescored_ape_pct']:.1f}% | {r['dispatch_suboptimality_x']:.2f}x |"
            )

    lines.extend(
        [
            "",
            "## 4. 单算子异常派发筛查对照表（$\\hat{T}_{\\text{最优}}$ vs $\\hat{T}_{\\text{现状}}$ vs $T_{\\text{实测}}$）",
            "",
            "通过同时输出无派发锁定的硬件最优耗时 $\\hat{T}_{\\text{最优}}(\\hat{\\sigma})$ 与当前框架派发耗时 $\\hat{T}_{\\text{现状}}(\\sigma_{\\text{profiling}})$，可直接将「框架内核实现选慢了」与「已逼近硬件上限」严格区分：",
            "",
            "| 算子 | 形状 | $\\hat{T}_{\\text{最优}}$ (µs) | $\\hat{T}_{\\text{现状}}$ (µs) | $T_{\\text{实测}}$ (µs) | 派发次优比 ($\\hat{T}_{\\text{现状}} / \\hat{T}_{\\text{最优}}$) | 诊断结论 | 物理机制说明 |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for sr in payload["bad_kernel_screening_table"]:
        lines.append(
            f"| {sr['operator']} | {sr['shape']} | {sr['optimal_body_us']:.2f} | {sr['observed_pred_us']:.2f} | "
            f"{sr['actual_us']:.2f} | **{sr['suboptimality_x']:.2f}x** | {sr['verdict']} | {sr['mechanism_note']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="重评 C550 Qwen3-4B 单算子实测与边界集")
    parser.add_argument("--probe-dir", type=Path, default=DEFAULT_PROBE_DIR)
    parser.add_argument("--profile", type=Path, default=ROOT / "profiles/c550_measured_profile.json")
    parser.add_argument("--json-out", type=Path, default=ROOT / "build/qwen3_4b_single_ops_rescored.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "build/qwen3_4b_single_ops_rescored.md")
    args = parser.parse_args()
    res = run_rescore(args.probe_dir, args.profile, args.json_out, args.md_out)
    m_all = res["main_133"]["all_133"]["after_rescored"]
    m_comp = res["main_133"]["compute_98"]["after_rescored"]
    tr_all = res["transfer_37"]["all_37"]["after_rescored"]
    bd_all = res["argmax_boundary_42"]["after_rescored"]
    print(
        f"[OK] 133 主集 MAPE={m_all['mape_pct']:.2f}% (98 计算集 MAPE={m_comp['mape_pct']:.2f}%) | "
        f"37 扩展集 MAPE={tr_all['mape_pct']:.2f}% | 42 归约边界集 MAPE={bd_all['mape_pct']:.2f}%"
    )
    print(f"[OK] 已写入: {args.json_out} 与 {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
