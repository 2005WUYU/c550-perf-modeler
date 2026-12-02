"""平台统一命令行入口与零依赖本地可视化工作台 (CLI & Local Interactive Workbench)。

支持子命令：
  1. calibrate       : 从第 0~5 模块微探针数据拟合导出 C550 硬件校准档案并打印可解释溯源表
  2. blind-validate  : 在严格隔离的第 6 模块真实算子数据上执行防过拟合盲测
  3. predict         : 输入单个算子配置（内置算子 ID 或外部自定义 KernelSpec JSON），输出最优耗时、瓶颈归因与 Top-3 策略
  4. run-suite       : 运行完整 90 算子 × 20 配置 = 1800 测试集（离线预测或 C550 24 卡实测对照）
  5. merge-shards    : 合并 3 台 24 卡 C550 并行分片评测 JSON，生成全局精度与最大偏差诊断报告
  6. list-ops        : 列出 3 大领域 × 3 档难度全部 90 个算子清单
  7. serve           : 启动零第三方依赖本地 HTTP 交互式建模看板（支持目录算子与自定义 JSON 输入）
  8. evaluate-op     : 对外部 PyTorch 算子函数源码（file.py:fn 或 stdin）静态建模评估，输出最优/参考耗时与选定实现明细
"""

import argparse
import json
import os
import sys
from typing import Optional

from .c550_harness.distributed_benchmark_runner import (
    merge_shard_reports,
    run_benchmark_harness,
)
from .calibration.c600_fitter import export_c600_calibration_artifacts
from .calibration.domestic_fitter import export_domestic_calibration_artifacts
from .calibration.fitter import export_c550_calibration_artifacts
from .catalog.registry import (
    generate_operator_configs,
    list_catalog_operators,
)
from .core.engine import PerfModelingPlatform
from .extractor import extract_kernel_spec, load_pytorch_function_from_file
from .schemas.kernel_schema import KernelSpec
from .schemas.profile_schema import HardwareProfile
from .schemas.types import Difficulty, Domain
from .validation.c600_module6_blind_validator import run_c600_module6_blind_validation
from .validation.domestic_module6_blind_validator import run_domestic_module6_blind_validation
from .validation.module6_blind_validator import run_module6_blind_validation
from .webui import serve_workbench


def _cmd_calibrate(args: argparse.Namespace) -> int:
    arch = getattr(args, "arch", "c550")
    if arch in {"ppu", "p800", "ascend910c"}:
        defaults = {
            "ppu": (
                "domestic_gpu_calibrator/ppu_zw810e/ppu_native_results.json",
                "profiles/ppu_zw810e_raw_microprobes_m0_m5.json",
                "profiles/ppu_zw810e_profile.json",
                "domestic_gpu_calibrator/ppu_zw810e/ppu_lib_comm_results.json",
                "domestic_gpu_calibrator/ppu_zw810e/ppu_supplement_results.json",
            ),
            "p800": (
                "domestic_gpu_calibrator/kunlun_p800/p800_results.json",
                "profiles/kunlun_p800_raw_microprobes_m0_m5.json",
                "profiles/kunlun_p800_xpu3_profile.json",
                None,
                None,
            ),
            "ascend910c": (
                "domestic_gpu_calibrator/ascend_910c/ascend910c_results.json",
                "profiles/ascend_910c_raw_microprobes_m0_m5.json",
                "profiles/ascend_910c_profile.json",
                None,
                "domestic_gpu_calibrator/ascend_910c/ascend910c_supplement.json",
            ),
        }
        raw_in, def_raw_out, def_prof_out, lib_comm, sup_p = defaults[arch]
        raw_out = args.raw_out or def_raw_out
        prof_out = args.profile_out or def_prof_out
        prof = export_domestic_calibration_artifacts(
            arch=arch,
            raw_in_path=raw_in,
            raw_m0_m5_out_path=raw_out,
            profile_out_path=prof_out,
            lib_comm_path=lib_comm,
            supplement_path=args.supplement or sup_p,
        )
        print(f"[OK] 已生成 {arch} 原始微探针快照 (M0~M5 物理隔离): {raw_out}")
        print(f"[OK] 已生成 {arch} 校准档案: {prof_out} (profile_id={prof.profile_id})")
        print("\n--- 拟合参数白盒溯源审计表 (严格限定第 0~5 模块与原生硬件微探针) ---")
        for r in prof.fitted_records:
            print(
                f"  {r.param_name:42s} = {r.value:10.3f} {r.unit:13s} "
                f"[{r.tier}] 回代MAPE={r.fit_mape_pct:5.2f}% | {r.formula_desc}"
            )
        gaps = (prof.supplement or {}).get("calibration_gaps", [])
        if gaps:
            print(f"\n--- 待补齐校准缺口 ({len(gaps)} 项) ---")
            for g in gaps:
                print(f"  [{g['priority']}] {g['param_path']}: {g['derivation_basis']}")
        return 0

    if arch == "c600":
        raw_out = args.raw_out or "profiles/c600_raw_microprobes_m0_m5.json"
        profile_out = args.profile_out or "profiles/c600_xcore1600_profile.json"
        prof = export_c600_calibration_artifacts(raw_out, profile_out)
        print(f"[OK] 已生成 C600 原始微探针快照: {raw_out}")
        print(f"[OK] 已生成 C600 校准档案: {profile_out} (profile_id={prof.profile_id})")
        print("\n--- 拟合参数白盒溯源审计表 (严格限定第 0~5 模块与原生硬件微探针) ---")
        for r in prof.fitted_records:
            print(
                f"  {r.param_name:42s} = {r.value:10.3f} {r.unit:13s} "
                f"[{r.tier}] 回代MAPE={r.fit_mape_pct:5.2f}% | {r.formula_desc}"
            )
        gaps = (prof.supplement or {}).get("calibration_gaps", [])
        print(f"\n--- 待真机补齐校准缺口 ({len(gaps)} 项，后续可在实机上逐项替换) ---")
        for g in gaps:
            print(f"  [{g['priority']}] {g['param_path']}: {g['derivation_basis']}")
        return 0

    raw_out = args.raw_out or "profiles/c550_raw_microprobes_m0_m5.json"
    if args.profile_out is None:
        if args.math_library_probe:
            args.profile_out = "build/c550_math_library_profile.json"
        elif args.load_issue_probe:
            args.profile_out = "build/c550_load_issue_profile.json"
        elif args.sdma_probe:
            args.profile_out = "build/c550_active_copy_profile.json"
        elif args.supplement:
            args.profile_out = "profiles/c550_measured_profile.json"
        else:
            args.profile_out = "profiles/c550_xcore1002_profile.json"
    prof = export_c550_calibration_artifacts(raw_out, args.profile_out, args.supplement, args.load_issue_probe, args.math_library_probe)
    if args.sdma_probe:
        from .calibration.active_copy import apply_active_copy_probe
        with open(args.sdma_probe, encoding="utf-8") as handle:
            apply_active_copy_probe(prof, json.load(handle), args.sdma_probe)
        prof.save_json(args.profile_out)
    print(f"[OK] 已生成原始微探针快照: {raw_out}")
    print(f"[OK] 已生成校准档案: {args.profile_out} (profile_id={prof.profile_id})")
    print("\n--- 拟合参数白盒溯源审计表 (严格限定第 0~5 模块与原生硬件微探针) ---")
    for r in prof.fitted_records:
        print(
            f"  {r.param_name:42s} = {r.value:10.3f} {r.unit:13s} "
            f"[{r.tier}] 回代MAPE={r.fit_mape_pct:5.2f}% | {r.formula_desc}"
        )
    return 0


def _cmd_blind_validate(args: argparse.Namespace) -> int:
    arch = getattr(args, "arch", "c550")
    if arch in {"ppu", "p800", "ascend910c"}:
        map_cfg = {
            "ppu": (
                "profiles/ppu_zw810e_profile.json",
                "domestic_gpu_calibrator/ppu_zw810e/ppu_native_results.json",
                "domestic_gpu_calibrator/ppu_zw810e/ppu_lib_comm_results.json",
                None,
                "平头哥 PPU-ZW810E 第 6 模块严格盲测验证报告",
            ),
            "p800": (
                "profiles/kunlun_p800_xpu3_profile.json",
                "domestic_gpu_calibrator/kunlun_p800/p800_results.json",
                None,
                None,
                "昆仑芯 P800 (KL3/XPU3) 第 6 模块严格盲测验证报告",
            ),
            "ascend910c": (
                "profiles/ascend_910c_profile.json",
                "domestic_gpu_calibrator/ascend_910c/ascend910c_results.json",
                None,
                "domestic_gpu_calibrator/ascend_910c/ascend910c_supplement.json",
                "华为昇腾 910C (Ascend910_9382) 第 6 模块严格盲测验证报告",
            ),
        }
        def_prof, raw_full, lib_c, sup_f, title = map_cfg[arch]
        prof = HardwareProfile.load_json(args.profile or def_prof)
        res = run_domestic_module6_blind_validation(prof, raw_full, lib_c, sup_f)
        print("================================================================")
        print(f" {title} (Profile: {prof.profile_id})")
        print("================================================================")
        print(
            f" 定量耗时预测 ({res['num_latency_cases']} 组) : "
            f"MAPE = {res['mape_pct']:.2f}% | MdAPE = {res['mdape_pct']:.2f}% | "
            f"Spearman rho = {res['spearman_rho']:.4f}"
        )
        print(
            f" 策略翻转与排序保序 ({res['num_flip_checks']} 组) : "
            f"胜负判别准确率 = {res['flip_accuracy_pct']:.2f}%"
        )
        print("----------------------------------------------------------------")
        for f in res["flip_checks"]:
            tag = "PASS" if f["correct"] else "FAIL"
            print(f" [{tag}] {f['case']:38s} | {f['detail']}")
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as fp:
                json.dump(res, fp, indent=2, ensure_ascii=False)
            print(f"\n[OK] 盲测完整明细已保存至: {args.json_out}")
        return 0 if res["flip_accuracy_pct"] >= 90.0 else 1

    profile_path = args.profile
    if profile_path is None:
        profile_path = "profiles/c600_xcore1600_profile.json" if arch == "c600" else "profiles/c550_xcore1002_profile.json"
    prof = HardwareProfile.load_json(profile_path)
    is_c600 = arch == "c600" or prof.quota.arch_code == "xcore1600"
    res = run_c600_module6_blind_validation(prof) if is_c600 else run_module6_blind_validation(prof)
    title = "沐曦 C600-U 第 6 模块严格盲测验证报告" if is_c600 else "沐曦 C550 第 6 模块严格盲测验证报告"
    print("================================================================")
    print(f" {title} (Profile: {prof.profile_id})")
    print("================================================================")
    print(
        f" 定量耗时预测 ({res['num_latency_cases']} 组) : "
        f"MAPE = {res['mape_pct']:.2f}% | MdAPE = {res['mdape_pct']:.2f}% | "
        f"Spearman rho = {res['spearman_rho']:.4f}"
    )
    print(
        f" 策略翻转与排序保序 ({res['num_flip_checks']} 组) : "
        f"胜负判别准确率 = {res['flip_accuracy_pct']:.2f}%"
    )
    print("----------------------------------------------------------------")
    for f in res["flip_checks"]:
        tag = "PASS" if f["correct"] else "FAIL"
        print(f" [{tag}] {f['case']:38s} | {f['detail']}")
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2, ensure_ascii=False)
        print(f"\n[OK] 盲测完整明细已保存至: {args.json_out}")
    return 0 if res["flip_accuracy_pct"] >= 90.0 else 1


def _cmd_predict(args: argparse.Namespace) -> int:
    prof = HardwareProfile.load_json(args.profile)
    platform = PerfModelingPlatform(profile=prof, max_candidates_per_dag=args.max_candidates)

    if args.spec_json:
        spec = KernelSpec.load_json(args.spec_json)
        cfg_label = f"External JSON ({args.spec_json})"
    else:
        specs = generate_operator_configs(args.op_id)
        idx = max(0, min(len(specs) - 1, args.config_index))
        spec = specs[idx]
        cfg_label = f"[{idx}] {spec.config_id}"

    if args.dump_spec_json:
        spec.save_json(args.dump_spec_json)
        print(f"[OK] 已导出统一 KernelSpec JSON 契约至: {args.dump_spec_json}")

    rep = platform.evaluate_kernel(spec)

    if args.report_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as fp:
            fp.write(rep.to_json())
        print(f"[OK] 已保存建模寻优输出报告至: {args.report_out}")

    print("================================================================")
    print(f" 算子: {rep.op_name} ({rep.op_id}) | 配置: {cfg_label}")
    print(f" 领域: {rep.domain} | 难度: {rep.difficulty} | 硬件档案: {rep.profile_id}")
    print("================================================================")
    print(
        f" 搜索空间: 共生成 {rep.total_candidates_generated} 个正交候选 -> "
        f"硬约束淘汰 {rep.pruned_candidates_count} 个 -> 合法评估 {rep.valid_candidates_evaluated} 个"
    )
    print(f" 预测可兑现最优耗时 T_hat(sigma_hat) : {rep.optimal_latency_us:.3f} us")
    if rep.unfused_reference_latency_us is not None:
        headroom = rep.unfused_reference_latency_us / max(rep.optimal_latency_us, 1e-6)
        print(
            f" 预测未融合参考路径耗时 T_ref        : {rep.unfused_reference_latency_us:.3f} us "
            f"(定制融合提速潜力 {headroom:.2f}x)"
        )
    if rep.naive_lb_selected_eval:
        print(
            f" 对照松散下界所选策略真实预测耗时   : {rep.naive_lb_selected_eval.predicted_latency_us:.3f} us "
            f"(松散下界账面值 {rep.naive_lb_selected_eval.naive_lower_bound_us:.3f} us)"
        )
    if len(rep.best_per_dag_comparison) > 1:
        print(f" 候选算法图横向竞标最优耗时 (us)    : {rep.best_per_dag_comparison}")

    best = rep.optimal_strategy
    attr = best.attribution
    occ = best.occupancy
    print("\n--- 锁定最优实现策略配置 sigma_hat ---")
    print(f"  {best.strategy.short_summary()}")
    print(
        f"  驻留与资源: Grid={occ.grid_blocks}, Residency={occ.blocks_per_cu_residency} Blks/CU "
        f"({occ.active_waves_per_cu} Waves/CU, 占用率 {attr.cu_occupancy_pct:.1f}%), "
        f"Regs={occ.live_registers_per_thread} (Spill={occ.spill_bytes_per_thread}B), "
        f"SMEM={occ.shared_mem_bytes_per_block}B, 受限源={occ.limiting_resource}"
    )
    if rep.top_k_equivalent_cluster:
        print("\n--- Top-3 等价最优候选策略簇 ---")
        for rank_i, cand in enumerate(rep.top_k_equivalent_cluster[:3], 1):
            c_occ = cand.occupancy
            print(
                f"  #{rank_i}: {cand.predicted_latency_us:.3f} us "
                f"[Res={c_occ.blocks_per_cu_residency}B/CU, Regs={c_occ.live_registers_per_thread}, "
                f"SMEM={c_occ.shared_mem_bytes_per_block}B] | {cand.strategy.short_summary()}"
            )

    print("\n--- 细粒度性能瓶颈归因 ---")
    print(
        f"  主导瓶颈: {attr.primary_bottleneck.value} "
        f"| 次级瓶颈: {attr.secondary_bottleneck.value if attr.secondary_bottleneck else '无'}"
    )
    print(
        f"  有效算力: {attr.achieved_tflops:.2f} TFLOPS (Roofline {attr.compute_roofline_pct:.1f}%) | "
        f"有效 HBM 带宽: {attr.achieved_hbm_bw_gbs:.1f} GB/s (Roofline {attr.memory_roofline_pct:.1f}%)"
    )
    nonzero_shares = {k: v for k, v in attr.category_share_pct.items() if v >= 0.5}
    print(f"  瓶颈份额分解 (%): {nonzero_shares}")
    print("\n--- 研发落地施工建议 ---")
    for tip in attr.actionable_directives:
        print(f"  * {tip}")

    if rep.pruned_samples:
        print("\n--- 典型被硬约束拦截的非法策略示例 ---")
        for pr in rep.pruned_samples[:4]:
            print(f"  [拦截 {pr.violation_code}] {pr.violation_detail}")
    return 0


def _cmd_list_ops(args: argparse.Namespace) -> int:
    dom = Domain(args.domain) if args.domain else None
    diff = Difficulty(args.difficulty) if args.difficulty else None
    entries = list_catalog_operators(domain=dom, difficulty=diff)
    print(f"共匹配 {len(entries)} 个算子（每算子含 20 组配置，共 {len(entries) * 20} 个测试实例）：")
    for idx, e in enumerate(entries, 1):
        print(f"  {idx:2d}. [{e.domain.value:13s} | {e.difficulty.value:7s}] {e.op_id:42s} - {e.name}")
    return 0


def _cmd_run_suite(args: argparse.Namespace) -> int:
    payload = run_benchmark_harness(
        profile_path=args.profile,
        output_json_path=args.json_out,
        output_md_path=args.md_out,
        mode=args.mode,
        domain_filter=args.domain,
        difficulty_filter=args.difficulty,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        max_candidates_per_dag=args.max_candidates,
        timing_backend=args.timing_backend,
        dist_only=bool(args.dist_only),
        resume=args.resume,
        retry_incomplete=args.retry_incomplete,
        warmup=args.warmup,
        iters=args.iters,
    )
    print(
        f"[OK] 已完成 {payload['total_cases_evaluated']} 个算子配置评估，耗时 {payload['elapsed_seconds']}s！"
    )
    print(f"[OK] JSON 明细报告: {args.json_out}")
    print(f"[OK] Markdown 汇总报告: {args.md_out}")
    return 0


def _cmd_merge_shards(args: argparse.Namespace) -> int:
    payload = merge_shard_reports(
        shard_glob=args.shard_glob,
        output_json_path=args.json_out,
        output_md_path=args.md_out,
    )
    print(
        f"[OK] 已合并 {payload['num_shards']} 个分片，汇总 {payload['total_cases_evaluated']} 个评估用例！"
    )
    if payload["measured_count"] > 0:
        print(
            f"[OK] 真机实测对齐 {payload['measured_count']} 组: "
            f"未融合参考口径 MAPE={payload.get('measured_unfused_ref_mape_pct')}% "
            f"(MdAPE={payload.get('measured_unfused_ref_mdape_pct')}%) | "
            f"融合极值口径差值率={payload['measured_mape_pct']}% | "
            f"Spearman={payload['measured_spearman_rho']}"
        )
    print(f"[OK] 汇总 JSON 报告: {args.json_out}")
    print(f"[OK] 汇总 Markdown 报告: {args.md_out}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    host = getattr(args, "host", "127.0.0.1")
    return serve_workbench(profile_path=args.profile, port=args.port, host=host)


def _cmd_extract_spec(args: argparse.Namespace) -> int:
    fn = load_pytorch_function_from_file(args.py_file, args.fn)
    if os.path.isfile(args.inputs):
        with open(args.inputs, "r", encoding="utf-8") as fp:
            raw_inputs = json.load(fp)
    else:
        raw_inputs = json.loads(args.inputs)
    dom = Domain(args.domain) if args.domain else Domain.LLM_INFERENCE
    spec = extract_kernel_spec(fn, raw_inputs, op_id=args.op_id, name=args.name, domain=dom)

    if args.spec_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.spec_out)), exist_ok=True)
        spec.save_json(args.spec_out)
        print(f"[OK] 已从参考函数 {args.fn} 提取并保存 KernelSpec: {args.spec_out}")
    else:
        print(f"[OK] 已从参考函数 {args.fn} 提取 KernelSpec ({len(spec.candidate_dags)} 张候选图: {[d.dag_id for d in spec.candidate_dags]})")

    if args.predict:
        prof = HardwareProfile.load_json(args.profile)
        if spec.tags.get("ragged_grouped_mm"):
            from .operator_entry import evaluate_function
            result = evaluate_function(fn, raw_inputs, profile=prof)
            if args.report_out:
                os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
                with open(args.report_out, "w", encoding="utf-8") as fp:
                    json.dump(result, fp, indent=2, ensure_ascii=False)
            _print_grouped_work(result)
            return 0
        platform = PerfModelingPlatform(profile=prof, max_candidates_per_dag=args.max_candidates)
        rep = platform.evaluate_kernel(spec)
        if args.report_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
            with open(args.report_out, "w", encoding="utf-8") as fp:
                fp.write(rep.to_json())
        print(
            f" 预测最优耗时 T_opt = {rep.optimal_latency_us:.3f} us | "
            f"未融合参考耗时 T_ref = {rep.unfused_reference_latency_us:.3f} us | "
            f"最优图对比 = {rep.best_per_dag_comparison}"
        )
        print(f" 锁定最优策略: {rep.optimal_strategy.strategy.short_summary()}")
    return 0


def _load_json_arg(value: str):
    """将命令行参数按 JSON 文件路径或内联 JSON 字符串解析为 Python 对象。"""
    if os.path.isfile(value):
        with open(value, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return json.loads(value)


def _fmt_us(value) -> str:
    """将耗时数值格式化为简明报告字符串，空值显示为'无'。"""
    return f"{value:.3f} us" if isinstance(value, (int, float)) else "无"


def _print_grouped_work(report) -> None:
    print(report["body_scope"])
    for op in report["grouped_work"]:
        axis = op["mode"][-1].upper()
        print(f"{op['groups']} 组矩阵乘，{axis} 维按 {op['offsets_tensor']} 分段")
        if op["group_lengths"] is None:
            lower, upper = op["logical_mma_flops_range"]
            print(f"分段长度取决于运行时输入，逻辑计算量范围 {lower:,}–{upper:,} FLOP")
        else:
            print(f"分段长度 {op['group_lengths']}，活跃组 {op['active_groups']}，"
                  f"逻辑计算量 {op['logical_mma_flops']:,} FLOP")
    for item in report["independent_group_diagnostics"]:
        print(f"各组独立执行的矩阵乘核体小计 {_fmt_us(item['matrix_body_subtotal_us'])}，"
              f"含各次派发 {_fmt_us(item['matrix_stream_subtotal_us'])}")
        if item["zero_fill_bytes"]:
            print(f"空收缩维输出另需清零 {item['zero_fill_bytes']} B")


def _cmd_evaluate_op(args: argparse.Namespace) -> int:
    from .operator_entry import evaluate_source

    try:
        if args.target == "-":
            code, fn_name = sys.stdin.read(), None
        else:
            path, sep, fn = args.target.rpartition(":")
            if not sep:
                path, fn = args.target, None
            with open(path, "r", encoding="utf-8") as fp:
                code = fp.read()
            fn_name = fn or None
        inputs = _load_json_arg(args.inputs)
        outputs = _load_json_arg(args.outputs) if args.outputs else None
        precision = _load_json_arg(args.precision) if args.precision else None
        deployment = _load_json_arg(args.deployment) if args.deployment else None
        res = evaluate_source(code, inputs, fn_name=fn_name, outputs=outputs, precision=precision, deployment=deployment)
    except Exception as exc:
        print(f"[ERROR] evaluate-op 执行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.report_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2, ensure_ascii=False)
        print(f"[OK] 已保存 evaluate-op 完整结果 JSON 至: {args.report_out}")

    print(f"{res['function']} · C550 静态预测 · {res['profile_id']}")
    for label, contracts in (("输入", res["inputs"]), ("输出", res["outputs"])):
        for contract in contracts:
            print(f"{label} {contract['name']}  shape={contract['shape']}  dtype={contract['dtype']}")
    print(f"精度要求  {json.dumps(res['precision'], ensure_ascii=False)}")
    print(f"舍入语义  {res['rounding_scope']}")
    for group in res["communication_groups"]:
        print(f"通信组 {group['primitive']}  {group['world_size']} 个 rank"
              f"（{group['world_size_source']}） 每 rank {group['per_rank_bytes']} B")
    if res["validation_tolerances"]:
        print(f"真机比较容差（待核验）  {res['validation_tolerances']}")
    if res.get("prediction_status") == "conditional_grouped_work":
        _print_grouped_work(res)
        return 0
    sel = res["selected"]
    print(f"同流摊销 predicted_us = {_fmt_us(res['predicted_us'])}（含设备派发）")
    print(f"核体累计 device_body_us = {_fmt_us(res['device_body_us'])}（{res['body_scope']}）")
    print(f"未融合参考预测 reference_us = {_fmt_us(res['reference_us'])}")
    print(f"候选实现  {sel['dag']}")
    if sel["strategy"] and any(not stage["comm_net_us"] for stage in sel["stages"]):
        strategy, occupancy = sel["strategy"], sel["occupancy"]
        print(f"  tile={strategy['tile_sizes']}  block={strategy['block_threads']}  grid={occupancy['grid_blocks']}"
              f"  活跃 CU={occupancy['active_cu_count']}  向量宽度={strategy['vector_width_bytes']}B"
              f"  乘算/累加={strategy['mul_dtype']}/{strategy['acc_dtype']}")
    for st in sel["stages"]:
        if st["comm_net_us"]:
            print(f"  {st['stage_name']}  通信或传输服务 {st['comm_net_us']:.3f} µs")
            continue
        print(
            f"  {st['stage_name']}: HBM={st['hbm_bytes']:.0f}B, L2={st['l2_bytes']:.0f}B, "
            f"SMEM={st['smem_bytes']:.0f}B | mem_net={st['mem_net_us']:.3f}us, "
            f"comp_net={st['comp_net_us']:.3f}us"
        )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="perf_modeler", description="GPU 算子性能建模与辅助开发寻优平台")
    sub = p.add_subparsers(dest="command", required=True)

    c_cal = sub.add_parser("calibrate", help="从第 0~5 模块微探针原始值拟合生成硬件 Profile")
    c_cal.add_argument("--arch", choices=["c550", "c600", "ppu", "p800", "ascend910c"], default="c550", help="目标硬件架构家族")
    c_cal.add_argument("--raw-out", default=None, help="原始微探针 JSON 输出路径")
    c_cal.add_argument("--profile-out", default=None, help="硬件校准档案输出路径")
    c_cal.add_argument("--supplement", default=None, help="单节点或合并后的 C550 原生补测微探针 JSON")
    c_cal.add_argument("--sdma-probe", help="可选的 C550 活跃流连续 D2D 微探针 JSON")
    c_cal.add_argument("--math-library-probe", help="paired FP32 math library service microbenchmark JSON or JSON.gz")
    c_cal.add_argument("--load-issue-probe", help="C550 热地址 wave 全局读吞吐微探针 JSON 或 JSON.gz")
    c_cal.set_defaults(func=_cmd_calibrate)

    c_val = sub.add_parser("blind-validate", help="在第 6 模块隔离实测数据上执行防过拟合盲测")
    c_val.add_argument("--arch", choices=["c550", "c600", "ppu", "p800", "ascend910c"], default="c550", help="目标盲测架构")
    c_val.add_argument("--profile", default=None, help="待验证硬件校准档案路径")
    c_val.add_argument("--json-out", default=None, help="盲测结果 JSON 输出路径")
    c_val.set_defaults(func=_cmd_blind_validate)

    c_prd = sub.add_parser("predict", help="评估单个算子配置（目录算子或外部自定义 KernelSpec JSON）")
    c_prd.add_argument("--profile", default="profiles/c550_xcore1002_profile.json")
    c_prd.add_argument("--op-id", default="llm_c01_spec_tree_paged_fp8_gqa")
    c_prd.add_argument("--config-index", type=int, default=10)
    c_prd.add_argument("--spec-json", default=None, help="外部自定义业务 KernelSpec JSON 输入路径")
    c_prd.add_argument("--dump-spec-json", default=None, help="将当前算子契约导出为标准 JSON 文件模板")
    c_prd.add_argument("--report-out", default=None, help="将完整 ModelingReport 保存至指定 JSON 路径")
    c_prd.add_argument("--max-candidates", type=int, default=300)
    c_prd.set_defaults(func=_cmd_predict)

    c_lst = sub.add_parser("list-ops", help="查看 90 个标准测试集算子列表")
    c_lst.add_argument("--domain", choices=[d.value for d in Domain], default=None)
    c_lst.add_argument("--difficulty", choices=[d.value for d in Difficulty], default=None)
    c_lst.set_defaults(func=_cmd_list_ops)

    c_run = sub.add_parser("run-suite", help="运行 90×20=1800 全量测试集（离线建模或 C550 真机验证）")
    c_run.add_argument("--profile", default="profiles/c550_xcore1002_profile.json")
    c_run.add_argument("--mode", choices=["offline-predict", "c550-verify"], default="offline-predict")
    c_run.add_argument("--domain", choices=[d.value for d in Domain], default=None)
    c_run.add_argument("--difficulty", choices=[d.value for d in Difficulty], default=None)
    c_run.add_argument("--shard-id", type=int, default=0)
    c_run.add_argument("--num-shards", type=int, default=1)
    c_run.add_argument("--max-candidates", type=int, default=240)
    c_run.add_argument(
        "--timing-backend",
        choices=["event", "graph", "both"],
        default="event",
        help="C550 真机计时后端：event (冷态 L2 冲刷 Event) / graph (CUDAGraph 静态捕获重放) / both",
    )
    c_run.add_argument(
        "--dist-only",
        action="store_true",
        help="仅筛选含跨卡集合通信或点对点 RDMA 阶段的算子执行（供 torchrun 多机进程组验证快速调用）",
    )
    c_run.add_argument("--resume", action="store_true", help="复用相同测量设置及设备上的逐例单卡记录")
    c_run.add_argument("--retry-incomplete", action="store_true", help="续跑时只重试缺失的计时后端，原轮次记入历史")
    c_run.add_argument("--warmup", type=int, default=5)
    c_run.add_argument("--iters", type=int, default=20)
    c_run.add_argument("--json-out", default="build/c550_1800_suite_predictions.json")
    c_run.add_argument("--md-out", default="build/c550_1800_suite_summary.md")
    c_run.set_defaults(func=_cmd_run_suite)

    c_mrg = sub.add_parser("merge-shards", help="合并 24 卡分布式 C550 验证分片报告")
    c_mrg.add_argument("--shard-glob", default="build/shards/c550_shard_*.json")
    c_mrg.add_argument("--json-out", default="build/c550_24gpu_merged_verification.json")
    c_mrg.add_argument("--md-out", default="build/c550_24gpu_merged_summary.md")
    c_mrg.set_defaults(func=_cmd_merge_shards)

    c_srv = sub.add_parser("serve", help="启动零依赖本地浏览器交互工作台")
    c_srv.add_argument("--profile", default="profiles/c550_operator_profile.json")
    c_srv.add_argument("--port", type=int, default=8088)
    c_srv.set_defaults(func=_cmd_serve)

    c_ext = sub.add_parser("extract-spec", help="从 PyTorch 参考函数与样例输入一键提取 KernelSpec 并寻优")
    c_ext.add_argument("--py-file", required=True, help="包含 PyTorch 参考函数的 Python 源文件路径")
    c_ext.add_argument("--fn", required=True, help="待提取的参考函数名")
    c_ext.add_argument("--inputs", required=True, help="输入参数契约 JSON 字符串或 JSON 文件路径")
    c_ext.add_argument("--op-id", default=None, help="可选指定输出 KernelSpec 的 op_id")
    c_ext.add_argument("--name", default=None, help="可选指定算子可读名称")
    c_ext.add_argument("--domain", choices=[d.value for d in Domain], default="llm_inference")
    c_ext.add_argument("--spec-out", default=None, help="导出 KernelSpec JSON 路径")
    c_ext.add_argument("--predict", action="store_true", help="提取后立即基于硬件档案执行建模与策略寻优")
    c_ext.add_argument("--report-out", default=None, help="可选输出 ModelingReport JSON 路径")
    c_ext.add_argument("--profile", default="profiles/c550_measured_profile.json")
    c_ext.add_argument("--max-candidates", type=int, default=240)
    c_ext.set_defaults(func=_cmd_extract_spec)

    c_evo = sub.add_parser(
        "evaluate-op",
        help="对外部 PyTorch 算子函数源码直接静态建模评估（无需指定硬件档案与算子编号）",
    )
    c_evo.add_argument("target", help="算子源码定位 file.py:fn（fn 可省略则取唯一函数，'-' 表示从 stdin 读取源码）")
    c_evo.add_argument("--inputs", required=True, help="输入张量契约 JSON 字符串或 JSON 文件路径")
    c_evo.add_argument("--outputs", default=None, help="可选期望输出契约（JSON 对象或列表，JSON 字符串或文件路径）")
    c_evo.add_argument(
        "--precision",
        default=None,
        help="可选精度要求 JSON，如 min_mul_dtype、min_acc_dtype，以及真机核对容差 atol、rtol",
    )
    c_evo.add_argument("--report-out", default=None, help="将 evaluate_source 返回的完整结果 JSON 保存至指定路径")
    c_evo.add_argument("--deployment", help='可选部署上下文，如默认进程组 {"world_size":4}')
    c_evo.set_defaults(func=_cmd_evaluate_op)

    return p


def main(argv: Optional[list] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
