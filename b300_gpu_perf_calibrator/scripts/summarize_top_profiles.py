"""Join final error ranking to actual kernel traces and MACA hardware events."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('--directory',type=Path,default=Path('build/profiler'))
    args=p.parse_args()
    root=args.directory
    report=json.loads(args.report.read_text())
    joined=[]
    for rank, r in enumerate(report['worst_measured_cases'], 1):
        f=root/'cases'/f"{r['op_id']}__{r['config_id']}.json"
        row={key:r.get(key) for key in ['op_id','config_id','primary_timing_backend','reference_dispatch_tag',
                                         'measurement_target','unfused_ref_ape_pct','predicted_unfused_ref_us','actual_c550_us']}
        row.update(rank=rank,run_device=r.get('device',{}))
        if f.is_file():
            data=json.loads(f.read_text())
            freq=[int(m.group(1)) for sample in data.get('clocks',[]) for m in
                  re.finditer(r'XCORE\s*:\s*(\d+) MHz',sample['output'])]
            kernels=data.get('kernels',[])
            dominant=max(kernels,key=lambda k:k['duration_us'],default={})
            row.update(raw=f'cases/{f.name}', profile_device=data['device'],
                       num_kernels=len(kernels),dominant=dominant,
                       sdk_reported_values={k:v['value'] for k,v in data['metrics'].items()},
                       n_raw_events=len(data['raw_events']), observed_core_mhz=sorted(set(freq)))
        joined.append(row)
    (root/'top20.json').write_text(json.dumps(joined,indent=2,ensure_ascii=False))
    lines=['# C550 偏差最大的 20 个配置','',
           '按最终总表的未融合参考绝对百分比误差排序。模型与实测使用同一行的主计时口径。每一行链接到该配置的独立 profiling，文件内包含设备 UUID、逐核 launch、寄存器、Shared、MCPTI 事件及采样期间的板卡时钟。','',
           '| 排名 | 算子 / 配置 | 实测 µs | 未融合预测 µs | APE | trace 核数 | 最长核寄存器/线程 | Shared B | PMU 事件数 |',
           '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in joined:
        label=f"`{r['op_id']}` / `{r['config_id']}`"
        if 'raw' in r:label=f"[{label}]({r['raw']})"
        a=r.get('dominant',{}).get('args',{})
        lines.append(f"| {r['rank']} | {label} | {r['actual_c550_us']:.3f} | {r['predicted_unfused_ref_us']:.3f} | {r['unfused_ref_ape_pct']:.2f}% | {r.get('num_kernels','—')} | {a.get('registers per thread','—')} | {a.get('shared memory','—')} | {r.get('n_raw_events','—')} |")
    control=json.loads((root/'byte-control.json').read_text())
    lines+=['','## 计数器对照','',
            '每个原始事件重复 3 次，并保存每个硬件实例的前后读数。PMU 重放同一 eager 实现，逐核 trace 使用排名行对应的 Graph 或 Event 路径。Kernel trace 中的寄存器数与 Shared 分配用于资源分析。MX-SMI 瞬时时钟属于整卡观测。','',
            '| 标量加法每次逻辑读写 | SDK dram_read_bytes | SDK dram_write_bytes |',
            '| ---: | ---: | ---: |']
    for c in control:
        m=c['sdk_metrics']
        lines.append(f"| {c['logical_read_bytes']:,} B / 方向 | {m['dram_read_bytes']:,} | {m['dram_write_bytes']:,} |")
    lines+=['','两档均超过 L2。将读写量扩大四倍后，SDK 计数接近同比例变化，但返回的绝对值与整个数组的字节数相差数倍。因此保留 SDK 返回值与原始事件，用于相同条件的相对比较。部分 occupancy 与 stall 返回值超过 100，硬件归因中使用实际 launch 几何和核时长。SDK 的 global_atomic_requests 表示请求，memory_dependency stall 涵盖多类访存等待。','',
            '[原始流量对照](byte-control.json) · [单核与双核采集范围对照](scope-control.json) · [计数器目录](../deployment/pmu-metrics.json)']
    (root/'top20.md').write_text('\n'.join(lines)+'\n')
    print('profiles',sum('raw' in r for r in joined),'of',len(joined))
if __name__=='__main__':
    main()
