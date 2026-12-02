#!/usr/bin/env python3
"""Generate all 18 C550/C600-aligned 2-panel figures (6 per card) from real measured JSONs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang HK", "Heiti TC", "Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
CALIB = ROOT / "domestic_gpu_calibrator"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#12416C"
ORANGE = "#DF5A08"
GREEN = "#237855"
RED = "#B82E2E"
PURPLE = "#6A3D9A"
SLATE = "#7A9BC0"
GREY = "#58636D"


def style_ax(ax, keep_right: bool = False):
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.42, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, filename: str):
    out = FIG_DIR / filename
    fig.tight_layout(pad=1.6, w_pad=2.4)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out.name}")


# ==============================================================================
# 1. Alibaba T-Head PPU-ZW810E (ppu_fig01 .. ppu_fig06)
# ==============================================================================
def plot_ppu():
    nat = json.loads((CALIB / "ppu_zw810e" / "ppu_native_results.json").read_text())
    sup = json.loads((CALIB / "ppu_zw810e" / "ppu_supplement_results.json").read_text())
    libc = json.loads((CALIB / "ppu_zw810e" / "ppu_lib_comm_results.json").read_text())
    dnat = json.loads((CALIB / "ppu_zw810e" / "ppu_deep_native.json").read_text())
    dpy = json.loads((CALIB / "ppu_zw810e" / "ppu_deep_py.json").read_text())

    # --- Fig 01: Compute Roofline & Co-Issue Overlap ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    rf256 = [p for p in nat["module1_compute"]["roofline_256mib_1r1w_fp32"] if p["rounds"] > 0]
    u_map = {(u["unit"], u["shape"]): [p for p in u["pts"] if p["K"] > 0] for u in dnat["three_unit_streaming"]}
    f16_2r1w = u_map[("FP16x2_FMA", "2R1W")]
    f32_2r1w = u_map[("FP32_FMA", "2R1W")]
    ex2_2r1w = u_map[("FP32_EX2", "2R1W")]

    ais_ref = np.logspace(-0.8, 1.5, 40)
    bw0 = nat["module1_compute"]["roofline_256mib_1r1w_fp32"][0]["bw_gbs"]
    ax1.plot(ais_ref, ais_ref * bw0 / 1000.0, ":", color=GREY, lw=1.6, label=f"1R1W 纯搬运斜率 ({bw0:,.1f} GB/s)")
    ax1.plot([ (p["K"] * 32.0) / 48.0 for p in f16_2r1w ], [ p["tops"] for p in f16_2r1w ],
             "s--", color=ORANGE, lw=2.2, ms=6, label="FP16x2 FMA · 2R1W (峰值 54.56 TFLOPS)")
    ax1.plot([ (p["K"] * 32.0) / 48.0 for p in f32_2r1w ], [ p["tops"] for p in f32_2r1w ],
             "d-.", color=GREEN, lw=2.0, ms=5.5, label="FP32 FMA · 2R1W (峰值 27.59 TFLOPS)")
    ax1.plot([ p["ai_flop_per_b"] for p in rf256 ], [ p["tflops"] for p in rf256 ],
             "o-", color=NAVY, lw=2.2, ms=5.5, label="FP32 FMA · 1R1W 256MiB (峰值 12.94 TFLOPS)")
    ax1.plot([ (p["K"] * 4.0) / 48.0 for p in ex2_2r1w ], [ p["tops"] for p in ex2_2r1w ],
             "^--", color=PURPLE, lw=2.0, ms=6, label="SFU exp2 · 2R1W (峰值 2.25 T次/s)")
    ax1.axvline(7.1, color=ORANGE, ls="-.", lw=1.3, alpha=0.85)
    ax1.annotate("1R1W 算术拐点\n~7.1 FLOP/B", xy=(7.1, 11.0), xytext=(1.1, 18.0),
                 color=ORANGE, fontsize=9, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
    ax1.text(8.5, 62.0, "Tensor Core 稳态实测上限:\nFP16 135.3 / BF16 134.4 TFLOPS\nTF32 67.6 T / INT8 255.0 TOPS",
             fontsize=8.6, color=GREEN, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREEN, lw=1.1))
    ax1.set_xscale("log", base=2); ax1.set_yscale("log")
    ax1.set_xlim(0.06, 220); ax1.set_ylim(0.15, 160)
    ax1.set_xticks([0.125, 0.5, 2, 8, 32, 128])
    ax1.set_xticklabels(["0.125", "0.5", "2", "8", "32", "128"])
    ax1.set_title("(a) 流式算子经验 Roofline 与向量/矩阵算力上限", fontsize=11.5, pad=10)
    ax1.set_xlabel("逻辑算术强度 (FLOP / Byte 或 EX2求值 / Byte)")
    ax1.set_ylabel("实测吞吐 (TFLOPS 或 T次求值/s)")
    ax1.legend(loc="lower right", fontsize=8.1, framealpha=0.92)

    ci_sel = [
        ("vfma__global_load", "vFMA + Global读"),
        ("sfu_exp2__global_load", "SFU exp2 + Global读"),
        ("wmma__shared_load", "WMMA + Shared读"),
        ("sfu_exp2__shared_load", "SFU exp2 + Shared读"),
        ("vfma__shared_load", "vFMA + Shared读"),
        ("vfma__sfu_exp2", "vFMA + SFU exp2"),
        ("wmma__global_load", "WMMA + Global读"),
        ("wmma__sfu_exp2", "WMMA + SFU exp2"),
    ]
    ci_dict = {p["pair"]: p for p in dnat["co_issue_extended"]["pairs"]}
    y_pos = np.arange(len(ci_sel))
    same_vals = [np.clip(ci_dict[k]["eta_same_net"], -1.2, 1.25) for k, _ in ci_sel]
    split_vals = [np.clip(ci_dict[k]["eta_split_net"], -1.2, 1.25) for k, _ in ci_sel]
    ax2.barh(y_pos - 0.18, same_vals, height=0.35, color=NAVY, label="同 Warp 指令交织 (same_warp)")
    ax2.barh(y_pos + 0.18, split_vals, height=0.35, color=ORANGE, label="跨 Warp 异构分工 (split_warp)")
    ax2.axvline(0.0, color="#1E293B", lw=1.0)
    ax2.axvline(1.0, color=GREEN, ls=":", lw=1.4)
    for idx, (sv, pv) in enumerate(zip(same_vals, split_vals)):
        ax2.text(sv + (0.03 if sv >= 0 else -0.03), idx - 0.18, f"{sv:.2f}", va="center",
                 ha="left" if sv >= 0 else "right", fontsize=8.2, color="#1E293B")
        lbl = ">1.2" if ci_dict[ci_sel[idx][0]]["eta_split_net"] > 1.25 else f"{pv:.2f}"
        ax2.text(pv + (0.03 if pv >= 0 else -0.03), idx + 0.18, lbl, va="center",
                 ha="left" if pv >= 0 else "right", fontsize=8.2, color="#1E293B")
    ax2.set_yticks(y_pos); ax2.set_yticklabels([lbl for _, lbl in ci_sel], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(-1.45, 1.50)
    ax2.set_title("(b) 异构计算与访存管线并发净重叠率对比", fontsize=11.5, pad=10)
    ax2.set_xlabel("扣除空核开销后的净重叠率 η_net (1.0 = 完全掩盖, <0 = 争用劣化)")
    ax2.legend(loc="lower right", fontsize=8.3, framealpha=0.92)
    save_fig(fig, "ppu_fig01_compute_roofline_and_overlap.png")

    # --- Fig 02: Prewarm Sensitivity & Memory Hierarchy Bandwidth ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    pw = dnat["prewarm_sensitivity"]
    x_pw = np.arange(len(pw))
    c_vals = [p["cold_0ms_copy_gbs"] for p in pw]
    w_vals = [p["warm_200ms_copy_gbs"] for p in pw]
    b1 = ax1.bar(x_pw - 0.18, c_vals, width=0.35, color=SLATE, label="0 ms 额外预热 (1.5s 静置后首轮)")
    b2 = ax1.bar(x_pw + 0.18, w_vals, width=0.35, color=NAVY, label="200 ms 同配置预热 (稳态 1700 MHz)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 45, f"{b.get_height():.0f}", ha="center", fontsize=8.5)
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 45, f"{b.get_height():.0f}", ha="center", fontsize=8.5, color=NAVY)
    ax1.annotate("16 MiB 驻留 64 MiB L2:\n200 ms 预热后跃升 3.59×\n(1,218 → 4,369 GB/s)",
                 xy=(0.18, w_vals[0]), xytext=(0.65, 3600), color=RED, fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax1.set_xticks(x_pw); ax1.set_xticklabels(["16 MiB\ncopy (L2内)", "256 MiB\ncopy (HBM)", "1 GiB\ncopy (HBM)"])
    ax1.set_ylim(0, 5050)
    ax1.set_title("(a) 预热状态对 L2 / HBM 工作集带宽读数的影响", fontsize=11.5, pad=10)
    ax1.set_ylabel("实测 Event 逻辑带宽 (GB/s)")
    ax1.legend(loc="upper right", fontsize=8.4)

    sbw = nat["module2_memory"]["sustainable_bw"]
    l2_pk = max(x["bw_gbs"] for x in nat["module2_memory"]["l2_working_set_read_scan"] if x["ws_kib"] >= 8192)
    l1_pk = nat["module2_memory"]["l2_working_set_read_scan"][0]["bw_gbs"]
    sm_ok = sup["exact_shared_bank_conflict"]["1"]["bw_gbs"]
    sm_cf = sup["exact_shared_bank_conflict"]["32"]["bw_gbs"]
    cats = ["1GiB HBM\nCopy", "1GiB HBM\nRead", "64MiB L2\n热读(32M)", "近端缓存\n热读(512K)", "Shared 读\n(stride=1)", "Shared 冲突\n(stride=32)"]
    vals = [sbw["copy_1gib_vec4_fwd_gbs"], sbw["read_1gib_vec4_gbs"], l2_pk, l1_pk, sm_ok, sm_cf]
    cols = [NAVY, NAVY, GREEN, GREEN, ORANGE, RED]
    bars = ax2.bar(np.arange(len(cats)), vals, width=0.52, color=cols)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 90, f"{b.get_height():.0f}", ha="center", fontsize=8.5)
    ax2.axhline(2764.8, color=GREY, ls="--", lw=1.3, label="HBM 标称理论带宽 (6144-bit @ 1.8GHz = 2,764.8 GB/s)")
    ax2.annotate("32路 Bank 冲突\n降速 6.05×", xy=(5, sm_cf + 260), xytext=(4.55, 3250), color=RED, fontsize=8.6,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax2.set_xticks(np.arange(len(cats))); ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylim(0, 8600)
    ax2.set_title("(b) HBM2e / 64MiB L2 / Shared 实测持续带宽与冲突退化", fontsize=11.5, pad=10)
    ax2.set_ylabel("实测持续带宽 (GB/s)")
    ax2.legend(loc="upper left", fontsize=8.2)
    save_fig(fig, "ppu_fig02_memory_bw_prewarm_and_telemetry.png")

    # --- Fig 03: Sattolo Cache Hierarchy & Loaded Latency ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    pc = dnat["pchase_1lap_vs_4lap"]
    x_pc = np.arange(len(pc))
    lbl_pc = ["4K", "32K", "256K", "1M", "16M", "64M", "96M", "256M"]
    ax1.axvspan(-0.3, 1.4, color="#ECFDF5", alpha=0.8, label="≤32 KiB L1 命中区 (~21 ns)")
    ax1.axvspan(1.4, 3.4, color="#EFF6FF", alpha=0.8, label="64 KiB–1 MiB 二级近端缓存 (~40 ns)")
    ax1.axvspan(3.4, 5.4, color="#FEF3C7", alpha=0.55, label="4–64 MiB 片上共享 L2 (~129 ns)")
    ax1.plot(x_pc, [p["lap1_ns"] for p in pc], "^--", color=ORANGE, lw=1.9, ms=6, label="全环 1 圈 Event (含冷缺失/启动)")
    ax1.plot(x_pc, [p["lap4_ns"] for p in pc], "s-", color=NAVY, lw=2.1, ms=6, label="全环 4 圈 Event 均摊")
    ax1.plot(x_pc, [p["inc_ns"] for p in pc], "o-", color=GREEN, lw=2.2, ms=6, label="去基线增量斜率 (T4-T1)/3N")
    ax1.axvline(5.0, color=GREY, ls=":", lw=1.4)
    ax1.text(5.08, 60, "64 MiB L2\n物理边界", fontsize=8.3, color=GREY)
    ax1.set_xticks(x_pc); ax1.set_xticklabels(lbl_pc)
    ax1.set_ylim(0, 345)
    ax1.set_title("(a) 全环随机指针链四级缓存延迟阶梯 (Beethoven)", fontsize=11.5, pad=10)
    ax1.set_xlabel("全环随机指针链工作集窗口 (步距 128 B, Sattolo 全环)")
    ax1.set_ylabel("单次依赖加载耗时 (ns / load)")
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.92)

    ll = nat["module2_memory"]["loaded_latency_256mib"]
    ax2.plot([p["bg_bw_gbs"] for p in ll], [p["fg_lat_ns"] for p in ll], "o-", color=RED, lw=2.4, ms=6.5,
             label="256 MiB HBM 带载曲线 (0→1,975 GB/s: 296.7→360.8 ns, 1.22×)")
    ax2.annotate("满载 256 Blocks 读流:\n1,975.2 GB/s · 360.8 ns\n(排队仅膨胀 1.216×!)",
                 xy=(ll[-1]["bg_bw_gbs"], ll[-1]["fg_lat_ns"]), xytext=(980, 346),
                 color=RED, fontsize=8.8, arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax2.annotate("空载 HBM 稳态:\n296.7 ns/load", xy=(0, ll[0]["fg_lat_ns"]), xytext=(220, 302),
                 color=NAVY, fontsize=8.6, arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax2.set_xlim(-60, 2150); ax2.set_ylim(275, 390)
    ax2.set_title("(b) 从空载到 HBM 满饱和 (1,975 GB/s) 的带载排队延迟", fontsize=11.5, pad=10)
    ax2.set_xlabel("后台并发流式实测带宽 (GB/s, 6144-bit HBM 控制器)")
    ax2.set_ylabel("前台全环指针链单跳延迟 (ns / load)")
    ax2.legend(loc="upper left", fontsize=8.4)
    save_fig(fig, "ppu_fig03_cache_hierarchy_and_loaded_latency.png")

    # --- Fig 04: Interconnect ICN2 P2P & PCCL 4-Primitives ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    p2p = libc["p2p"]["p2p_nv2"]
    sz_lbls = ["1 MiB", "4 MiB", "16 MiB", "64 MiB", "256 MiB"]
    xp = np.arange(len(sz_lbls))
    ax1.plot(xp, [p2p[k]["bidir_agg_gbs"] for k in ["1MiB","4MiB","16MiB","64MiB","256MiB"]],
             "D-", color=GREEN, lw=2.3, ms=6.5, label="ICN2 (PPU0↔PPU1) 双向并发 (峰值 168.91 GB/s)")
    ax1.plot(xp, [p2p[k]["uni_0to1_gbs"] for k in ["1MiB","4MiB","16MiB","64MiB","256MiB"]],
             "o-", color=NAVY, lw=2.1, ms=6, label="ICN2 (PPU0→PPU1) 单向墙钟 (峰值 95.40 GB/s)")
    ax1.plot(xp, [p2p[k]["uni_1to0_gbs"] for k in ["1MiB","4MiB","16MiB","64MiB","256MiB"]],
             "s--", color=ORANGE, lw=2.0, ms=5.5, label="ICN2 (PPU1→PPU0) 单向墙钟 (峰值 89.32 GB/s)")
    ax1.axhline(28.95, color=GREY, ls="--", lw=1.3, label="PCIe Gen5 x8 H2D 实测上限 (28.95 GB/s)")
    ax1.set_xticks(xp); ax1.set_xticklabels(sz_lbls)
    ax1.set_ylim(0, 195)
    ax1.set_title("(a) 机内 ICN2 互联单/双向 P2P 带宽与 PCIe 对照", fontsize=11.5, pad=10)
    ax1.set_xlabel("每方向传输载荷大小 (Payload)")
    ax1.set_ylabel("实测端到端有效带宽 (GB/s)")
    ax1.legend(loc="upper left", fontsize=8.2)

    pccl = dpy["pccl_4primitives_2gpu"]
    c_keys = ["1024", "65536", "1048576", "4194304", "16777216", "67108864", "268435456"]
    c_lbls = ["1K", "64K", "1M", "4M", "16M", "64M", "256M"]
    xc = np.arange(len(c_keys))
    ax2.plot(xc, [pccl["AllGather"][k]["algbw_gbs"] for k in c_keys], "D-", color=GREEN, lw=2.2, ms=6,
             label="2卡 PCCL AllGather algbw (峰值 160.30 GB/s)")
    ax2.plot(xc, [pccl["ReduceScatter"][k]["algbw_gbs"] for k in c_keys], "s--", color=ORANGE, lw=2.0, ms=5.5,
             label="2卡 PCCL ReduceScatter algbw (峰值 156.19 GB/s)")
    ax2.plot(xc, [pccl["AllToAll"][k]["algbw_gbs"] for k in c_keys], "^-.", color=PURPLE, lw=2.0, ms=6,
             label="2卡 PCCL AllToAll algbw (峰值 149.63 GB/s)")
    ax2.plot(xc, [pccl["AllReduce"][k]["algbw_gbs"] for k in c_keys], "o-", color=NAVY, lw=2.3, ms=6,
             label="2卡 PCCL AllReduce algbw=busbw (峰值 82.89 GB/s)")
    ax2.set_xticks(xc); ax2.set_xticklabels(c_lbls)
    ax2.set_ylim(-4, 182)
    ax2.set_title("(b) 2 卡 ICN2 上 PCCL 四大集合通信原语扩展曲线", fontsize=11.5, pad=10)
    ax2.set_xlabel("每 Rank 消息大小 (FP32, 0 误差核验)")
    ax2.set_ylabel("PCCL Event 算法带宽 algbw (GB/s)")
    ax2.legend(loc="upper left", fontsize=8.1)
    save_fig(fig, "ppu_fig04_interconnect_p2p_and_pccl.png")

    # --- Fig 05: 13-Bucket Atomics & Cross-Placement RTT ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    at13 = dnat["atomic_13bucket_gops"]
    b_keys = [str(1 << p) for p in range(13)]
    xb = np.arange(len(b_keys))
    y_at = [at13[k] for k in b_keys]
    ax1.axvspan(5.6, 10.4, color="#FEF3C7", alpha=0.65, label="B=64..1024 L2 哈希折叠平台 (4.86–5.98 G/s)")
    ax1.plot(xb, y_at, "o-", color=NAVY, lw=2.3, ms=6, label="全局 u32 atomicAdd 实测吞吐 (G/s)")
    ax1.axhline(dnat["atomic_scope_order_gops"]["relaxed"], color=GREEN, ls=":", lw=1.6,
                label=f"64K 桶 relaxed 上限 ({dnat['atomic_scope_order_gops']['relaxed']:.2f} G/s)")
    ax1.axhline(dnat["atomic_scope_order_gops"]["sys_acq_rel"], color=RED, ls="--", lw=1.4,
                label=f"sys·acq_rel 线 ({dnat['atomic_scope_order_gops']['sys_acq_rel']:.2f} G/s, 零衰减!)")
    ax1.annotate("单热点 B=1:\n0.27 G/s", xy=(0, y_at[0]), xytext=(0.8, 5.0), color=RED, fontsize=8.6,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax1.annotate("B=32 局部峰值:\n8.54 G/s", xy=(5, y_at[5]), xytext=(2.5, 11.8), color=NAVY, fontsize=8.6,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax1.set_xticks([0, 2, 4, 6, 8, 10, 12]); ax1.set_xticklabels(["1", "4", "16", "64", "256", "1024", "4096"])
    ax1.set_ylim(0, 25.5)
    ax1.set_title("(a) 全局 u32 原子 13 档桶冲突曲线与内存序零损耗特征", fontsize=11.5, pad=10)
    ax1.set_xlabel("全局共享热点桶数量 B (Grid 256 × 256)")
    ax1.set_ylabel("全片原子更新吞吐 (G次 / s)")
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    rtt = dnat["atomic_placement_rtt_ns"]
    pl_lbls = ["本卡 HBM\n(PPU 0)", "ICN2 跨卡 Peer\n(PPU 0 → PPU 1)", "主机锁页内存\n(PCIe Mapped)"]
    pl_vals = [rtt["local_slope_ns"], rtt["icn2_peer_slope_ns"], rtt["host_pinned_slope_ns"]]
    pl_cols = [NAVY, ORANGE, RED]
    bars = ax2.bar(np.arange(3), pl_vals, width=0.46, color=pl_cols)
    for b, ratio in zip(bars, ["1.00× (基准)", "4.75× 本卡", "5.74× 本卡"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 22,
                 f"{b.get_height():.1f} ns\n({ratio})", ha="center", fontsize=8.6, color="#1E293B")
    ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(pl_lbls, fontsize=9)
    ax2.set_ylim(0, 1120)
    ax2.set_title("(b) 跨存储位置串行依赖原子往返延迟斜率 (T2048-T128)/1920", fontsize=11.5, pad=10)
    ax2.set_ylabel("单次串行依赖原子斜率 (ns / op)")
    save_fig(fig, "ppu_fig05_atomics_contention_and_placement.png")

    # --- Fig 06: GEMM Scaling & Operator Fusion / Hotspot Inversion ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1, keep_right=True); style_ax(ax2)

    dec_fp16 = libc["single_gpu"]["gemm_fp16_decode_m"]
    dec_bf16 = dpy["bf16_gemm_full"]["decode_m"]
    m_keys = ["1", "4", "16", "64", "256", "1024"]
    xm = np.arange(len(m_keys) + 1)
    fp16_tf = [dec_fp16[k]["event_tflops"] for k in m_keys] + [libc["single_gpu"]["gemm_fp16_square_fwd"]["4096"]["event_tflops"]]
    bf16_tf = [dec_bf16[k]["event_tflops"] for k in m_keys] + [dpy["bf16_gemm_full"]["square"]["4096"]["event_tflops"]]
    fp16_us = [dec_fp16[k]["event_us"] for k in m_keys] + [libc["single_gpu"]["gemm_fp16_square_fwd"]["4096"]["event_us"]]

    ax1.axvspan(-0.3, 1.4, color="#EFF6FF", alpha=0.8)
    l1 = ax1.plot(xm, fp16_tf, "o-", color=NAVY, lw=2.3, ms=6, label="FP16 Event 算力 (8192³ 稳态 135.34 T)")
    l2 = ax1.plot(xm, bf16_tf, "s--", color=ORANGE, lw=2.0, ms=5.5, label="BF16 Event 算力 (8192³ 稳态 134.42 T)")
    ax1.axhline(135.34, color=NAVY, ls=":", lw=1.3)
    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    l3 = ax1r.plot(xm, fp16_us, "^:", color=GREEN, lw=1.9, ms=5.5, label="FP16 单次 Event 耗时 (µs)")
    ax1r.set_yscale("log"); ax1r.set_ylim(15, 1600)
    ax1r.set_ylabel("单次调用耗时 (µs, 对数坐标)", color=GREEN)
    ax1.text(0.0, 106, "M=1 权重带宽达\n1,520.4 GB/s (22.1µs)", fontsize=8.4, color=NAVY)
    ax1.set_xticks(xm); ax1.set_xticklabels(m_keys + ["4096"])
    ax1.set_ylim(0, 152)
    ax1.set_title("(a) cuBLAS/HGGC FP16 & BF16 从 Decode 到大矩阵扩展曲线", fontsize=11.5, pad=10)
    ax1.set_xlabel("矩阵 M 维度 (固定 N = K = 4096, 200 ms 预热)")
    ax1.set_ylabel("实测算力 (TFLOPS)", color=NAVY)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8.0, framealpha=0.92)

    ops = nat["module6_custom_operators"]
    ov = dpy["pccl_4primitives_2gpu"]["overlap_dual_order"]
    serial_sum = ov["solo_gemm_us"] + ov["solo_ar64m_us"]
    r_names = ["SwiGLU\nfused/\nstaged", "Transpose\ntiled32/\nplain(4K)", "Gather读\nHot95/\n随机", "Mul向量化\nvec4/\nplain", "GEMM+AR\ncomm先/\n串行和", "Scatter写\nHot95/\n随机"]
    r_vals = [
        ops["swiglu_4x1m_staged_us"] / ops["swiglu_4x1m_fused_us"],
        ops["transpose_4096_plain_us"] / ops["transpose_4096_tiled32_us"],
        ops["gather_4x1m_plain_us"] / ops["gather_4x1m_hot95_us"],
        dnat["m6_extra_ops"]["mul_4x1m_plain_us"] / dnat["m6_extra_ops"]["mul_4x1m_vec4_us"],
        serial_sum / ov["comm_first_join_us"],
        ops["scatter_4x1m_plain_us"] / ops["scatter_4x1m_hot95_us"],
    ]
    r_cols = [NAVY, NAVY, GREEN, GREEN, SLATE, RED]
    xr = np.arange(len(r_names))
    bars = ax2.bar(xr, r_vals, width=0.52, color=r_cols)
    ax2.axhline(1.0, color="#1E293B", ls="--", lw=1.3, label="无收益分界线 (1.00×)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.04, 6.5)
    for b, v in zip(bars, r_vals):
        yt = v * 1.16 if v >= 1.0 else v * 1.18
        ax2.text(b.get_x() + b.get_width() / 2, yt, f"{v:.2f}×", ha="center", fontsize=8.6,
                 color=RED if v < 1.0 else "#1E293B")
    ax2.set_xticks(xr); ax2.set_xticklabels(r_names, fontsize=8.3)
    ax2.set_yticks([0.08, 0.25, 1.0, 2.5, 5.0]); ax2.set_yticklabels(["0.08×", "0.25×", "1.0×", "2.5×", "5.0×"])
    ax2.set_title("(b) 统一预热下算子融合分块收益、通信重叠与热点反转", fontsize=11.5, pad=10)
    ax2.set_ylabel("相对加速比 (对数坐标, >1 为加速, <1 为劣化)")
    ax2.legend(loc="upper right", fontsize=8.3)
    save_fig(fig, "ppu_fig06_operators_gemm_and_fusion.png")


# ==============================================================================
# 2. Huawei Ascend 910C (ascend910c_fig01 .. ascend910c_fig06)
# ==============================================================================
def plot_ascend910c():
    res = json.loads((CALIB / "ascend_910c" / "ascend910c_results.json").read_text())
    sup = json.loads((CALIB / "ascend_910c" / "ascend910c_supplement.json").read_text())
    deep = json.loads((CALIB / "ascend_910c" / "ascend910c_deep_align.json").read_text())

    # --- Fig 01: AIV Empirical Roofline & Dual-Die / Dual-Engine Architecture ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    rf = [p for p in res["module1_compute"]["roofline_512mib_1r1w_fp32"] if p["rounds"] > 0]
    bw0 = res["module1_compute"]["roofline_512mib_1r1w_fp32"][0]["bw_gbs"]
    ais = np.logspace(-0.5, 1.2, 30)
    ax1.plot(ais, ais * bw0 / 1000.0, ":", color=GREY, lw=1.6, label=f"MTE2/3 1R1W 纯搬运斜率 ({bw0:.1f} GB/s)")
    ax1.plot([p["ai_flop_per_b"] for p in rf], [p["tflops"] for p in rf],
             "o-", color=NAVY, lw=2.3, ms=6, label="48 AIV FP32 FMA · 512MiB (渐近 3.53 TFLOPS)")
    ax1.axhline(5.66, color=ORANGE, ls="--", lw=1.8, label="48 AIV FP16 向量实测峰值 (5.66 TFLOPS)")
    ax1.axhline(0.664, color=PURPLE, ls="-.", lw=1.6, label="48 AIV SFU vexp 实测峰值 (0.664 T次/s)")
    ax1.axvline(3.68, color=ORANGE, ls=":", lw=1.4)
    ax1.annotate("AIV 算术拐点\n~3.68 FLOP/B", xy=(3.68, 2.3), xytext=(0.45, 3.2),
                 color=ORANGE, fontsize=8.8, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
    ax1.text(8.5, 14.0, "24 AIC Cube 实测算力上限:\n单芯 FP16 321.0 T / BF16 320.4 T\n整卡双芯 FP16 642.0 T / INT8 819.0 TOPS\nHF32 单芯 159.2 T / FP32 85.2 T",
             fontsize=8.3, color=GREEN, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREEN, lw=1.1))
    ax1.set_xscale("log", base=2); ax1.set_yscale("log")
    ax1.set_xlim(0.35, 340); ax1.set_ylim(0.35, 95)
    ax1.set_xticks([0.5, 2, 8, 32, 128, 256]); ax1.set_xticklabels(["0.5", "2", "8", "32", "128", "256"])
    ax1.set_title("(a) 910C 单芯 AIV 经验 Roofline 与 AIC Cube 算力分层", fontsize=11.5, pad=10)
    ax1.set_xlabel("逻辑算术强度 (FLOP / Byte)")
    ax1.set_ylabel("实测吞吐 (TFLOPS 或 T次求值/s)")
    ax1.legend(loc="lower right", fontsize=7.9, framealpha=0.92)

    ov_items = [
        ("同卡双芯 8192³ 并发保留率\n(290.1 vs 290.6 T/芯 @ 944W)", 290.12 / 290.59),
        ("双流 Cube GEMM + HCCL AR\n并发净掩盖率 η_comm", (494.97 + 916.32 - 940.31) / 494.97),
        ("PCIe H2D+D2H 双向并发\n相对单向提速净增益", (52.17 - 39.77) / 39.77),
        ("双流 AIC Cube + AIV Vector\n跨引擎并发净重叠率 η_overlap", res["module1_compute"]["aic_aiv_dual_stream_overlap"]["eta_overlap"]),
    ]
    yp = np.arange(len(ov_items))
    v_ov = [v for _, v in ov_items]
    c_ov = [GREEN, NAVY, SLATE, ORANGE]
    bars = ax2.barh(yp, v_ov, height=0.46, color=c_ov)
    ax2.axvline(1.0, color=GREEN, ls=":", lw=1.4, label="1.00 = 完全独立无损并发 / 完全掩盖")
    for idx, v in enumerate(v_ov):
        ax2.text(v + 0.025, idx, f"{v:.3f}", va="center", fontsize=8.8, color="#1E293B")
    ax2.set_yticks(yp); ax2.set_yticklabels([k for k, _ in ov_items], fontsize=8.8)
    ax2.invert_yaxis(); ax2.set_xlim(0, 1.22)
    ax2.set_title("(b) 一卡双芯功耗解耦、AIC+AIV 异构与通信重叠效率", fontsize=11.5, pad=10)
    ax2.set_xlabel("实测并发效率指标 (保留率或净重叠率 η)")
    ax2.legend(loc="lower right", fontsize=8.3)
    save_fig(fig, "ascend910c_fig01_compute_roofline_and_overlap.png")

    # --- Fig 02: 192MiB L2 Working-Set Cliff & MTE2 Vector-Index Penalty ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    mte_l2 = sup["contig_mte2_l2_read_scan"]
    cann_d2d = sup["cann_d2d_ws_scan"]
    vec_l2 = res["module2_memory"]["l2_working_set_read_scan"]
    ax1.axvspan(0.4, 192.0, color="#ECFDF5", alpha=0.75, label="≤192 MiB 单芯 L2 Cache 容量区")
    ax1.plot([x["ws_kib"] / 1024.0 for x in cann_d2d], [x["copy_rw_gbs"] for x in cann_d2d],
             "s--", color=ORANGE, lw=2.1, ms=5.5, label="CANN D2D 拷贝带宽 (64MiB L2 峰值 4,881.5 GB/s)")
    ax1.plot([x["ws_kib"] / 1024.0 for x in mte_l2], [x["bw_gbs"] for x in mte_l2],
             "o-", color=NAVY, lw=2.3, ms=6, label="Triton MTE2 连续块加载 (L2 峰值 3,224.0 GB/s)")
    ax1.plot([x["ws_kib"] / 1024.0 for x in vec_l2], [x["bw_gbs"] for x in vec_l2],
             "^:", color=RED, lw=2.0, ms=6, label="Triton 向量取模寻址 (idx&mask 退化至 16.2 GB/s!)")
    ax1.axvline(192.0, color=GREEN, ls=":", lw=1.5)
    ax1.annotate("越过 192 MiB L2 跌回 HBM\n(4,882 → 1,266 GB/s)", xy=(160, 1300), xytext=(0.55, 4250),
                 color=ORANGE, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([0.5, 2, 8, 32, 128, 512]); ax1.set_xticklabels(["0.5M", "2M", "8M", "32M", "128M", "512M"])
    ax1.set_ylim(-150, 5400)
    ax1.set_title("(a) 192 MiB L2 容量边界扫描与 MTE2 标量/向量寻址鸿沟", fontsize=11.5, pad=10)
    ax1.set_xlabel("驻留工作集大小 (MiB, 单颗 Ascend910_9382 Die)")
    ax1.set_ylabel("实测持续有效带宽 (GB/s)")
    ax1.legend(loc="center left", fontsize=7.8, framealpha=0.92)

    sb = res["module2_memory"]["sustainable_bw"]
    cats = ["1GiB MTE2\n连续读", "1GiB CANN\nD2D 拷贝", "1GiB Triad\n(2R1W)", "1GiB Triton\nCopy(1R1W)", "1GiB MTE3\n连续写", "L2 热读\n(64MiB)"]
    vals = [sb["read_1gib_triton_gbs"], sb["copy_1gib_torch_d2d_gbs"], sb["triad_2r1w_1gib_triton_gbs"],
            sb["copy_1gib_triton_gbs"], sb["write_1gib_triton_gbs"], 3224.01]
    cols = [NAVY, NAVY, SLATE, SLATE, ORANGE, GREEN]
    bars = ax2.bar(np.arange(len(cats)), vals, width=0.5, color=cols)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 45, f"{b.get_height():.0f}", ha="center", fontsize=8.4)
    ax2.text(0.15, 2750, "整卡双芯聚合持续带宽:\nHBM 纯读 2,621.6 GB/s\nL2 热读 6,448.0 GB/s\n双芯满载板级功耗 944.0 W (71°C)",
             fontsize=8.5, color=NAVY, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=NAVY, lw=1.1))
    ax2.set_xticks(np.arange(len(cats))); ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 3700)
    ax2.set_title("(b) 单芯 1 GiB HBM 各读写模式与 L2 稳态带宽总览", fontsize=11.5, pad=10)
    ax2.set_ylabel("单芯实测有效带宽 (GB/s)")
    save_fig(fig, "ascend910c_fig02_memory_bw_prewarm_and_telemetry.png")

    # --- Fig 03: Sattolo Pointer-Chase & Loaded Latency ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    pc = res["module2_memory"]["pointer_chase_sattolo"]
    sel_idx = [0, 1, 3, 4, 6, 8, 9, 10, 12]
    pc_s = [pc[i] for i in sel_idx]
    xp = np.arange(len(pc_s))
    xl = ["8K", "32K", "256K", "1M", "32M", "128M", "192M", "256M", "1G"]
    ax1.axvspan(-0.3, 0.5, color="#ECFDF5", alpha=0.8, label="8 KiB UB/近端标量命中 (~735 ns)")
    ax1.axvspan(0.5, 6.2, color="#EFF6FF", alpha=0.8, label="32 KiB–192 MiB 片上 L2 标量往返 (~1,085 ns)")
    ax1.plot(xp, [p["inc_ns"] for p in pc_s], "o-", color=NAVY, lw=2.3, ms=6.2, label="AIV 标量指针链增量延迟 (ns/load)")
    ax1.axvline(6.0, color=GREEN, ls=":", lw=1.5)
    ax1.annotate("越过 192 MiB L2 抬升至 HBM\n(1,073.6 → 1,192.2 ns, +118 ns)",
                 xy=(7, pc_s[7]["inc_ns"]), xytext=(3.1, 1225),
                 color=RED, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax1.set_xticks(xp); ax1.set_xticklabels(xl)
    ax1.set_ylim(600, 1320)
    ax1.set_title("(a) AIV 单核 Sattolo 随机指针链延迟阶梯 (8 KiB → 1 GiB)", fontsize=11.5, pad=10)
    ax1.set_xlabel("全环随机指针链工作集大小 (DaVinci AIV Scalar 往返通路)")
    ax1.set_ylabel("单跳增量延迟 (ns / load)")
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    ll = sorted(res["module2_memory"]["loaded_latency_512mib"], key=lambda x: x["bg_aiv_programs"])
    ax2.plot([p["bg_bw_gbs"] for p in ll[:4]], [p["fg_lat_ns"] for p in ll[:4]], "o-", color=NAVY, lw=2.3, ms=6.5,
             label="0 → 24 后台 AIV 核 (0 → 1,194.9 GB/s)")
    ax2.plot([ll[3]["bg_bw_gbs"], ll[4]["bg_bw_gbs"]], [ll[3]["fg_lat_ns"], ll[4]["fg_lat_ns"]], "s--", color=RED, lw=2.1, ms=6.5,
             label="48 AIV 全满过饱和折返 (987.6 GB/s · 1,359.3 ns)")
    ax2.annotate("24 后台核达峰值带宽 1,195 GB/s:\n延迟仅 1,281.7 ns (1.021× 空载!)",
                 xy=(ll[3]["bg_bw_gbs"], ll[3]["fg_lat_ns"]), xytext=(520, 1315),
                 color=NAVY, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax2.annotate("48 核全占满触发争用折返:\n1,359.3 ns (1.083× 空载)",
                 xy=(ll[4]["bg_bw_gbs"], ll[4]["fg_lat_ns"]), xytext=(360, 1375),
                 color=RED, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax2.set_xlim(-50, 1320); ax2.set_ylim(1160, 1415)
    ax2.set_title("(b) 512 MiB HBM 并发带载延迟曲线 (0 → 48 后台 AIV 核)", fontsize=11.5, pad=10)
    ax2.set_xlabel("后台 MTE2 流式读取实测带宽 (GB/s)")
    ax2.set_ylabel("前台指针链单跳延迟 (ns / load)")
    ax2.legend(loc="lower left", fontsize=8.1)
    save_fig(fig, "ascend910c_fig03_cache_hierarchy_and_loaded_latency.png")

    # --- Fig 04: Intra-Card SIO vs Inter-Card HCCS_SW P2P & 2..16 Die HCCL ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    sio = res["module4_interconnect"]["p2p"]["SIO_intra_card_0_1"]
    hccs = res["module4_interconnect"]["p2p"]["HCCS_SW_inter_card_0_2"]
    pk = ["1MiB", "16MiB", "64MiB", "256MiB"]
    xp = np.arange(len(pk))
    ax1.plot(xp, [sio[k]["bidir_agg_gbs"] for k in pk], "D-", color=GREEN, lw=2.3, ms=6.5,
             label="同卡双芯 SIO (Die0↔1) 双向 (峰值 270.20 GB/s)")
    ax1.plot(xp, [hccs[k]["bidir_agg_gbs"] for k in pk], "s-", color=ORANGE, lw=2.2, ms=6,
             label="跨卡 HCCS_SW (Die0↔2) 双向 (峰值 214.33 GB/s)")
    ax1.plot(xp, [sio[k]["uni_gbs"] for k in pk], "o--", color=NAVY, lw=2.0, ms=5.5,
             label="同卡双芯 SIO 单向 (峰值 167.62 GB/s)")
    ax1.plot(xp, [hccs[k]["uni_gbs"] for k in pk], "^:", color=PURPLE, lw=1.9, ms=6,
             label="跨卡 HCCS_SW 单向 (峰值 124.40 GB/s)")
    ax1.axhline(55.16, color=GREY, ls="--", lw=1.2, label="PCIe Gen5 x16 H2D 实测 (55.16 GB/s)")
    ax1.set_xticks(xp); ax1.set_xticklabels(["1 MiB", "16 MiB", "64 MiB", "256 MiB"])
    ax1.set_ylim(0, 305)
    ax1.set_title("(a) 同卡双芯 SIO 与跨卡 HCCS_SW 单/双向 P2P 带宽对比", fontsize=11.5, pad=10)
    ax1.set_xlabel("每方向传输载荷大小 (Payload)")
    ax1.set_ylabel("实测端到端墙钟带宽 (GB/s)")
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.92)

    col = res["module4_interconnect"]["collectives"]
    ck = ["1024", "65536", "1048576", "4194304", "16777216", "67108864", "268435456"]
    cl = ["1K", "64K", "1M", "4M", "16M", "64M", "256M"]
    xc = np.arange(len(ck))
    ax2.plot(xc, [col["allreduce_4die"][k]["event_busbw_gbs"] for k in ck], "D--", color=GREEN, lw=2.2, ms=6,
             label="4-Die (2张整卡) busbw (峰值 176.60 GB/s)")
    ax2.plot(xc, [col["allreduce_8die"][k]["event_busbw_gbs"] for k in ck], "s--", color=ORANGE, lw=2.0, ms=5.5,
             label="8-Die (4张整卡) busbw (峰值 173.97 GB/s)")
    ax2.plot(xc, [col["allreduce_16die"][k]["event_busbw_gbs"] for k in ck], "^--", color=PURPLE, lw=2.0, ms=6,
             label="16-Die (8卡整机满配) busbw (峰值 161.77 GB/s)")
    ax2.plot(xc, [col["allreduce_2die_sio_0_1"][k]["event_busbw_gbs"] for k in ck], "o-", color=NAVY, lw=2.2, ms=5.8,
             label="2-Die 同卡 SIO busbw=algbw (峰值 108.77 GB/s)")
    ax2.plot(xc, [col["allreduce_2die_hccs_0_2"][k]["event_busbw_gbs"] for k in ck], "v:", color=RED, lw=1.8, ms=5.5,
             label="2-Die 跨卡 HCCS busbw=algbw (峰值 96.17 GB/s)")
    ax2.set_xticks(xc); ax2.set_xticklabels(cl)
    ax2.set_ylim(-5, 198)
    ax2.set_title("(b) 2 / 4 / 8 / 16 Die (1 至 8 张物理卡) HCCL AllReduce 扩展曲线", fontsize=11.5, pad=10)
    ax2.set_xlabel("每 Rank 消息大小 (FP32 Sum, 16-Die 整机 0 误差)")
    ax2.set_ylabel("HCCL Event 总线带宽 busbw (GB/s)")
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.92)
    save_fig(fig, "ascend910c_fig04_interconnect_p2p_and_hccl.png")

    # --- Fig 05: Triton vs CANN Atomics & Gather/Scatter Paradigm Inversion ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    at_t = res["module5_atomics"]["global_f32_add_bucket_gops"]
    at_v = res["module5_atomics"]["vendor_scatter_add_f32_bucket_gops"]
    bk = ["1", "4", "16", "64", "256", "1024", "4096", "16384", "65536"]
    xb = np.arange(len(bk))
    ax1.axvspan(-0.3, 3.3, color="#FEF3C7", alpha=0.65, label="B=1..64 单桶串行/合并锁死平台 (~0.021–0.033 G/s)")
    ax1.plot(xb, [at_t[k] for k in bk], "o-", color=NAVY, lw=2.3, ms=6,
             label="Triton MTE3 tl.atomic_add (峰值 0.267 G/s)")
    ax1.plot(xb, [at_v[k] for k in bk], "s--", color=ORANGE, lw=2.1, ms=5.8,
             label="CANN 原生 scatter_add_ (峰值 0.064 G/s)")
    ax1.annotate("B≥4096 打散至 L2 多 Bank:\nTriton 达 CANN 算子 4.17×",
                 xy=(6, at_t["4096"]), xytext=(2.8, 0.21), color=NAVY, fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax1.set_xticks(xb); ax1.set_xticklabels(["1", "4", "16", "64", "256", "1K", "4K", "16K", "64K"])
    ax1.set_ylim(0, 0.31)
    ax1.set_title("(a) 全局 FP32 原子累加桶冲突曲线 (Triton MTE3 vs CANN)", fontsize=11.5, pad=10)
    ax1.set_xlabel("全局共享热点桶数量 B (4M 元素 FP32 累加)")
    ax1.set_ylabel("单芯原子更新吞吐 (G次 / s)")
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    m6 = res["module6_operators"]
    tg = sup["triton_gather_4x1m_us"]
    ts = sup["triton_scatter_4x1m_us"]
    g_cats = ["Gather 随机\n(4×1M)", "Gather Hot95\n(95%集中)", "Scatter 随机\n(4×1M)", "Scatter Hot95\n(95%集中)"]
    cann_ms = [m6["gather_4x1m_plain_us"] / 1000.0, m6["gather_4x1m_hot95_us"] / 1000.0,
               m6["scatter_4x1m_plain_us"] / 1000.0, m6["scatter_4x1m_hot95_us"] / 1000.0]
    trit_ms = [tg["plain"] / 1000.0, tg["hot95"] / 1000.0, ts["plain"] / 1000.0, ts["hot95"] / 1000.0]
    xg = np.arange(4)
    b1 = ax2.bar(xg - 0.18, cann_ms, width=0.35, color=ORANGE, label="CANN 原生 index_select / scatter_add_")
    b2 = ax2.bar(xg + 0.18, trit_ms, width=0.35, color=NAVY, label="Triton 自定义核 (直接 L2/MTE 访存)")
    ax2.set_yscale("log"); ax2.set_ylim(0.8, 450.0)
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15, f"{b.get_height():.1f}", ha="center", fontsize=7.9, color=ORANGE)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15, f"{b.get_height():.1f}", ha="center", fontsize=7.9, color=NAVY)
    ax2.annotate("范式反转: CANN Hot95 Gather\n退化 88×, Triton 反而提速 5.4×!",
                 xy=(1.0, 149.8), xytext=(0.05, 250), color=RED, fontsize=8.2)
    ax2.set_xticks(xg); ax2.set_xticklabels(g_cats, fontsize=8.5)
    ax2.set_title("(b) CANN 算子库 vs Triton 内核在随机/热点下的性能反转", fontsize=11.5, pad=10)
    ax2.set_ylabel("单次执行耗时 (ms, 对数坐标, 越低越快)")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    save_fig(fig, "ascend910c_fig05_atomics_contention_and_placement.png")

    # --- Fig 06: Cube GEMM Scaling & L2-Aware Fusion Boundary ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1, keep_right=True); style_ax(ax2)

    dec = res["module1_compute"]["gemm_fp16_decode_m"]
    sq_fp16 = res["module1_compute"]["gemm_fp16_square_fwd"]
    dec_bf16 = deep["bf16_and_misaligned_gemm"]["bf16_decode_m"]
    sq_bf16 = deep["bf16_and_misaligned_gemm"]["bf16_square"]
    mk = ["1", "4", "16", "64", "256", "1024"]
    xm = np.arange(len(mk) + 2)
    fp16_tf = [dec[k]["event_tflops"] for k in mk] + [sq_fp16["4096"]["event_tflops"], sq_fp16["8192"]["event_tflops"]]
    bf16_tf = [dec_bf16[k]["event_tflops"] for k in mk] + [sq_bf16["4096"]["event_tflops"], sq_bf16["8192"]["event_tflops"]]
    fp16_us = [dec[k]["event_us"] for k in mk] + [sq_fp16["4096"]["event_us"], sq_fp16["8192"]["event_us"]]

    ax1.axvspan(-0.3, 2.3, color="#EFF6FF", alpha=0.8)
    l1 = ax1.plot(xm, fp16_tf, "o-", color=NAVY, lw=2.3, ms=6, label="单芯 FP16 Cube 算力 (4096³ 峰值 321.01 T)")
    l2 = ax1.plot(xm, bf16_tf, "s--", color=ORANGE, lw=2.1, ms=5.8, label="单芯 BF16 Cube 算力 (4096³ 峰值 320.39 T)")
    ax1r = ax1.twinx(); ax1r.spines["top"].set_visible(False)
    l3 = ax1r.plot(xm, fp16_us, "^:", color=GREEN, lw=1.9, ms=5.5, label="FP16 单次 Event 耗时 (µs)")
    ax1r.set_yscale("log"); ax1r.set_ylim(18, 6000)
    ax1r.set_ylabel("单次调用耗时 (µs, 对数坐标)", color=GREEN)
    ax1.text(0.0, 255, "M=1..16 权重驻留 192M L2:\n耗时恒定 25.9–27.0µs\n等效带宽 1,300 GB/s", fontsize=8.2, color=NAVY)
    ax1.set_xticks(xm); ax1.set_xticklabels(mk + ["4096³", "8192³"], fontsize=8.5)
    ax1.set_ylim(0, 355)
    ax1.set_title("(a) 910C 单芯 Cube FP16/BF16 从 Decode 到大矩阵扩展曲线", fontsize=11.5, pad=10)
    ax1.set_xlabel("矩阵 M 维度 (固定 N=K=4096) 及 4096³/8192³ 方阵")
    ax1.set_ylabel("单芯实测算力 (TFLOPS; 整卡双芯 ×2)", color=NAVY)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=7.9, framealpha=0.92)

    m6 = res["module6_operators"]
    ov = res["module4_interconnect"]["gemm4096_allreduce64m_overlap"]
    r_names = ["SwiGLU(256M)\n越过L2融合/\n分阶段", "SwiGLU(16M)\n驻留L2融合/\n分阶段", "GEMM+HCCL\n双流并发/\n串行和", "Triton Gather\nHot95/\n随机", "Triton Scatter\nHot95/\n随机"]
    r_vals = [
        m6["swiglu_64x1m_hbm_staged_us"] / m6["swiglu_64x1m_hbm_fused_us"],
        m6["swiglu_4x1m_l2_staged_us"] / m6["swiglu_4x1m_l2_fused_us"],
        (ov["solo_gemm4096_us"] + ov["solo_ar64m_us"]) / ov["concurrent_wall_us"],
        sup["triton_gather_4x1m_us"]["plain"] / sup["triton_gather_4x1m_us"]["hot95"],
        sup["triton_scatter_4x1m_us"]["plain"] / sup["triton_scatter_4x1m_us"]["hot95"],
    ]
    r_cols = [NAVY, ORANGE, GREEN, GREEN, RED]
    xr = np.arange(len(r_names))
    bars = ax2.bar(xr, r_vals, width=0.5, color=r_cols)
    ax2.axhline(1.0, color="#1E293B", ls="--", lw=1.3, label="盈亏平衡分界线 (1.00×)")
    ax2.set_yscale("log"); ax2.set_ylim(0.06, 13.5)
    for b, v in zip(bars, r_vals):
        yt = v * 1.06 if 0.65 < v < 1.0 else v * 1.16
        ax2.text(b.get_x() + b.get_width() / 2, yt, f"{v:.2f}×", ha="center", fontsize=8.6,
                 color=RED if v < 1.0 else "#1E293B")
    ax2.annotate("16M 完全驻留 192M L2:\nTriton 融合反而慢 23%!", xy=(1.22, r_vals[1] * 0.85), xytext=(1.55, 0.16),
                 color=ORANGE, fontsize=8.1, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
    ax2.set_xticks(xr); ax2.set_xticklabels(r_names, fontsize=8.2)
    ax2.set_yticks([0.1, 0.3, 1.0, 3.0, 6.0]); ax2.set_yticklabels(["0.1×", "0.3×", "1.0×", "3.0×", "6.0×"])
    ax2.set_title("(b) 192 MiB L2 驻留边界对算子融合收益与热点反转的决定作用", fontsize=11.5, pad=10)
    ax2.set_ylabel("相对加速比 (对数坐标, >1 为加速, <1 为劣化)")
    ax2.legend(loc="upper right", fontsize=8.3)
    save_fig(fig, "ascend910c_fig06_operators_gemm_and_fusion.png")


# ==============================================================================
# 3. Kunlunxin P800 OAM (p800_fig01 .. p800_fig06)
# ==============================================================================
def plot_p800():
    res = json.loads((CALIB / "kunlun_p800" / "p800_results.json").read_text())
    deep = json.loads((CALIB / "kunlun_p800" / "p800_deep_align.json").read_text())

    # --- Fig 01: TritonXPU Roofline vs XDNN Peaks & Async Overlap ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    rf = [p for p in res["module1_compute"]["roofline_256mib_1r1w_fp32"] if p["rounds"] > 0]
    bw0 = res["module1_compute"]["roofline_256mib_1r1w_fp32"][0]["bw_gbs"]
    ais = np.logspace(0.0, 1.5, 30)
    ax1.plot(ais, ais * bw0 / 1000.0, ":", color=GREY, lw=1.6, label=f"TritonXPU 1R1W 搬运斜率 ({bw0:.1f} GB/s)")
    ax1.plot([p["ai_flop_per_b"] for p in rf], [p["tflops"] for p in rf],
             "o-", color=NAVY, lw=2.3, ms=6, label="TritonXPU FP32 FMA · 256MiB (峰值 2.26 TFLOPS)")
    ax1.axhline(4.50, color=ORANGE, ls="--", lw=1.8, label="TritonXPU FP16 向量峰值 (4.50 TFLOPS)")
    ax1.axhline(0.126, color=PURPLE, ls="-.", lw=1.6, label="XDNN SFU exp 流式吞吐 (0.126 T次/s)")
    ax1.text(6.0, 22.0, "XDNN/XBLAS 矩阵引擎稳态上限:\nINT8 372.2 TOPS / FP16 267.2 TFLOPS\nDecode 1024×4096² 达 305.5 TFLOPS\nBF16 118.5 T / FP32=TF32 113.5 T\nFP64 1024³ 达 86.1 TFLOPS!",
             fontsize=8.2, color=GREEN, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREEN, lw=1.1))
    ax1.set_xscale("log", base=2); ax1.set_yscale("log")
    ax1.set_xlim(1.2, 200); ax1.set_ylim(0.08, 180)
    ax1.set_xticks([2, 4, 8, 16, 32, 64, 128]); ax1.set_xticklabels(["2", "4", "8", "16", "32", "64", "128"])
    ax1.set_title("(a) P800 TritonXPU 向量经验 Roofline 与 XBLAS 全精度矩阵上限", fontsize=11.5, pad=10)
    ax1.set_xlabel("逻辑算术强度 (FLOP / Byte)")
    ax1.set_ylabel("实测吞吐 (TFLOPS 或 T次求值/s)")
    ax1.legend(loc="lower right", fontsize=7.9, framealpha=0.92)

    d64 = deep["dma_multisize_and_overlap"]["67108864"]
    ov4 = deep["bkcl_4primitives"]["4xpu"]["overlap_dual_order"]
    ov8 = deep["bkcl_4primitives"]["8xpu"]["overlap_dual_order"]
    gemm_solo = ov4["solo_gemm_us"] / 1000.0
    ov_bars = [
        ("64M H2D + GEMM (DMA先)\n净掩盖率 η", (d64["h2d_ms"] + gemm_solo - d64["h2d_plus_gemm4096_dma_first_ms"]) / gemm_solo),
        ("8卡 BKCL AR + GEMM (comm先)\n净掩盖率 η", (ov8["solo_gemm_us"] + ov8["solo_ar64m_us"] - ov8["comm_first_join_us"]) / ov8["solo_gemm_us"]),
        ("4卡 BKCL AR + GEMM (comm先)\n净掩盖率 η", (ov4["solo_gemm_us"] + ov4["solo_ar64m_us"] - ov4["comm_first_join_us"]) / ov4["solo_gemm_us"]),
        ("8卡 BKCL AR + GEMM (gemm先)\n净掩盖率 η", (ov8["solo_gemm_us"] + ov8["solo_ar64m_us"] - ov8["gemm_first_join_us"]) / ov8["solo_gemm_us"]),
        ("64M D2D + GEMM 并发\n净重叠率 η (争用 HBM)", (d64["d2d_ms"] + gemm_solo - d64["d2d_plus_gemm4096_ms"]) / d64["d2d_ms"]),
    ]
    yp = np.arange(len(ov_bars))
    vv = [x[1] for x in ov_bars]
    cc = [GREEN, NAVY, NAVY, SLATE, ORANGE]
    ax2.barh(yp, vv, height=0.45, color=cc)
    ax2.axvline(1.0, color=GREEN, ls=":", lw=1.4, label="1.00 = 计算耗时被 100% 隐藏")
    for idx, v in enumerate(vv):
        ax2.text(v + 0.02, idx, f"{v:.2f}", va="center", fontsize=8.6)
    ax2.set_yticks(yp); ax2.set_yticklabels([x[0] for x in ov_bars], fontsize=8.5)
    ax2.invert_yaxis(); ax2.set_xlim(0, 1.18)
    ax2.set_title("(b) DMA / BKCL 通信引擎与 XBLAS 矩阵引擎异步重叠率", fontsize=11.5, pad=10)
    ax2.set_xlabel("短支路耗时净掩盖率 η (comm_first 达 93–96% 隐藏!)")
    ax2.legend(loc="lower right", fontsize=8.2)
    save_fig(fig, "p800_fig01_compute_roofline_and_overlap.png")

    # --- Fig 02: Prewarm 6.36x Jump & 32-Byte Alignment Cliff ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    pw = deep["prewarm_sensitivity"]
    x_pw = np.arange(len(pw))
    c_v = [p["cold_0ms_copy_gbs"] for p in pw]
    w_v = [p["warm_200ms_copy_gbs"] for p in pw]
    b1 = ax1.bar(x_pw - 0.18, c_v, width=0.35, color=SLATE, label="0 ms 额外预热 (1.5s 空闲后冷启动)")
    b2 = ax1.bar(x_pw + 0.18, w_v, width=0.35, color=NAVY, label="200 ms 同配置预热 (稳态满频)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 35, f"{b.get_height():.0f}", ha="center", fontsize=8.5)
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 35, f"{b.get_height():.0f}", ha="center", fontsize=8.5, color=NAVY)
    ax1.annotate("16 MiB 冷启动爬频失真:\n200 ms 预热后暴涨 6.36×!\n(293.0 → 1,862.1 GB/s)",
                 xy=(0.18, w_v[0]), xytext=(0.55, 2280), color=RED, fontsize=8.4,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax1.set_xticks(x_pw); ax1.set_xticklabels(["16 MiB\ncopy", "256 MiB\ncopy", "1 GiB\ncopy"])
    ax1.set_ylim(0, 2900)
    ax1.set_title("(a) P800 预热状态对不同工作集 D2D 带宽读数的影响", fontsize=11.5, pad=10)
    ax1.set_ylabel("实测 Event 逻辑带宽 (GB/s)")
    ax1.legend(loc="upper left", fontsize=8.3)

    off = deep["copy_64mib_offset_gbs"]
    ok = ["0", "4", "16", "32", "64"]
    ov_y = [off[k] for k in ok]
    oc = [NAVY, RED, RED, GREEN, GREEN]
    bars = ax2.bar(np.arange(len(ok)), ov_y, width=0.48, color=oc)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 38, f"{b.get_height():.0f}", ha="center", fontsize=8.6)
    ax2.axhline(3.04, color=PURPLE, ls="--", lw=1.5, label="TritonXPU 标量脱簇回退带宽 (仅 3.04 GB/s, 差 733×!)")
    ax2.annotate("非 32B 对齐悬崖:\noffset=4B/16B 暴跌 61.2%!\n32B 边界瞬间恢复满速",
                 xy=(1, ov_y[1]), xytext=(1.15, 1450), color=RED, fontsize=8.6,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax2.set_xticks(np.arange(len(ok))); ax2.set_xticklabels([f"offset = {k} B" for k in ok], fontsize=8.6)
    ax2.set_ylim(0, 2550)
    ax2.set_title("(b) 64 MiB 拷贝 32-Byte 地址对齐悬崖与编译器向量化鸿沟", fontsize=11.5, pad=10)
    ax2.set_ylabel("64 MiB D2D 实测有效带宽 (GB/s)")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    save_fig(fig, "p800_fig02_memory_bw_prewarm_and_telemetry.png")

    # --- Fig 03: Sattolo Flat L3 Bypass & 19.2x Loaded Latency Explosion ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    pc = res["module2_memory"]["pointer_chase_sattolo"]
    sel = [0, 2, 3, 4, 5, 7, 8, 9, 11, 12]
    pcs = [pc[i] for i in sel]
    xp = np.arange(len(pcs))
    xl = ["32K", "256K", "1M", "4M", "16M", "64M", "96M", "128M", "512M", "1G"]
    ax1.axvspan(-0.3, 6.2, color="#EFF6FF", alpha=0.75, label="≤96 MiB 片上共享 L3 标称容量区间")
    ax1.plot(xp, [p["inc_ns"] for p in pcs], "o-", color=NAVY, lw=2.3, ms=6,
             label="TritonXPU 单簇 Sattolo 指针链延迟 (324–366 ns)")
    ax1.axvline(6.0, color=GREEN, ls=":", lw=1.5)
    ax1.text(1.0, 220, "微架构关键发现:\nTritonXPU 全局 tl.load 绕过 L3 缓存驻留,\n32 KiB → 1 GiB 全程锁定 ~339 ns HBM 直通平台;\n而 XDNN 连续读爬升至 2,145.9 GB/s!",
             fontsize=8.3, color=NAVY, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=NAVY, lw=1.0))
    ax1.set_xticks(xp); ax1.set_xticklabels(xl, fontsize=8.4)
    ax1.set_ylim(150, 440)
    ax1.set_title("(a) P800 Sattolo 随机指针链直通 HBM 延迟平台 (32 KiB → 1 GiB)", fontsize=11.5, pad=10)
    ax1.set_xlabel("全环随机指针链工作集窗口 (KL3 / XPU3 架构)")
    ax1.set_ylabel("单跳增量延迟 (ns / load)")
    ax1.legend(loc="upper left", fontsize=8.2)

    ll = res["module2_memory"]["loaded_latency_256mib"]
    xl2 = np.arange(len(ll))
    lbl2 = ["0\n(空载)", "256\n(3.97×)", "1,024\n(4.84×)", "4,096\n(8.01×)", "16,384\n(19.23×)"]
    y_ll = [p["fg_lat_ns"] for p in ll]
    ax2.plot(xl2, y_ll, "o-", color=RED, lw=2.4, ms=6.8, label="前台单跳延迟 (372.7 → 7,167.2 ns)")
    for i, v in enumerate(y_ll):
        ax2.text(i, v + 260, f"{v:.0f} ns", ha="center", fontsize=8.4, color=RED if i == 4 else "#1E293B")
    ax2.annotate("仅 12 个 XPU Cluster 硬件队列:\n16,384 后台 Program 触发时分排队,\n延迟暴涨 19.23×!",
                 xy=(4, y_ll[4]), xytext=(1.05, 5600), color=RED, fontsize=8.6,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax2.set_xticks(xl2); ax2.set_xticklabels(lbl2, fontsize=8.5)
    ax2.set_ylim(0, 8200)
    ax2.set_title("(b) 12-Cluster 架构下后台并发度对前台延迟的排队放大", fontsize=11.5, pad=10)
    ax2.set_xlabel("后台并发 Triton Program 数量 (相对空载膨胀倍数)")
    ax2.set_ylabel("前台指针链单跳延迟 (ns / load)")
    ax2.legend(loc="upper left", fontsize=8.3)
    save_fig(fig, "p800_fig03_cache_hierarchy_and_loaded_latency.png")

    # --- Fig 04: Half-Duplex XPULink P2P & 4/6/8-XPU Twisted-Cube Collectives ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    p2p = res["module4_interconnect"]["p2p"]
    pk = ["1MiB", "16MiB", "64MiB", "256MiB"]
    xp = np.arange(len(pk))
    ax1.plot(xp, [p2p["XL_intra_0_1"][k]["uni_gbs"] for k in pk], "o-", color=NAVY, lw=2.3, ms=6,
             label="同 NUMA XL (0→1) 单向 (峰值 20.33 GB/s)")
    ax1.plot(xp, [p2p["XL_intra_0_1"][k]["bidir_agg_gbs"] for k in pk], "D--", color=GREEN, lw=2.1, ms=6,
             label="同 NUMA XL (0↔1) 双向聚合 (20.31 GB/s, 增益 1.00×!)")
    ax1.plot(xp, [p2p["XL_cross_0_5"][k]["uni_gbs"] for k in pk], "s-.", color=ORANGE, lw=2.0, ms=5.5,
             label="跨 NUMA XL 桥 (0→5) 单向 (峰值 19.06 GB/s)")
    ax1.plot(xp, [p2p["SYS_cross_0_4"][k]["uni_gbs"] for k in pk], "^:", color=RED, lw=1.9, ms=6,
             label="跨 NUMA SYS (0→4) 单向 (峰值 18.93 GB/s)")
    ax1.text(0.85, 6.5, "关键发现: P2P D2D 拷贝呈半双工串行\n(bidir 耗时翻倍, 聚合增益 0.999×),\n但 BKCL 硬件引擎解锁全双工多跳并发!",
             fontsize=8.3, color=NAVY, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=NAVY, lw=1.0))
    ax1.set_xticks(xp); ax1.set_xticklabels(["1 MiB", "16 MiB", "64 MiB", "256 MiB"])
    ax1.set_ylim(0, 25.5)
    ax1.set_title("(a) 机内 XPULink (XL) 与跨 Socket SYS 单/双向 P2P 特征", fontsize=11.5, pad=10)
    ax1.set_xlabel("每方向传输载荷大小 (Payload)")
    ax1.set_ylabel("实测端到端墙钟带宽 (GB/s)")
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    bk = deep["bkcl_4primitives"]
    prims = ["AllReduce", "AllGather", "ReduceScatter", "AllToAll"]
    xp2 = np.arange(len(prims))
    v4 = [bk["4xpu"][p]["67108864"]["algbw_gbs"] for p in prims]
    v6 = [bk["6xpu"][p]["67108864"]["algbw_gbs"] for p in prims]
    v8 = [bk["8xpu"][p]["67108864"]["algbw_gbs"] for p in prims]
    b_4 = ax2.bar(xp2 - 0.25, v4, width=0.24, color=NAVY, label="4卡 全 XL 团 (0..3)")
    b_6 = ax2.bar(xp2, v6, width=0.24, color=RED, label="6卡 跨 SYS 混合组 (0..5, 跌落 42–52%!)")
    b_8 = ax2.bar(xp2 + 0.25, v8, width=0.24, color=GREEN, label="8卡 扭立方全哈密顿 XL 环 (0..7 满血恢复!)")
    for bars in (b_4, b_6, b_8):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, f"{b.get_height():.1f}", ha="center", fontsize=7.8)
    ax2.annotate("8卡沿 0-1-4-5-6-2-3-7-0\n纯 XL 哈密顿环绕开 SYS,\nbusbw 反超至 108.1 GB/s!",
                 xy=(0.25, v8[0]), xytext=(2.05, 134), color=GREEN, fontsize=8.2,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GREEN, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
    ax2.set_xticks(xp2); ax2.set_xticklabels(prims, fontsize=8.8)
    ax2.set_ylim(0, 172)
    ax2.set_title("(b) 4卡 XL 团 → 6卡 SYS 跌落 → 8卡哈密顿环恢复 (64 MiB algbw)", fontsize=11.5, pad=10)
    ax2.set_ylabel("BKCL 64 MiB Event 算法带宽 algbw (GB/s)")
    ax2.legend(loc="upper left", fontsize=7.9, framealpha=0.92)
    save_fig(fig, "p800_fig04_interconnect_p2p_and_bkcl.png")

    # --- Fig 05: 64-Core Lockstep Spinlock Deadlock vs XDNN 13-Bucket Atomics ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1); style_ax(ax2)

    at13 = deep["atomic_13bucket_gops"]
    b_keys = [str(1 << p) for p in range(13)]
    xb = np.arange(len(b_keys))
    ax1.plot(xb, [at13[k] * 1000.0 for k in b_keys], "o-", color=NAVY, lw=2.3, ms=6,
             label="XDNN 原生 scatter_add_ 13档曲线 (峰值 33.4 M次/s)")
    ax1.axvspan(5.6, 10.4, color="#FEE2E2", alpha=0.8, label="B=64..1024 TritonXPU 64核锁步自旋死锁区!")
    tr_x = [0, 2, 4, 12]
    tr_y = [0.1, 0.1, 0.1, 5.0]
    ax1.plot(tr_x, tr_y, "s--", color=RED, lw=2.0, ms=6, label="TritonXPU tl.atomic_add 存活点 (M次/s)")
    ax1.annotate("硬件级红线: B=64..1024 触发\n同簇 64 核 CAS 自旋互锁挂死!",
                 xy=(8, 18.0), xytext=(2.2, 26.5), color=RED, fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax1.set_xticks([0, 2, 4, 6, 8, 10, 12]); ax1.set_xticklabels(["1", "4", "16", "64", "256", "1024", "4096"])
    ax1.set_ylim(0, 39)
    ax1.set_title("(a) P800 全局 FP32 原子 13 档桶曲线与 64 核锁步死锁红线", fontsize=11.5, pad=10)
    ax1.set_xlabel("全局共享热点桶数量 B")
    ax1.set_ylabel("全片原子更新吞吐 (M次 / s = 0.001 Gops/s)")
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.92)

    m6 = res["module6_operators"]
    cats = ["SwiGLU 4×1M\n(16 MiB)", "SwiGLU 32×1M\n(128 MiB)", "Transpose\n4096×4096"]
    xdnn_ms = [m6["swiglu_4x1m_staged_us"] / 1000.0, m6["swiglu_32x1m_staged_us"] / 1000.0, m6["transpose_4096_aten_us"] / 1000.0]
    trit_ms = [m6["swiglu_4x1m_fused_us"] / 1000.0, m6["swiglu_32x1m_fused_us"] / 1000.0, m6["transpose_4096_triton_tiled32_us"] / 1000.0]
    xc2 = np.arange(3)
    b1 = ax2.bar(xc2 - 0.18, xdnn_ms, width=0.35, color=GREEN, label="XDNN 库算子 (向量化 DMA 引擎)")
    b2 = ax2.bar(xc2 + 0.18, trit_ms, width=0.35, color=RED, label="TritonXPU 自定义核 (脱簇标量访存)")
    ax2.set_yscale("log"); ax2.set_ylim(0.03, 180.0)
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.18, f"{b.get_height():.3f}ms", ha="center", fontsize=8.0, color=GREEN)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.18, f"{b.get_height():.2f}ms", ha="center", fontsize=8.0, color=RED)
    ax2.annotate("2D 转置退化 678×!\n(0.086 ms vs 58.15 ms)", xy=(2.18, trit_ms[2]), xytext=(0.65, 32.0),
                 color=RED, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax2.set_xticks(xc2); ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_title("(b) XDNN 原生库 vs TritonXPU 自定义核耗时鸿沟", fontsize=11.5, pad=10)
    ax2.set_ylabel("单次执行耗时 (ms, 对数坐标, 越低越快)")
    ax2.legend(loc="upper left", fontsize=8.1, framealpha=0.92)
    save_fig(fig, "p800_fig05_atomics_contention_and_placement.png")

    # --- Fig 06: XBLAS GEMM Scaling (305.5 TFLOPS Peak!) & Hotspot Inversion ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_ax(ax1, keep_right=True); style_ax(ax2)

    dec_f16 = res["module1_compute"]["gemm_fp16_decode_m"]
    dec_bf16 = deep["bf16_and_misaligned_gemm"]["bf16_decode_m"]
    mk = ["1", "4", "16", "64", "256", "1024"]
    xm = np.arange(len(mk) + 2)
    f16_tf = [dec_f16[k]["event_tflops"] for k in mk] + [
        res["module1_compute"]["gemm_fp16_square_fwd"]["4096"]["event_tflops"],
        res["module1_compute"]["gemm_fp16_square_fwd"]["8192"]["event_tflops"],
    ]
    bf16_tf = [dec_bf16[k]["event_tflops"] for k in mk] + [
        deep["bf16_and_misaligned_gemm"]["bf16_square"]["4096"]["event_tflops"],
        deep["bf16_and_misaligned_gemm"]["bf16_square"]["8192"]["event_tflops"],
    ]
    f16_us = [dec_f16[k]["event_us"] for k in mk] + [
        res["module1_compute"]["gemm_fp16_square_fwd"]["4096"]["event_us"],
        res["module1_compute"]["gemm_fp16_square_fwd"]["8192"]["event_us"],
    ]

    ax1.axvspan(-0.3, 2.3, color="#EFF6FF", alpha=0.8)
    l1 = ax1.plot(xm, f16_tf, "o-", color=NAVY, lw=2.3, ms=6, label="XBLAS FP16 算力 (1024×4096² 峰值 305.5 T!)")
    l2 = ax1.plot(xm, bf16_tf, "s--", color=ORANGE, lw=2.1, ms=5.8, label="XBLAS BF16 算力 (8192³ 峰值 118.5 T, ~0.44× FP16)")
    ax1r = ax1.twinx(); ax1r.spines["top"].set_visible(False)
    l3 = ax1r.plot(xm, f16_us, "^:", color=GREEN, lw=1.9, ms=5.5, label="FP16 单次 Event 耗时 (µs)")
    ax1r.set_yscale("log"); ax1r.set_ylim(18, 6500)
    ax1r.set_ylabel("单次调用耗时 (µs, 对数坐标)", color=GREEN)
    ax1.text(0.0, 240, "M=1..16 权重驻留 96M L3:\nFP16 仅 24.5–26.1µs (1,369 GB/s)\nBF16 固定 ~55.3µs", fontsize=8.1, color=NAVY)
    ax1.set_xticks(xm); ax1.set_xticklabels(mk + ["4096³", "8192³"], fontsize=8.5)
    ax1.set_ylim(0, 340)
    ax1.set_title("(a) XBLAS FP16 / BF16 从 Decode 到大矩阵非对称算力曲线", fontsize=11.5, pad=10)
    ax1.set_xlabel("矩阵 M 维度 (固定 N=K=4096) 及 4096³/8192³ 方阵")
    ax1.set_ylabel("实测算力 (TFLOPS)", color=NAVY)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=7.8, framealpha=0.92)

    m6 = res["module6_operators"]
    ov8 = deep["bkcl_4primitives"]["8xpu"]["overlap_dual_order"]
    cv1 = deep["m6_extra"]["conv3x3"]["stride_1"]
    r_names = ["Conv3x3\n原生conv2d/\nim2col+MM", "Gather读\nHot95/\n随机", "8卡BKCL+MM\ncomm先/\n串行和", "SwiGLU(16M)\nTriton融合/\nXDNN分步", "Scatter写\nHot95/\n随机"]
    r_vals = [
        (cv1["pack_only_ms"] + cv1["packed_gemm_ms"]) / cv1["native_conv2d_ms"],
        m6["gather_4x1m_plain_us"] / m6["gather_4x1m_hot95_us"],
        (ov8["solo_gemm_us"] + ov8["solo_ar64m_us"]) / ov8["comm_first_join_us"],
        m6["swiglu_4x1m_staged_us"] / m6["swiglu_4x1m_fused_us"],
        m6["scatter_4x1m_plain_us"] / m6["scatter_4x1m_hot95_us"],
    ]
    r_cols = [NAVY, GREEN, GREEN, ORANGE, RED]
    xr = np.arange(len(r_names))
    bars = ax2.bar(xr, r_vals, width=0.48, color=r_cols)
    ax2.axhline(1.0, color="#1E293B", ls="--", lw=1.3, label="盈亏平衡分界线 (1.00×)")
    ax2.set_yscale("log"); ax2.set_ylim(0.08, 5.5)
    for b, v in zip(bars, r_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}×", ha="center", fontsize=8.6,
                 color=RED if v < 1.0 else "#1E293B")
    ax2.set_xticks(xr); ax2.set_xticklabels(r_names, fontsize=8.2)
    ax2.set_yticks([0.15, 0.4, 1.0, 2.5, 4.0]); ax2.set_yticklabels(["0.15×", "0.4×", "1.0×", "2.5×", "4.0×"])
    ax2.set_title("(b) P800 原生算子加速、8卡通信重叠与读写热点反转", fontsize=11.5, pad=10)
    ax2.set_ylabel("相对加速比 (对数坐标, >1 为加速, <1 为劣化)")
    ax2.legend(loc="upper right", fontsize=8.3)
    save_fig(fig, "p800_fig06_operators_gemm_and_fusion.png")


if __name__ == "__main__":
    plot_ppu()
    plot_ascend910c()
    plot_p800()
    print("[ALL 18 FIGURES GENERATED SUCCESSFULLY]")
