"""主机派发与设备单流生产者-消费者排队时间线模型 (Host-Device Stream Timeline Model)。

核心物理机制：
1. 独立主机派发时间轴：Python 解释器、框架分发器 (c10::Dispatcher) 与底层驱动入队 (mcLaunchKernel)
   串行推进主机时钟 t_cpu，不受设备核函数体耗时直接阻塞（直至步末显式同步读回 Token ID）；
2. 单流 FIFO 生产者-消费者递推：
   - 若下一核函数入队完成时刻晚于前一核函数结束时刻，设备流出现饥饿空泡，暴露主机派发与门铃唤醒延迟；
   - 若下一核函数已提前写入硬件环形队列，设备命令处理器 (CP) 在前核执行期间并发预取包头，仅暴露硬件包切换间隙；
3. 步末主机读回同步：每步生成末尾需等待设备流排空并将采样/贪婪解码出的 Token ID 传回主机内存。
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ..schemas.profile_schema import HardwareProfile


@dataclass(frozen=True)
class HostDeviceTimelineConfig:
    """由硬件校准档案导出的主机派发、门铃传输、流内切换间隙与步末同步参数。"""

    driver_launch_host_us: float
    python_dispatch_per_launch_us: float
    aten_metadata_call_us: float
    cp_queued_gap_us: float
    doorbell_transit_us: float
    first_step_setup_us: float
    token_sync_overhead_us: float

    @classmethod
    def from_profile(cls, profile: HardwareProfile) -> "HostDeviceTimelineConfig":
        q = profile.quota
        driver_host = max(0.5, float(q.launch_overhead_host_us))
        cp_gap = max(0.5, float(q.launch_overhead_graph_us))
        doorbell = max(0.4, float(q.launch_overhead_device_us) - cp_gap)
        py_disp = (
            float(q.python_dispatch_per_launch_us)
            if q.python_dispatch_per_launch_us is not None
            else max(1.0, float(q.standalone_event_envelope_us) - driver_host - cp_gap)
        )
        meta_call = (
            float(q.aten_metadata_call_us)
            if q.aten_metadata_call_us is not None
            else round(py_disp / 6.0, 6)
        )
        sync_us = round(2.0 * float(q.standalone_event_envelope_us), 3)
        return cls(
            driver_launch_host_us=driver_host,
            python_dispatch_per_launch_us=py_disp,
            aten_metadata_call_us=meta_call,
            cp_queued_gap_us=cp_gap,
            doorbell_transit_us=doorbell,
            first_step_setup_us=0.0,
            token_sync_overhead_us=sync_us,
        )


@dataclass(frozen=True)
class HostDeviceKernelEvent:
    """流上单次设备执行活动（核函数或异步拷贝）及其前置非下发元数据调用计数。"""

    body_us: float
    preceding_metadata_calls: int = 0
    extra_host_us: float = 0.0
    is_graph_replay: bool = False


@dataclass(frozen=True)
class AsyncSchedulerStepSpec:
    """异步调度器单次 engine.step() 提交的有序设备事件与尾随元数据计数。"""

    events: Tuple[HostDeviceKernelEvent, ...]
    trailing_metadata_calls: int = 0
    is_prefill_step: bool = False


@dataclass(frozen=True)
class TimelineStepResult:
    """单步（Prefill 或单次 Decode）主机-设备时间线仿真结果与瓶颈归因。"""

    predicted_wall_us: float
    pure_stream_sum_us: float
    gpu_busy_us: float
    host_dispatch_total_us: float
    exposed_host_starvation_us: float
    exposed_cp_gap_us: float
    sync_tail_us: float
    num_launches: int
    total_aten_calls: int
    bottleneck_regime: str


def simulate_ordered_stream_timeline(
    events: Sequence[HostDeviceKernelEvent],
    config: HostDeviceTimelineConfig,
    *,
    trailing_metadata_calls: int = 0,
    is_prefill_first_step: bool = False,
) -> TimelineStepResult:
    """对按真实派发顺序排列的设备事件序列执行单流 FIFO 生产者-消费者时间线递推。"""
    n_launch = len(events)
    if n_launch == 0:
        host_only = (
            (config.first_step_setup_us if is_prefill_first_step else 0.0)
            + max(0, trailing_metadata_calls) * config.aten_metadata_call_us
        )
        return TimelineStepResult(
            predicted_wall_us=round(host_only, 3),
            pure_stream_sum_us=0.0,
            gpu_busy_us=0.0,
            host_dispatch_total_us=round(host_only, 3),
            exposed_host_starvation_us=round(host_only, 3),
            exposed_cp_gap_us=0.0,
            sync_tail_us=0.0,
            num_launches=0,
            total_aten_calls=max(0, trailing_metadata_calls),
            bottleneck_regime="host_dispatch_bound",
        )

    t_cpu = config.first_step_setup_us if is_prefill_first_step else 0.0
    t_gpu_end = 0.0
    gpu_busy = 0.0
    exposed_starvation = 0.0
    exposed_cp_gap = 0.0
    meta_calls_sum = max(0, trailing_metadata_calls)
    per_launch_host = config.driver_launch_host_us + config.python_dispatch_per_launch_us

    for idx, ev in enumerate(events):
        m_cnt = max(0, int(ev.preceding_metadata_calls))
        meta_calls_sum += m_cnt
        if ev.is_graph_replay:
            t_cpu += m_cnt * config.aten_metadata_call_us + max(0.0, float(ev.extra_host_us))
            ready_host = t_cpu
            ready_prev_gpu = t_gpu_end
        else:
            t_cpu += m_cnt * config.aten_metadata_call_us + per_launch_host + max(0.0, float(ev.extra_host_us))
            ready_host = t_cpu + config.doorbell_transit_us
            ready_prev_gpu = (t_gpu_end + config.cp_queued_gap_us) if idx > 0 else 0.0

        if ready_host >= ready_prev_gpu:
            exposed_starvation += max(0.0, ready_host - t_gpu_end)
            t_gpu_start = ready_host
        else:
            if not ev.is_graph_replay:
                exposed_cp_gap += config.cp_queued_gap_us
            t_gpu_start = ready_prev_gpu

        body = max(0.0, float(ev.body_us))
        gpu_busy += body
        t_gpu_end = t_gpu_start + body

    t_cpu += max(0, trailing_metadata_calls) * config.aten_metadata_call_us
    sync_tail = config.token_sync_overhead_us
    wall_us = max(t_cpu, t_gpu_end) + sync_tail
    pure_stream = gpu_busy + n_launch * (config.cp_queued_gap_us + config.doorbell_transit_us)

    if exposed_starvation > 0.25 * wall_us:
        regime = "host_dispatch_bound"
    elif gpu_busy > 0.75 * wall_us:
        regime = "gpu_execution_bound"
    else:
        regime = "mixed_overlap"

    return TimelineStepResult(
        predicted_wall_us=round(wall_us, 3),
        pure_stream_sum_us=round(pure_stream, 3),
        gpu_busy_us=round(gpu_busy, 3),
        host_dispatch_total_us=round(t_cpu, 3),
        exposed_host_starvation_us=round(exposed_starvation, 3),
        exposed_cp_gap_us=round(exposed_cp_gap, 3),
        sync_tail_us=round(sync_tail, 3),
        num_launches=n_launch,
        total_aten_calls=n_launch + meta_calls_sum,
        bottleneck_regime=regime,
    )


def simulate_grouped_step_timeline(
    *,
    kernel_body_groups: Sequence[Tuple[int, float]],
    total_aten_calls: int,
    config: HostDeviceTimelineConfig,
    is_prefill_first_step: bool = False,
    interleave_blocks: int = 36,
) -> TimelineStepResult:
    """在仅有按路由聚合的 (调用次数, 单次核体耗时) 统计与总 ATen 调用数时重建分块交错流时间线。"""
    clean_groups = [(max(0, int(c)), max(0.0, float(b))) for c, b in kernel_body_groups if int(c) > 0]
    total_launches = sum(c for c, _ in clean_groups)
    if total_launches == 0:
        return simulate_ordered_stream_timeline(
            (),
            config,
            trailing_metadata_calls=max(0, total_aten_calls),
            is_prefill_first_step=is_prefill_first_step,
        )

    non_launching = max(0, int(total_aten_calls) - total_launches)
    n_blk = max(1, int(interleave_blocks))
    head_bodies: List[float] = []
    per_blk_bodies: List[List[float]] = [[] for _ in range(n_blk)]
    tail_bodies: List[float] = []

    for cnt, body in clean_groups:
        if cnt >= n_blk:
            q_cnt, rem = divmod(cnt, n_blk)
            for b_i in range(n_blk):
                rep = q_cnt + (1 if b_i < rem else 0)
                per_blk_bodies[b_i].extend([body] * rep)
        elif not head_bodies:
            head_bodies.extend([body] * cnt)
        else:
            tail_bodies.extend([body] * cnt)

    ordered_bodies: List[float] = list(head_bodies)
    for b_list in per_blk_bodies:
        ordered_bodies.extend(b_list)
    ordered_bodies.extend(tail_bodies)

    base_meta, rem_meta = divmod(non_launching, total_launches)
    events = [
        HostDeviceKernelEvent(
            body_us=b_val,
            preceding_metadata_calls=base_meta + (1 if idx < rem_meta else 0),
        )
        for idx, b_val in enumerate(ordered_bodies)
    ]
    return simulate_ordered_stream_timeline(
        events,
        config,
        trailing_metadata_calls=0,
        is_prefill_first_step=is_prefill_first_step,
    )


def simulate_async_visible_token_timeline(
    scheduler_steps: Sequence[AsyncSchedulerStepSpec],
    steps_per_visible_token: Sequence[int],
    config: HostDeviceTimelineConfig,
) -> List[TimelineStepResult]:
    """对开启异步超前调度的多步生成请求执行连续双时钟 (t_cpu, t_gpu_end) 可见 Token 时间线递推。

    物理机制：
    第 w 个可见窗口按 steps_per_visible_token[w] 依次在主机侧入队若干个 scheduler_step，
    设备单流 FIFO 连续执行已入队算子；窗口末尾主机同步等待第 w 个已完成计算步 (step w) 的输出 Token D2H 就绪。
    """
    t_cpu = 0.0
    t_gpu_end = 0.0
    has_prior_gpu_event = False
    per_launch_host = config.driver_launch_host_us + config.python_dispatch_per_launch_us

    step_gpu_done: List[float] = []
    results: List[TimelineStepResult] = []
    step_cursor = 0
    prev_vis_wall = 0.0

    last_real_step_idx = max(
        (idx for idx, st in enumerate(scheduler_steps) if st.events),
        default=max(0, len(scheduler_steps) - 1),
    )
    total_vis_wins = len(steps_per_visible_token)

    for win_idx, n_steps_in_win in enumerate(steps_per_visible_token):
        win_gpu_busy = 0.0
        win_starv = 0.0
        win_cp_gap = 0.0
        win_launches = 0
        win_meta = 0
        cpu_start_win = t_cpu

        for _ in range(max(0, int(n_steps_in_win))):
            if step_cursor >= len(scheduler_steps):
                break
            st_spec = scheduler_steps[step_cursor]
            if st_spec.is_prefill_step and step_cursor == 0:
                t_cpu += config.first_step_setup_us
            for ev in st_spec.events:
                m_cnt = max(0, int(ev.preceding_metadata_calls))
                win_meta += m_cnt
                if ev.is_graph_replay:
                    t_cpu += m_cnt * config.aten_metadata_call_us + max(0.0, float(ev.extra_host_us))
                    ready_host = t_cpu
                    ready_prev_gpu = t_gpu_end
                else:
                    t_cpu += m_cnt * config.aten_metadata_call_us + per_launch_host + max(0.0, float(ev.extra_host_us))
                    ready_host = t_cpu + config.doorbell_transit_us
                    ready_prev_gpu = (t_gpu_end + config.cp_queued_gap_us) if has_prior_gpu_event else 0.0
                    win_launches += 1

                if ready_host >= ready_prev_gpu:
                    win_starv += max(0.0, ready_host - t_gpu_end)
                    t_gpu_start = ready_host
                else:
                    if not ev.is_graph_replay:
                        win_cp_gap += config.cp_queued_gap_us
                    t_gpu_start = ready_prev_gpu

                body = max(0.0, float(ev.body_us))
                win_gpu_busy += body
                t_gpu_end = t_gpu_start + body
                has_prior_gpu_event = True

            trail_m = max(0, int(st_spec.trailing_metadata_calls))
            win_meta += trail_m
            t_cpu += trail_m * config.aten_metadata_call_us
            step_gpu_done.append(t_gpu_end)
            step_cursor += 1

        future_wins = max(0, total_vis_wins - 1 - win_idx)
        target_step_idx = (
            max(0, min(len(step_gpu_done) - 1, last_real_step_idx - future_wins))
            if step_gpu_done
            else -1
        )
        target_gpu_done = step_gpu_done[target_step_idx] if target_step_idx >= 0 else t_gpu_end
        sync_ready = target_gpu_done + config.token_sync_overhead_us
        t_cpu = max(t_cpu, sync_ready)
        vis_wall = t_cpu
        delta_wall = max(0.0, vis_wall - prev_vis_wall)
        prev_vis_wall = vis_wall
        host_disp_win = max(0.0, vis_wall - cpu_start_win)
        pure_stream = win_gpu_busy + win_launches * (config.cp_queued_gap_us + config.doorbell_transit_us)

        if win_starv > 0.25 * max(1.0, delta_wall):
            regime = "host_dispatch_bound"
        elif win_gpu_busy > 0.75 * max(1.0, delta_wall):
            regime = "gpu_execution_bound"
        else:
            regime = "mixed_overlap"

        results.append(
            TimelineStepResult(
                predicted_wall_us=round(delta_wall, 3),
                pure_stream_sum_us=round(pure_stream, 3),
                gpu_busy_us=round(win_gpu_busy, 3),
                host_dispatch_total_us=round(host_disp_win, 3),
                exposed_host_starvation_us=round(win_starv, 3),
                exposed_cp_gap_us=round(win_cp_gap, 3),
                sync_tail_us=round(config.token_sync_overhead_us, 3),
                num_launches=win_launches,
                total_aten_calls=win_launches + win_meta,
                bottleneck_regime=regime,
            )
        )
    return results
