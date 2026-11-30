"use strict";

const element = id => document.getElementById(id);
const duration = value => value == null ? "无法拆分" : value.toFixed(3) + " µs";

function groupedWorkLines(report) {
  const lines = [];
  for (const op of report.grouped_work) {
    const axis = op.mode.slice(-1).toUpperCase();
    lines.push(op.groups + " 组矩阵乘，" + axis + " 维按 " + op.offsets_tensor + " 分段");
    if (op.group_lengths != null) {
      lines.push("分段长度 [" + op.group_lengths.join(", ") + "]，活跃组 " + op.active_groups +
                 "，逻辑计算量 " + op.logical_mma_flops.toLocaleString() + " FLOP");
    } else {
      lines.push("分段长度由运行时张量决定。逻辑计算量范围 " +
                 op.logical_mma_flops_range.map(n => n.toLocaleString()).join("–") + " FLOP");
    }
  }
  for (const subtotal of report.independent_group_diagnostics) {
    lines.push("各组独立执行的矩阵乘核体小计 " + duration(subtotal.matrix_body_subtotal_us) +
               "，含各次派发 " + duration(subtotal.matrix_stream_subtotal_us));
    if (subtotal.zero_fill_bytes) lines.push("空收缩维输出另需清零 " + subtotal.zero_fill_bytes + " B");
  }
  return lines;
}

function reductionLines(stage) {
  const r = stage.wave_reduction;
  const fields = [];
  if (r.shared_partial_bytes_per_cta_all_panels != null) {
    fields.push("每 CTA 持有一行", "每行 " + r.panels_per_row + " 个面板，每面板 " + r.panel_elements + " 个元素",
                "每 CTA 的共享部分和共 " + r.shared_partial_bytes_per_cta_all_panels + " B");
  } else if (r.wave_jobs != null) {
    fields.push("共 " + r.wave_jobs + " 个 wave 任务");
    if (r.serial_job_batches_per_full_cta != null) fields.push("整块串行 " + r.serial_job_batches_per_full_cta + " 批任务");
  } else {
    if (r.rows_per_cta != null) fields.push("每 CTA " + r.rows_per_cta + " 行");
    if (r.waves_per_row != null) fields.push("每行 " + r.waves_per_row + " 个 wave");
  }
  for (const [key, unit] of [["shuffle_steps_per_row", " 步 shuffle/行"], ["shuffle_steps_per_job", " 步 shuffle/任务"],
                             ["cta_barriers", " 次 CTA 屏障"], ["cta_barriers_per_row_batch", " 次 CTA 屏障/行批"],
                             ["wave_load_requests", " 次 wave 读"], ["wave_store_requests", " 次 wave 写"]]) {
    if (r[key] != null) fields.push(r[key] + unit);
  }
  if (r.dependent_path_us != null) fields.push("最长依赖路径 " + duration(r.dependent_path_us));
  return fields.length ? [stage.stage_name + " · " + fields.join(" · ")] : [];
}

function renderReport(report) {
  const chosen = report.selected;
  const conditional = report.prediction_status === "conditional_grouped_work";
  element("time-metrics").hidden = conditional;
  element("stage-table").hidden = conditional;
  element("strategy-heading").textContent = conditional ? "逐组工作量" : "选定实现";
  element("contracts").textContent = report.outputs.map(output =>
    output.name + "  [" + output.shape.join(", ") + "]  " + output.dtype
  ).join("\n");
  element("raw").textContent = JSON.stringify(report, null, 2);
  element("result").hidden = false;
  if (conditional) {
    element("scope").textContent = report.profile_id;
    element("framework-scope").hidden = true;
    element("search-scope").textContent = report.body_scope;
    element("strategy").textContent = groupedWorkLines(report).join("\n");
    element("stages").replaceChildren();
    return;
  }
  element("total").textContent = duration(report.predicted_us);
  element("body-time").textContent = duration(report.device_body_us);
  element("ref").textContent = duration(report.reference_us);
  element("ideal").textContent = duration(report.search.selected_ideal_resource_us);
  element("search-scope").textContent = report.search.evaluated_candidates
    ? "按同流摊销时间从 " + report.search.evaluated_candidates +
      " 个候选中选取预测最快的策略。理想资源参考采用该策略的流量、峰值速率和设备档案中的最小派发间隔。实测用于检验策略排序和耗时误差。"
    : report.body_scope;
  const peak = report.search.peak_compute_reference;
  element("peak-metric").hidden = !peak;
  if (peak) {
    element("peak-compute").textContent = duration(peak.time_us);
    element("peak-metric").title = "逐单元计算指令工作量除以设备档案的峰值，再取最大值。此项只计计算服务。";
  }
  const dimension = report.eager_reference?.launch_dimension_scenarios;
  const frameworkScope = element("framework-scope");
  frameworkScope.hidden = !dimension;
  if (dimension) {
    frameworkScope.textContent = "默认框架核体的两种估计：计入已标定的维度读取开销为 " +
      duration(dimension.device_body_with_calibrated_dimension_increment_us) + "，开销完全被覆盖时为 " +
      duration(dimension.device_body_without_dimension_increment_us) + "。标定设备 " +
      dimension.calibration_device_uuid + "。";
  }
  element("scope").textContent = [report.profile_id, report.timing_scope, report.body_scope, report.rounding_scope].join(" · ");
  const strategyLines = ["源计算图 · " + (chosen.dag_name || chosen.dag)];
  for (const group of report.communication_groups) {
    strategyLines.push(group.primitive + " · " + group.world_size + " ranks（" + group.world_size_source +
                       "） · 每 rank " + group.per_rank_bytes + " B");
  }
  const launches = chosen.strategy.launch_strategies || [];
  if (launches.length) {
    const stageNames = new Map(chosen.stages.map(stage => [stage.stage_id, stage.stage_name]));
    for (const [members, schedule] of launches) {
      const tiles = schedule.tile_sizes.map(([axis, size]) => axis + "=" + size).join(", ");
      strategyLines.push(members.map(id => stageNames.get(id) || id).join(" + ") +
        " · " + schedule.block_threads + " 线程/CTA · " + schedule.pipeline_stages + " 级流水 · " +
        schedule.movement_engine + " · " + schedule.vector_width_bytes + " B 向量 · tile " + tiles);
    }
  } else if (chosen.occupancy.grid_blocks != null && chosen.stages.some(stage => !stage.comm_net_us)) {
    strategyLines.push(
      "grid " + chosen.occupancy.grid_blocks + " · block " + chosen.strategy.block_threads +
      " · 向量宽度 " + chosen.strategy.vector_width_bytes + " B · 活跃 CU " + chosen.occupancy.active_cu_count,
      "tile " + chosen.strategy.tile_sizes.map(([axis, size]) => axis + "=" + size).join(", ")
    );
  }
  for (const stage of chosen.stages) {
    const reduction = stage.wave_reduction;
    if (reduction) {
      strategyLines.push(...reductionLines(stage));
    }
    const loop = stage.matrix_loop;
    if (loop) {
      strategyLines.push(stage.stage_name + " · " + loop.grid_blocks + " 个 CTA × " +
                         loop.k_iterations_per_cta + " 次 K 循环 = " + loop.total_cta_iterations + " 次块内迭代");
      if (loop.mma_wave_instructions != null) {
        const loads = Object.entries(loop.global_wave_loads_by_lane_bytes)
          .map(([width, count]) => count + " 次 × " + width + " B/通道");
        strategyLines.push("MMA 波指令 " + loop.mma_wave_instructions + " 次 · 全局读 " + loads.join("、"));
        if (loop.global_load_issue_rate) {
          strategyLines.push("全局读发射服务 " + duration(loop.global_load_issue_service_us));
        }
        if (loop.one_cta_mma_floor_us != null) {
          strategyLines.push("最忙 CTA 执行 " + loop.max_mma_wave_instructions_per_cta +
                             " 条 MMA，单 CTA 计算下界 " + duration(loop.one_cta_mma_floor_us));
        }
        if (loop.bsm_dependent_handoff) {
          const handoff = loop.bsm_dependent_handoff;
          strategyLines.push("BSM 热面板由 " + handoff.waves_per_cta + " 个 wave 协作，按冷热占比折算" +
                             "每面板平均额外等待 " + handoff.applied_mean_ns.toFixed(1) + " ns");
        }
      }
    }
  }
  element("strategy").textContent = strategyLines.join("\n");
  element("stages").replaceChildren(...chosen.stages.map(stage => {
    const row = document.createElement("tr");
    for (const key of ["stage_name", "hbm_bytes", "l2_bytes", "mem_net_us", "comp_net_us", "comm_net_us"]) {
      const cell = document.createElement("td");
      cell.textContent = stage.comm_net_us && stage[key] === 0 ? "—" : stage[key];
      row.append(cell);
    }
    return row;
  }));
}

element("operator-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  element("result").hidden = true;
  element("status").textContent = "正在搜索实现策略…";
  try {
    const payload = {
      code: element("source").value,
      inputs: JSON.parse(element("inputs").value),
      fn_name: element("fn").value.trim() || undefined,
    };
    for (const key of ["outputs", "precision"]) {
      const value = element(key).value.trim();
      if (value) payload[key] = JSON.parse(value);
    }
    if (element("world-size").value) {
      payload.deployment = {world_size: element("world-size").valueAsNumber};
    }
    const response = await fetch("/api/evaluate-op", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
    });
    const report = await response.json();
    if (!response.ok) throw new Error(report.error || response.statusText);
    renderReport(report);
    element("status").textContent = Object.keys(report.validation_tolerances).length ? "数值容差待真机核验" : "";
  } catch (error) {
    element("status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

async function openRecordedContract() {
  const query = new URLSearchParams(location.search);
  if (!query.has("round") || !query.has("case")) return;
  const response = await fetch("/api/operator-rounds?" + new URLSearchParams({round: query.get("round")}));
  const round = await response.json();
  if (!response.ok) throw Error(round.error || response.statusText);
  const record = round.cases.find(item => item.case_id === query.get("case"));
  if (!record?.contract?.code) throw Error("这条记录缺少 PyTorch 源码。");
  const contract = record.contract;
  element("return-timeline").href = "/operator-timeline?" + new URLSearchParams({
    round: round.round_id, case: record.case_id
  });
  element("source").value = contract.code;
  element("fn").value = contract.fn_name || "";
  for (const key of ["inputs", "outputs", "precision"]) {
    element(key).value = contract[key] == null ? "" : JSON.stringify(contract[key], null, 2);
  }
}

openRecordedContract().catch(error => { element("status").textContent = error.message; });
