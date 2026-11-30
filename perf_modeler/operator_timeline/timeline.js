"use strict";

const get = id => document.getElementById(id);
const units = new Intl.NumberFormat("zh-CN", { maximumSignificantDigits: 6 });
const number = value => Number.isFinite(value) ? units.format(value) : "—";
const time = value => Number.isFinite(value) ? number(value) + " μs" : "—";
const sourceLabel = { actual: "真机 Profiler", model: "模型估算" };
let round;
let sample;
let rows = [];
let selected;
let extent = 0;

function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function describe(value) {
  if (value == null) return "—";
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(describe).join(", ");
  if (typeof value === "object") return JSON.stringify(value, null, 2);
  return String(value);
}

function fields(container, values) {
  const list = element("dl", undefined, "value-grid");
  for (const [name, value] of Object.entries(values)) {
    const entry = element("dd", describe(value));
    const file = typeof value === "string" && value.match(/^build\/operator_evidence\/(.+)$/);
    if (file) {
      const parts = file[1].split("/");
      const link = element("a", parts.at(-1));
      link.href = "/operator-evidence/" + parts.map(encodeURIComponent).join("/");
      link.download = parts.at(-1);
      entry.replaceChildren(link);
    } else if (typeof value === "string" && /^\?round=[a-zA-Z0-9_-]+$/.test(value)) {
      const link = element("a", value.slice(7));
      link.href = value;
      entry.replaceChildren(link);
    }
    list.append(element("dt", name), entry);
  }
  container.replaceChildren(list);
}

function option(value, label) {
  return new Option(label, value);
}

function shapeLabel(shapes) {
  if (!shapes || typeof shapes !== "object") return describe(shapes);
  if (Array.isArray(shapes)) {
    if (shapes.every(Number.isFinite)) return shapes.join(" × ");
    return shapes.map(shapeLabel).join(" / ");
  }
  return Object.entries(shapes).map(([name, shape]) => name + " [" + shapeLabel(shape) + "]").join("  ");
}

async function fetchJson(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}

async function loadRounds() {
  const {entries} = await fetchJson("/api/operator-rounds?journal=1");
  const rounds = entries.map(item => item.id);
  const query = new URLSearchParams(location.search);
  const filter = get("journal-filter");
  filter.value = query.get("q") || "";
  function showJournal() {
    const term = filter.value.trim().toLocaleLowerCase();
    const matches = entries.filter(item => (item.id + " " + item.note).toLocaleLowerCase().includes(term));
    const lines = matches.map(item => {
      const row = element("tr");
      const first = element("td");
      const link = element("a", item.id);
      const params = new URLSearchParams({round: item.id});
      if (term) params.set("q", filter.value.trim());
      link.href = item.report_url || "?" + params;
      first.append(link);
      row.append(first, element("td", item.count), element("td", item.note));
      return row;
    });
    if (!lines.length) {
      const row = element("tr");
      const cell = element("td", "没有匹配的轮次");
      cell.colSpan = 3;
      row.append(cell);
      lines.push(row);
    }
    get("journal-entries").replaceChildren(...lines);
    return matches;
  }
  filter.addEventListener("input", () => {
    showJournal();
    const url = new URL(location.href);
    if (filter.value.trim()) url.searchParams.set("q", filter.value.trim());
    else url.searchParams.delete("q");
    history.replaceState(null, "", url);
  });
  const matching = showJournal();
  if (location.hash === "#journal") get("journal").open = true;
  get("round").replaceChildren(...rounds.map(id => option(id, id)));
  if (!rounds.length) {
    get("status").textContent = "暂无轮次文件。采集结果保存在本机 build/operator_rounds。";
    return;
  }
  const requested = new URLSearchParams(location.search);
  if (rounds.includes(requested.get("round"))) get("round").value = requested.get("round");
  else if (filter.value && matching.length) get("round").value = matching[0].id;
  await loadRound(requested.get("case"));
}

function serviceWindows(data) {
  const coverage = data.service_coverage || [];
  const replay = data.service_replay || [];
  get("service-windows").hidden = !coverage.length;
  get("replay-panel").hidden = !replay.length;
  const share = (value, total) => total ? number(100 * value / total) + "%" : "—";
  const line = values => {
    const row = element("tr");
    row.append(...values.map(value => element("td", value)));
    return row;
  };
  const paired = data.service_answer_pairs || [];
  get("answer-pairs").hidden = !paired.length;
  const armNames = {baseline: "原生", candidate: "归一化替换", combined: "多算子替换",
    "native-repeat": "原生复测", "native-warm": "原生热测", "combined-warm": "多算子热测",
    kv: "仅 KV 写回"};
  get("answer-pair-rows").replaceChildren(...paired.map(p => line([
    armNames[p.left] || p.left, armNames[p.right] || p.right, p.pairs, p.identical, p.answer,
    [p.left_wins, p.right_wins].map(number).join(" / "), number(p.strict_answer),
    [p.strict_left_wins, p.strict_right_wins].map(number).join(" / "), number(p.ttft_ms), number(p.tpot_ms)
  ])));
  const questions = data.service_question_results || [];
  const warmQuestions = data.service_warm_question_results || [];
  get("question-results").hidden = questions.length === 0;
  get("question-pass-label").hidden = warmQuestions.length === 0;
  const pass = get("question-pass");
  pass.value = "first";
  const subset = get("question-subset");
  const score = x => x ? "对" : "错";
  function renderQuestions() {
    const selected = (pass.value === "warm" ? warmQuestions : questions).filter(({native, candidate, identical_text}) => {
      if (subset.value === "score") return native.numeric_correct !== candidate.numeric_correct
        || native.strict_correct !== candidate.strict_correct;
      if (subset.value === "format") return [native, candidate].some(g => g.numeric_correct !== g.strict_correct);
      if (subset.value === "text") return !identical_text;
      return true;
    });
    get("question-result-rows").replaceChildren(...selected.map(q => line([
      q.id, q.expected, q.native.last_line, [q.native.strict_correct, q.native.numeric_correct].map(score).join(" / "),
      q.candidate.last_line, [q.candidate.strict_correct, q.candidate.numeric_correct].map(score).join(" / "),
      q.identical_text ? "是" : "否"
    ])));
  }
  subset.onchange = pass.onchange = renderQuestions;
  renderQuestions();
  const deployed = data.service_realized_families || [];
  get("service-installed").hidden = !deployed.length;
  const familyNames = {selected_plain: "RMSNorm", selected_fused: "残差加法 + RMSNorm",
    selected_kv: "分页 KV 写回", selected_silu: "SiLU 门控", selected_sum: "专家归约"};
  get("installed-rows").replaceChildren(...deployed.map(r => line([
    r.window, familyNames[r.family] || r.family, r.calls, r.unchanged_geometry,
    ...[r.native, r.body, r.copy, r.realized].map(number), r.faster
  ])));
  get("service-coverage-rows").replaceChildren(...coverage.map(w => line([
    w.file, w.rank, w.assigned_activities + "/" + w.activities,
    w.forecasted_contracts + "/" + w.contracts, w.modelable_calls + "/" + w.annotated_calls,
    share(w.predicted_device_sum_us, w.native_sum_us),
    w.priced_before_trace_us == null ? "—" : share(w.priced_before_trace_us,w.native_sum_us),
    share(w.implemented_device_sum_us, w.native_sum_us),
    number(w.native_busy_us / 1000)
  ])));
  const names = {native:"原始实测", predicted:"预测核体", predicted_with_regions:"含整段融合函数的预测",
                 service_rms:"服务内归一化实测回放", service_combined:"服务内多算子实测回放", service_kv:"服务内仅替换 KV 写回",
                 fp32_vector_decode:"分页向量直写（跨节点同架构回放）",
                 predicted_before_profiling:"本窗采集前已有的预测",
                 implemented:"已验证数值的实作", service_configuration:"250 题服务启用的实现", paired_improvements:"配对实测更快"};
  get("service-replay-rows").replaceChildren(...replay.map(w => line([
    w.file, w.rank, names[w.scenario], w.substituted_calls, ...[
      w.native_span_us, w.replay_span_us, w.span_difference_us, w.replay_device_union_us
    ].map(us => number(us / 1000))
  ])));
  const communication = data.service_communication || [];
  get("communication-panel").hidden = !communication.length;
  get("service-comm-rows").replaceChildren(...communication.map(row => line([
    row.window, row.op, (row.bucket || []).join(" / "), row.ranks.join(", "), row.paired + "/" + row.observed, row.aligned,
    ...[row.faster_rank_p50_us,row.slower_rank_p50_us,row.predicted_body_p50_us,row.host_spread_us,
        row.start_spread_us,row.end_spread_us,row.common_interval_us,row.last_arrival_to_last_finish_us,row.spread_uncertainty_p50_us].map(number)
  ])));
  const fullComm = data.service_full_communication || [];
  get("all-collectives-panel").hidden = !fullComm.length;
  get("all-collectives-rows").replaceChildren(...fullComm.map(row => line([
    row.kernel, row.input_elements, row.marked ? "有" : "无", row.pairs,
    ...[row.shorter_rank_p50_us, row.longer_rank_p50_us, row.start_spread_us, row.end_spread_us].map(number)
  ])));
  const regions = data.service_regions || [];
  get("region-panel").hidden = !regions.length;
  get("service-region-rows").replaceChildren(...regions.map(item => {
    const row = line(["", item.rank, item.count, item.lengths.join(", ") || "—",
                      ...[item.native, item.shape_only, item.with_lengths, item.C, item.C == null ? item.timed_candidate : null, item.candidate_minus_P, item.paired_gain].map(number),
                      item.trial_status || "—"]);
    const link = element("a", item.family);
    link.href = "?" + new URLSearchParams({round:data.round_id, case:item.id});
    row.firstChild.append(link);
    return row;
  }));
  const familyErrors = data.service_family_errors || [];
  get("family-errors").hidden = !familyErrors.length;
  get("family-error-rows").replaceChildren(...familyErrors.map(row => line([
    row.family, row.rank, row.priced, row.higher_than_native, row.ordinary_pairs,
    number(row.mean_abs_native_us), number(row.mean_abs_ordinary_us), row.implemented_pairs,
    number(row.mean_abs_implementation_us), row.changed_prices_with_ordinary_native,
    number(row.changed_mean_abs_before_us), number(row.changed_mean_abs_after_us)
  ])));
  const items = data.service_comparisons || [];
  get("service-operators").hidden = !items.length;
  const filter = get("service-filter");
  filter.value = "";
  function matches() {
    const term = filter.value.trim().toLowerCase();
    const visible = items.filter(x => [x.family, x.shape, x.case_id].join(" ").toLowerCase().includes(term));
    get("service-operator-rows").replaceChildren(...visible.map(x => {
      const row = line(["", x.rank, x.count, ...[x.N, x.ordinary_N_us, x.P, x.ordinary_signed_us, x.ordinary_abs_us, x.C, x.C == null ? x.timed_candidate : null, x.candidate_minus_P, x.paired_gain].map(number),
                        x.trial_status || "—", x.reference_scope || "—"]);
      const link = element("a", x.shape ? [x.family, x.shape, x.case_id.slice(0, 8)].join(" · ") : x.family + " · " + x.case_id);
      link.title = x.case_id;
      link.href = "?" + new URLSearchParams({round:data.round_id, case:x.case_id});
      row.firstChild.append(link);
      row.title = x.reason || "";
      return row;
    }));
  }
  filter.oninput = matches;
  matches();
}

function showReferenceServices(records) {
  get("other-service-stacks").hidden = records.length === 0;
  get("other-service-records").replaceChildren(...records.map(record => {
    const section = element("section");
    section.append(element("h3", record.label || record.archive));
    const metadata = element("div");
    const backend = record.attention_backend ?? null;
    const graph = record.graph || {};
    const evidence = {
      "实测状态": record.status,
      "节点": record.node,
      "GPU": record.gpus,
      "模型": record.model,
      "权重校验": record.weights_sha256 ?? record.weights_reference,
      "张量并行度": record.tp_size,
      "推理框架版本": record.framework_version ?? record.vllm,
      "PyTorch": record.torch,
      "注意力后端": backend,
      "Prefill 图执行": graph.prefill,
      "Decode 图执行": graph.decode,
      "图执行日志": graph.evidence,
      "档案": record.archive,
    };
    if (record.reason) evidence["运行记录"] = record.reason;
    (record.evidence || []).forEach((item, i) => { evidence["证据 " + (i + 1)] = item; });
    fields(metadata, evidence);
    section.append(metadata);

    if (record.runs.length) {
      const wrap = element("div", undefined, "table-scroll");
      const table = element("table");
      const header = element("tr");
      for (const label of ["配置", "完成题数", "正确题数", "正确率", "输出 token", "输出 token/s",
                           "TTFT P50 (ms)", "TPOT P50 (ms)", "墙钟 (s)"]) {
        header.append(element("th", label));
      }
      const head = element("thead");
      head.append(header);
      const body = element("tbody");
      for (const run of record.runs) {
        const row = element("tr");
        const accuracy = Number.isFinite(run.accuracy) ? number(100 * run.accuracy) + "%" : "—";
        const values = [run.label ?? "—", number(run.completed) + "/" + number(run.requested), number(run.correct),
                        accuracy, ...[run.output_tokens, run.output_tokens_per_s, run.ttft_ms_p50,
                                      run.tpot_ms_p50, run.wall_s].map(number)];
        row.append(...values.map(value => element("td", value)));
        body.append(row);
      }
      table.append(head, body);
      wrap.append(table);
      section.append(wrap);
      const sources = {};
      for (const run of record.runs) {
        if (run.summary) sources[(run.label || "服务") + "逐轮结果"] = run.summary;
      }
      if (Object.keys(sources).length) {
        const files = element("div");
        fields(files, sources);
        section.append(files);
      }
    }
    return section;
  }));
}

async function compressedEvidence(file) {
  const route = file.replace(/^build\/operator_evidence\//, "").split("/").map(encodeURIComponent).join("/");
  const response = await fetch("/operator-evidence/" + route);
  if (!response.ok) throw Error(response.status + " " + file);
  return new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).json();
}

function b4DeviceEvents(trace) {
  const activities = [];
  const graphs = new Set(trace.traceEvents
    .filter(e => e.name?.toLowerCase().includes("graphlaunch") && e.args?.correlation != null)
    .map(e => e.args.correlation));
  for (const [index, event] of trace.traceEvents.entries()) {
    if (!["kernel", "gpu_memcpy", "gpu_memset"].includes(event.cat)) continue;
    const args = event.args || {};
    activities.push({index, name:event.name, ts:event.ts, dur:event.dur, stream:args.stream ?? event.tid,
      grid:args.grid, block:args.block, shared:args["shared memory"], kernel:event.cat === "kernel",
      graph:graphs.has(args.correlation) ? args.correlation : null});
  }
  return activities.sort((a, b) => a.ts - b.ts);
}

function allB4KernelPairs(native, candidate, substitutions) {
  function segments(events) {
    const streams = new Map();
    for (const event of events) {
      if (!event.kernel) continue;
      if (!streams.has(event.stream)) streams.set(event.stream, []);
      const spans = streams.get(event.stream);
      if (!spans.length || spans.at(-1)[0].graph !== event.graph) spans.push([]);
      spans.at(-1).push(event);
    }
    return streams;
  }
  const streams = segments(candidate), records = [];
  const byNativeIndex = new Map(substitutions.map(row => [row.events[0].index, row]));
  for (const [stream, left] of segments(native)) {
    const right = streams.get(stream);
    if (!right || left.length !== right.length) continue;
    left.forEach((a, i) => {
      const b = right[i];
      if ((a[0].graph === null) !== (b[0].graph === null) || a.length !== b.length) return;
      if (!a.every((e, j) => e.name === b[j].name || byNativeIndex.get(e.index)?.events[1].index === b[j].index)) return;
      a.forEach((e,j) => {
        const other = b[j], match = byNativeIndex.get(e.index);
        records.push({stream, span_order:i, kernel_order:j, events:[e, other],
          following_d2d_us:match?.following_d2d_us,
          same_geometry:JSON.stringify([e.grid, e.block, e.shared]) === JSON.stringify([other.grid, other.block, other.shared])});
      });
    });
  }
  return records.sort((a,b) => a.events[0].ts - b.events[0].ts);
}

function drawB4Page(groups) {
  const canvas = get("b4-canvas");
  const left = 100, width = canvas.width - left - 15;
  const lanes = groups.filter(([, events]) => events.length);
  canvas.height = lanes.length * 25 + 30;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const limits = lanes.map(([, events, origin]) => {
    const start = origin ?? Math.min(...events.map(e => e.ts));
    return [start, Math.max(...events.map(e => e.ts + e.dur)) - start];
  });
  const span = Math.max(1, ...limits.map(l => l[1]));
  ctx.font = "13px system-ui";
  lanes.forEach(([label, events], i) => {
    const y = i * 25 + 9;
    ctx.fillStyle = "#323c45";
    ctx.fillText(label, 3, y + 10);
    ctx.fillStyle = label.startsWith("原生") ? "#1e748a" : "#ad5939";
    for (const e of events) {
      const x = left + width * (e.ts - limits[i][0]) / span;
      ctx.fillRect(x, y, Math.max(1, width * e.dur / span), 12);
    }
  });
  ctx.fillStyle = "#323c45";
  ctx.fillText("0", left, canvas.height - 5);
  const end = number(span) + " µs";
  ctx.fillText(end, canvas.width - ctx.measureText(end).width - 7, canvas.height - 5);
}

function serviceRawTraces(data) {
  const panel = get("service-raw-b4");
  const manifest = data.service_raw_traces;
  panel.hidden = !manifest;
  panel.ontoggle = null;
  if (!manifest) return;
  const rank = get("b4-rank"), mode = get("b4-mode"), filter = get("b4-find");
  rank.replaceChildren(...Object.keys(manifest.windows).sort().map(r => option(r, r)));
  const params = new URLSearchParams(location.search);
  if (params.has("traceRank") && manifest.windows[params.get("traceRank")]) rank.value = params.get("traceRank");
  if (["native", "kv", "paired", "all-pairs"].includes(params.get("traceMode"))) mode.value = params.get("traceMode");
  else mode.value = "paired";
  const cache = new Map();
  let dataset = [], page = 0, revision = 0, population = "";
  const pageSize = 60;
  function load(path, convert) {
    if (!cache.has(path)) {
      cache.set(path, compressedEvidence(path).then(convert).catch(error => {
        cache.delete(path);
        throw error;
      }));
    }
    return cache.get(path);
  }
  function render() {
    const paired = mode.value === "paired" || mode.value === "all-pairs", q = filter.value.toLowerCase();
    const filtered = q ? dataset.filter(row => row.events.some(e => e.name.toLowerCase().includes(q))) : dataset;
    page = Math.min(Math.max(page, 0), Math.max(0, Math.ceil(filtered.length / pageSize) - 1));
    const shown = filtered.slice(page * pageSize, (page + 1) * pageSize);
    const headers = paired
      ? ["流 / 图段 / 核序", "原生核 / 原始索引", "原生时间戳", "原生 µs", "替换核 / 原始索引",
         "替换时间戳", "替换 µs", "后续复制 µs", mode.value === "paired" ? "图段内其余几何一致" : "本核几何一致"]
      : ["原始索引", "流", "设备活动", "原始时间戳", "时长 µs", "grid", "block", "shared bytes"];
    const header = element("tr");
    header.append(...headers.map(label => element("th", label)));
    get("b4-columns").replaceChildren(header);
    get("b4-rows").replaceChildren(...shown.map(row => {
      const [e, c] = row.events;
      const values = paired
        ? [[row.stream, row.span_order, row.kernel_order].join(" / "), e.name + " · #" + e.index,
           e.ts, e.dur, c.name + " · #" + c.index, c.ts, c.dur, row.following_d2d_us ?? "—",
           (row.same_geometry ?? row.unchanged_geometry_identical) ? "是" : "否"]
        : [e.index, e.stream, e.name, e.ts, e.dur, e.grid?.join("×") || "—",
           e.block?.join("×") || "—", e.shared ?? "—"];
      const tr = element("tr");
      tr.append(...values.map(v => element("td", v)));
      return tr;
    }));
    const groups = paired
      ? [["原生", shown.map(row => row.events[0])], ["替换", shown.map(row => row.events[1])]]
      : Array.from(new Set(shown.map(r => r.events[0].stream)), stream => [
          (mode.value === "native" ? "原生" : "替换") + " 流 " + stream,
          shown.map(r => r.events[0]).filter(e => e.stream === stream), shown[0].events[0].ts,
        ]);
    drawB4Page(groups);
    get("b4-prev").disabled = page === 0;
    get("b4-next").disabled = (page + 1) * pageSize >= filtered.length;
    get("b4-status").textContent = filtered.length
      ? "第 " + (page * pageSize + 1) + "–" + (page * pageSize + shown.length) + " 项，共 " + filtered.length + " 项" + population
      : "此范围没有匹配的活动。";
  }
  async function show() {
    if (!panel.open) return;
    const version = ++revision;
    const files = manifest.windows[rank.value];
    const selectedRank = rank.value;
    const allPairs = mode.value === "all-pairs";
    const arms = mode.value === "paired" || allPairs ? ["native", "kv"] : [mode.value];
    dataset = []; page = 0;
    get("b4-rows").replaceChildren();
    drawB4Page([]);
    get("b4-status").textContent = "正在从本机原始轨迹读取设备活动…";
    try {
      const inputs = await Promise.all(arms.map(arm => load(files[arm], b4DeviceEvents)));
      let entries;
      if (arms.length === 1) {
        entries = inputs[0].map(e => ({events:[e]}));
      } else {
        const matches = await load(manifest.realized, value => value);
        const pairs = matches.windows["b4/rank" + selectedRank].matched_replacements;
        const indices = inputs.map(events => new Map(events.map(e => [[e.stream, e.ts].join("/"), e])));
        entries = pairs.map(record => {
          const match = Object.fromEntries(matches.columns.map((name, i) => [name, record[i]]));
          const events = [indices[0].get([match.stream, match.native_ts].join("/")),
            indices[1].get([match.stream, match.candidate_ts].join("/"))];
          if (!events.every(Boolean)) throw Error("配对索引未在原始设备轨迹中找到对应活动");
          return {...match, events};
        }).sort((a,b) => a.events[0].ts - b.events[0].ts);
        if (allPairs) entries = allB4KernelPairs(inputs[0], inputs[1], entries);
      }
      if (round !== data || revision !== version) return;
      population = allPairs ? "。原生与替换窗的 kernel 总数分别为 " +
        inputs.map(events => events.filter(e => e.kernel).length).join(" / ") + "。" : "";
      dataset = entries; page = 0; render();
    } catch (error) {
      if (round !== data || revision !== version) return;
      get("b4-status").textContent = "读取失败 · " + error.message;
      get("b4-rows").replaceChildren();
      drawB4Page([]);
    }
  }
  function select() {
    const url = new URL(location.href);
    url.searchParams.set("traceRank", rank.value);
    url.searchParams.set("traceMode", mode.value);
    history.replaceState(null, "", url);
    show();
  }
  rank.onchange = mode.onchange = select;
  filter.value = "";
  filter.oninput = () => {page = 0; render();};
  get("b4-prev").onclick = () => {page--; render();};
  get("b4-next").onclick = () => {page++; render();};
  panel.ontoggle = () => {if (panel.open) select();};
  if (params.has("traceRank")) panel.open = true;
  if (panel.open) show();
}

function precisionLabel(candidate, detailed = false) {
  if (typeof candidate?.correct !== "boolean") return "未验证";
  const label = candidate.correct ? "满足精度" : "元素超差";
  if (!detailed) return label;
  if (Array.isArray(candidate.violations) && candidate.violations.length) {
    const counts = candidate.violations.map((count, i) => {
      const input = candidate.numeric_distributions?.[i];
      return input ? input + " " + count : count;
    });
    return label + "（各输入超差元素数 " + counts.join(" / ") + "）";
  }
  return Number.isFinite(candidate.max_abs) ? label + "（最大绝对差 " + candidate.max_abs + "）" : label;
}

function compareStrategy(item) {
  const check = item.strategy_evaluation;
  const chosen = check.candidates.find(candidate => candidate.name === check.selected);
  const qualified = check.candidates.filter(candidate =>
    candidate.correct === true && candidate.geometry_matches !== false && Number.isFinite(candidate.median_us));
  const fastest = Math.min(...qualified.map(candidate => candidate.median_us));
  const leaders = qualified.filter(candidate => candidate.median_us === fastest).map(candidate => candidate.name);
  const familyTimes = new Map();
  for (const candidate of qualified) {
    if (!candidate.family) continue;
    const previous = familyTimes.get(candidate.family) ?? Infinity;
    familyTimes.set(candidate.family, Math.min(previous, candidate.median_us));
  }
  const prediction = item.prediction.predicted_us;
  const aligned = check.implemented_as_selected && chosen && chosen.geometry_matches !== false;
  const delta = aligned && Number.isFinite(prediction) && Number.isFinite(chosen.median_us)
    ? prediction - chosen.median_us : null;
  let rank = null, rankText;
  if (!aligned) {
    rankText = check.implemented_as_selected === false || chosen?.geometry_matches === false
      ? "实作与所选策略有差异" : "缺少策略对应证据";
  } else if (chosen.correct !== true || !Number.isFinite(chosen.median_us)) {
    rankText = chosen.correct === false ? "不参评" : "缺少同精度实测";
  } else {
    if (chosen.lowering?.mapping === "metadata" && chosen.median_us === 0) {
      rankText = "仅返回视图，无设备核";
    } else if (check.ranking_comparable !== false && qualified.length > 1) {
      rank = 1 + qualified.filter(candidate => candidate.median_us < chosen.median_us).length;
      const tied = qualified.some(candidate => candidate !== chosen && candidate.median_us === chosen.median_us);
      rankText = (tied ? "并列 " : "") + rank + " / " + qualified.length;
    } else {
      rankText = "仅所选实作有合格计时";
    }
  }
  return {chosen, prediction, delta, rank, rankText, leaders, fastest, familyTimes};
}

function showStrategyChecks(data) {
  const cases = (data.cases || []).filter(item => item.strategy_evaluation);
  get("strategy-checks").hidden = !cases.length;
  if (!cases.length) return;
  const results = cases.map(compareStrategy);
  const ranked = results.filter(result => result.rank !== null);
  const cost = results.filter(result => result.delta !== null);
  const passed = results.filter(result => result.chosen?.correct === true).length;
  const checked = results.filter(result => typeof result.chosen?.correct === "boolean").length;
  get("strategy-counts").textContent = cases.length + " 个契约，已核对精度的 " + checked + " 个所选实现中有 " +
    passed + " 个满足约定。" + ranked.length + " 个有同精度排名，其中 " +
    ranked.filter(result => result.rank === 1).length + " 个所选实现的中位数最快或并列最快。" +
    cost.length + " 个可核对所选实作耗时。";
  get("strategy-check-rows").replaceChildren(...cases.map((item, index) => {
    const result = results[index];
    const link = element("a", item.case_id);
    link.href = "?" + new URLSearchParams({round: data.round_id, case: item.case_id});
    const first = element("td");
    first.append(link);
    const row = element("tr");
    const best = result.leaders.length ? result.leaders.join("、") + " · " + time(result.fastest) : "—";
    const check = item.strategy_evaluation;
    const nativeCandidate = check.candidates.find(candidate => candidate.name === "native");
    const native = nativeCandidate ?? check.native_reference;
    let reference = "—";
    if (native) {
      const eligibility = native.correct === false ? "元素超差" : native.correct !== true ? "精度待核对"
        : nativeCandidate ? "计入排名" : "独立基线";
      reference = number(native.median_us) + " · " + eligibility;
      if (native.representative_copy_us > 0) {
        reference += "（代表样本中计算核 " + number(native.representative_kernel_us)
          + "，复制 " + number(native.representative_copy_us) + "）";
      }
    }
    const quality = precisionLabel(result.chosen);
    row.append(first, ...[check.selected, quality, result.rankText, best, reference,
      number(result.prediction), number(result.chosen?.median_us), number(result.delta),
      number(result.delta === null ? null : Math.abs(result.delta))].map(value => element("td", value)));
    return row;
  }));
}

function showRoundTables(data) {
  showStrategyChecks(data);
  const primitive = data.primitive_table;
  get("primitive-panel").hidden = !primitive;
  get("primitive-caption").textContent = primitive?.caption || "";
  get("primitive-columns").replaceChildren(...(primitive?.columns || []).map(label => element("th", label)));
  get("primitive-rows").replaceChildren(...(primitive?.rows || []).map(values => {
    const row = element("tr");
    row.append(...values.map(value => element("td", value)));
    return row;
  }));
  const host = data.service_host;
  const devices = host ? " · " + host.node + " C550 物理卡 " + host.physical_devices.join(" / ") : "";
  get("service-run-title").textContent = "完整测试集推理" + devices;
  get("answer-pair-title").textContent = "250 题逐题配对" + devices;
  serviceRawTraces(data);
  showReferenceServices(data.service_reference_runs || []);
  serviceWindows(data);
  const scope = data.service_reference || {};
  for (const [elementId, field] of [
    ["service-baseline", "baseline"], ["service-endpoint-scope", "endpoint"],
    ["service-vendor-scope", "vendor"], ["service-operator-scope", "operator"],
  ]) {
    const node = get(elementId);
    node.textContent = scope[field] || "";
    node.hidden = !scope[field];
  }
  const runs = data.service_runs || [];
  const planner = data.service_planner_phases || [];
  get("service-planning").hidden = !planner.length;
  get("service-planner-rows").replaceChildren(...planner.map(p => {
    const tr = element("tr");
    const values = [p.phase, ...["0", "1"].flatMap(rank => [
      number(p.ranks[rank]?.misses), number(p.ranks[rank]?.worker_seconds),
    ])];
    tr.append(...values.map(value => element("td", value)));
    return tr;
  }));
  get("service-runs").hidden = !runs.length;
  get("service-run-rows").replaceChildren(...runs.map(run => {
    const row = element("tr");
    const values = [run.label, run.completed + "/" + run.requested, run.correct, number(run.formatted_correct), number(run.output_tokens), run.length_stops,
      number(run.output_tokens_per_s), number(run.ttft_ms_p50), number(run.tpot_ms_p50), number(run.wall_s)];
    row.append(...values.map(v => element("td", v)));
    return row;
  }));
  fields(get("service-evidence"), data.service_evidence || {});
  let artifacts = data.operator_evidence || (!runs.length && data.service_evidence);
  if (!artifacts && Array.isArray(data.evidence)) {
    const files = data.evidence.filter(path => typeof path === "string" && path.startsWith("build/operator_evidence/"));
    if (files.length) {
      artifacts = Object.fromEntries(files.map(path => [path.split("/").at(-1).replace(data.round_id + "-", ""), path]));
    }
  }
  get("operator-artifacts").hidden = !artifacts;
  fields(get("operator-files"), artifacts || {});

  const comparisons = (data.contract_comparison || []);
  get("contract-comparisons").hidden = !comparisons.length;
  get("contract-comparison-rows").replaceChildren(...comparisons.map(item => {
    const row = element("tr");
    const cell = element("td");
    const link = element("a", item.case_id);
    link.href = "?" + new URLSearchParams({round: data.round_id, case: item.case_id});
    cell.append(link);
    const native = item.native_us ?? item.N_us;
    const predicted = item.predicted_us ?? item.P_us;
    const candidate = item.prototype_us ?? item.C_us;
    const numeric = item.within_tolerance ?? item.numeric_ok ?? item.correct;
    const gain = numeric === true && Number.isFinite(native) && Number.isFinite(candidate)
      ? item.realized_gain_us ?? native - candidate : null;
    const values = [native, predicted, candidate,
      Number.isFinite(candidate) && Number.isFinite(predicted) ? Math.abs(candidate - predicted) : null, gain];
    const checks = item.numeric_details ?
      Object.entries(item.numeric_details).map(([key, value]) =>
        key + " " + (typeof value === "boolean" ? (value ? "一致" : "有差异") : describe(value))).join(" · ") :
      (numeric == null ? "未测" : numeric ? "符合约定" : "有元素超差");
    row.append(cell, ...values.map(v => element("td", number(v))), element("td", checks));
    return row;
  }));
}

async function loadRound(requestedCase) {
  const id = get("round").value;
  const url = new URL(location.href);
  if (url.searchParams.get("round") !== id) {
    url.searchParams.set("round", id);
    for (const key of ["case", "traceRank", "traceMode"]) url.searchParams.delete(key);
    history.replaceState(null, "", url);
  }
  get("comparison").hidden = true;
  get("case").replaceChildren();
  get("status").textContent = "正在读取轮次…";
  const data = await fetchJson("/api/operator-rounds?round=" + encodeURIComponent(id));
  if (data.case_artifact) {
    const response = await fetch("/operator-evidence/" + encodeURIComponent(data.case_artifact));
    if (!response.ok) throw new Error("读取逐调用证据失败");
    const uncompressed = response.body.pipeThrough(new DecompressionStream("gzip"));
    Object.assign(data, await new Response(uncompressed).json());
  }
  if (get("round").value !== id) return;

  round = data;
  showRoundTables(data);
  const cases = round.cases || [];
  if (!cases.length) {
    get("status").textContent = [round.description, typeof round.summary === "string" && round.summary]
      .filter(Boolean).join(" · ") || "本轮尚无算子样本。";
    if (round.report_url) {
      const link = element("a", "查看逐项结果");
      link.href = round.report_url;
      get("status").append(" · ", link);
    }
    return;
  }
  get("case").replaceChildren(...cases.map(item => {
    if (!/^[a-f0-9]{64}$/.test(item.case_id)) return option(item.case_id, item.case_id + " · " + item.op);
    const dimensions = Object.entries(item.shapes || {})[0];
    const label = [item.op, dimensions ? shapeLabel(dimensions[1]) : "", item.case_id.slice(0, 8)].filter(Boolean);
    return option(item.case_id, label.join(" · "));
  }));
  if (cases.some(item => item.case_id === requestedCase)) get("case").value = requestedCase;
  fields(get("round-info"), Object.fromEntries(Object.entries(round).filter(([key]) =>
    !["cases", "histograms", "contracts", "primitive_table"].includes(key) && key !== "contract_comparison" && !key.startsWith("service_"))));
  get("status").textContent = typeof round.summary === "string" ? round.summary : "";
  get("comparison").hidden = false;
  showCase();
}

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function rankQuality(details) {
  const q = details.vs_eager || details.vs_cpu || details.numerics;
  if (!q) return ["—"];
  const native = Boolean(details.numerics);
  const reference = native ? "FP64 舍入参考" : details.vs_eager ? "eager" : "CPU";
  const agreed = native ? q.allclose_eager && q.allclose_fp64 : q.allclose && (details.vs_cpu?.allclose ?? true);
  const error = native ? q.max_abs_vs_fp64 : q.max_abs_error;
  const different = native ? q.differing_values_fp64 : q.differing_elements;
  return [agreed ? "满足声明容差" : "超出声明容差", reference + " 最大绝对误差 " + number(error),
    Number.isFinite(different) ? number(different) + " 个元素数值不同" : ""];
}

function rankImplementation(item, name, baseline) {
  if (baseline) return [name === "mcblas" ? "mcBLAS" : name === "eager" ? "PyTorch eager" : name];
  const details = item?.actual?.details || {};
  const strategy = item?.prediction?.policy?.["策略"];
  if (!strategy) return ["—"];
  const panel = Array.isArray(details.configuration);
  const native = panel || Boolean(details.native_tile);
  const title = native ? "MACA 原生" : "Triton";
  if (details.native_tile && !strategy.tile_sizes)
    return [title, details.native_tile.kernel + " · " + details.native_tile.threads + " 线程",
      details.native_tile.grid + " CTA · 每 lane " + details.native_tile.vector_elements + " 个元素"];
  const shape = native ? ((name.endsWith("_static") || details.native_tile || details.configuration.length >= 12) ? " · 编译期形状" : " · 运行时形状") : "";
  const axes = strategy.tile_sizes || [];
  const matrix = axes.filter(([axis]) => /^[MNK]/.test(axis));
  const tiles = (matrix.length ? matrix : axes).map(([, width]) => width).join(" × ");
  const info = [title + shape, tiles ? "分块 " + tiles + " · " + strategy.block_threads + " 线程" : ""];
  const mover = {bsm_direct: "BSM", ldg_sts: "LDG → 寄存器 → 共享内存"}[strategy.movement_engine];
  if (mover) info.push("模型 " + mover);
  if (panel && matrix.length) {
    info.push("原生模板 " + (["LDG → 寄存器 → 共享内存", "BSM", "LDG → MMA 寄存器"][Number(details.configuration[7])] || "未标记"));
    const placement = {register_retain: "累加线程寄存器", smem_tile: "CTA 共享内存", materialize_global: "全局内存中间量"};
    if (placement[details.placement]) info.push(placement[details.placement]);
  } else if (details.target_llvm_pmu_replay?.kernels?.[0]?.movement) {
    info.push("目标 LLVM · " + details.target_llvm_pmu_replay.kernels[0].movement);
  }
  return info;
}

function rankCell(parts) {
  const cell = element("td");
  parts.filter(Boolean).forEach((part, i) => cell.append(element("div", part, i ? "rank-detail" : "")));
  return cell;
}

function showRanking() {
  const group = (round.rank_results || []).find(r => sample.case_id.startsWith(r.case_id + "-"));
  get("ranking-panel").hidden = !group;
  if (!group) return;
  const medians = {...(group.candidate_medians_us || group.median_us)};
  if (Number.isFinite(group.eager_median_us)) medians.eager = group.eager_median_us;
  const eligible = group.within_tolerance || group.numerically_valid || [];
  const records = new Map(round.cases.map(item => [item.case_id, item]));
  const lines = Object.entries(medians).map(([name, actual]) => {
    const item = records.get(group.case_id + "-" + name);
    const details = item?.actual?.details || {};
    const baseline = !(name in (group.candidate_medians_us || {})) &&
      !eligible.includes(name) && !details.numerics && !details.vs_eager;
    return {name, actual, item, details, baseline};
  }).sort((a, b) => Number(a.baseline) - Number(b.baseline) || a.actual - b.actual);
  let scope = "相同输入下，按每次调用的设备核体累计时长中位数排序，核间空闲另见时间线。满足精度要求的候选参与排名，库基线单列。同场合格实现中的最短耗时给出了该条件下硬件最优耗时的一个实测上界。";
  if (group.old_selection?.compared_candidates > 1 && group.new_selection) {
    scope += " 旧版所选路径实测第 " + group.old_selection.rank + "，新版第 " + group.new_selection.rank + "。";
  }
  if (Number.isFinite(group.best_measured_us_including_eager))
    scope += " 含 eager 实测最短 " + time(group.best_measured_us_including_eager) + "（" +
      group.best_measured_implementations_including_eager.join("、") + "）。";
  get("ranking-scope").textContent = scope;
  const names = {selected: "新版所选", previous: "旧版所选", alternate_k_panel: "替代 K 分块",
    wave_rows: "每 wave 一行", alternate_output_tile: "替代输出分块", alternate_grid: "替代网格", same_tile_shared: "同分块共享内存",
    same_tile_register: "同分块寄存器", same_tile_materialized: "同分块全局物化", best_materialized: "最优全局物化", eager: "eager", mcblas: "mcBLAS"};
  get("ranking-rows").replaceChildren(...lines.map(({name, actual, item, details, baseline}) => {
    const row = element("tr");
    const path = element("td");
    const label = names[name.replace(/_static$/, "")] || name;
    if (item) {
      const link = element("a", label);
      link.href = "?" + new URLSearchParams({round: round.round_id, case: item.case_id});
      link.onclick = event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        get("case").value = item.case_id;
        showCase();
      };
      path.append(link);
      if (item.case_id === sample.case_id) row.setAttribute("aria-current", "true");
    } else {
      path.textContent = label;
    }
    const rank = eligible.includes(name) ? 1 + eligible.filter(n => medians[n] < actual).length : null;
    const pred = baseline ? null : item?.prediction;
    const body = [time(pred?.predicted_us)];
    if (!baseline && group.old_selection?.implementation === name &&
        Number.isFinite(group.old_selection.predicted_body_us) &&
        group.old_selection.predicted_body_us !== pred?.predicted_us) {
      body.push("旧版估计 " + time(group.old_selection.predicted_body_us));
    }
    row.append(element("td", baseline ? "基线" : rank ?? "—"), path,
      rankCell(rankImplementation(item, name, baseline)), rankCell(body),
      element("td", time(pred?.amortized_us)), element("td", time(actual)), rankCell(rankQuality(details)));
    return row;
  }));
}

function eventsWithLanes(events, source) {
  const lanes = new Map();
  // Preserve cross-stream offsets. Overlapping events in one lane need separate rows.
  for (const event of [...events].sort((a, b) => a.start_us - b.start_us)) {
    const lane = event.lane_name || (event.stream == null
      ? (source === "model" ? "预测序列" : "设备活动")
      : "Stream " + event.stream);
    if (!lanes.has(lane)) lanes.set(lane, []);
    const ends = lanes.get(lane);
    let level = ends.findIndex(end => end <= event.start_us);
    if (level === -1) level = ends.length;
    const end = event.start_us + event.duration_us;
    ends[level] = end;
    rows.push({ event, source, lane, level, end });
  }
}

function showCase() {
  sample = round.cases.find(item => item.case_id === get("case").value);
  const url = new URL(location.href);
  url.searchParams.set("round", get("round").value);
  url.searchParams.set("case", sample.case_id);
  history.replaceState(null, "", url);
  get("device").textContent = describe(round.device);
  get("op").textContent = sample.op;
  get("shape").textContent = [shapeLabel(sample.shapes), sample.dtype].filter(Boolean).join(" · ");

  const evidence = sample.strategy_evaluation;
  get("implementation-checks").hidden = !evidence;
  if (evidence) {
    get("implementation-scope").textContent = evidence.scope;
    const {chosen, familyTimes} = compareStrategy(sample);
    const family = get("implementation-families");
    family.hidden = familyTimes.size < 2 || !chosen?.family;
    if (!family.hidden) {
      const measurements = [...familyTimes].map(([name, duration]) => name + " " + time(duration));
      family.textContent = "本次所选家族为 " + chosen.family + "。各家族已测合格实现的最短中位数为 " +
        measurements.join("，") + "。";
    }
    get("implementation-rows").replaceChildren(...evidence.candidates.map(candidate => {
      const row = element("tr");
      const quality = precisionLabel(candidate, true);
      const predicted = candidate.predicted_us ?? (candidate.name === evidence.selected ? sample.prediction.predicted_us : null);
      row.append(...[candidate.name, number(predicted), number(candidate.median_us), quality].map(value => element("td", value)));
      return row;
    }));
  }
  const observations = sample.stage_model_comparison || [];
  const precision = sample.precision_evaluation || [];
  get("precision-evidence").hidden = precision.length === 0;
  get("precision-rows").replaceChildren(...precision.map(check => {
    const row = element("tr");
    for (const value of [check.input, check.implementation, check.outside, check.elements, check.max_abs]) {
      row.append(element("td", value == null ? "—" : String(value)));
    }
    return row;
  }));
  get("mechanism-evidence").hidden = observations.length === 0;
  get("mechanism-evidence-rows").replaceChildren(...observations.map(observation => {
    const row = element("tr");
    for (const key of ["metric", "model", "measured", "unit", "scope"]) {
      const value = observation[key];
      const label = observation[key + "_label"];
      const formatted = Number.isFinite(value) ? number(value) : describe(value);
      row.append(element("td", label ? label + " · " + formatted : formatted));
    }
    return row;
  }));
  get("case-contract-panel").hidden = !sample.source_review && !sample.kernel_spec;
  fields(get("case-contract-content"), sample.source_review || {});
  const specLink = get("case-spec-link");
  specLink.hidden = !sample.kernel_spec;
  if (sample.kernel_spec) specLink.href = "/?" + new URLSearchParams({spec_round: round.round_id, spec_case: sample.case_id});
  const actual = sample.actual;
  // The native library controls carry the selected strategy as context only.
  const prediction = sample.prediction.policy?.["对照"] && sample.case_id.endsWith("-mcblas") && round.rank_results
    ? {events: [], predicted_us: null, policy: {"计时口径": "mcBLAS 真机设备活动"}}
    : sample.prediction;
  const actualEvents = actual.events || [];
  const samples = actual.samples_us || [];
  get("actual-sum").textContent = time(actualEvents.length
    ? actualEvents.reduce((sum, event) => sum + event.duration_us, 0) : null);
  get("predicted").textContent = time(prediction.predicted_us);
  get("sample").textContent = time(median(samples));
  const peak = prediction.peak_compute_reference;
  get("peak-metric").hidden = !peak;
  if (peak) get("peak-compute").textContent = time(peak.time_us);
  const measurement = {...actual.details};
  if (round.histograms && measurement.histogram_ref) {
    measurement["本次分配行数（专家 ID → 行数）"] = round.histograms[measurement.histogram_ref];
  }
  if (round.contracts && measurement.contract_id) {
    measurement["本次 Dispatcher 输入、输出和写回约定"] = round.contracts[measurement.contract_id];
  }
  showRanking();
  const phases = sample.source_phase_comparison || [];
  get("source-phases").hidden = !phases.length;
  get("source-phase-rows").replaceChildren(...phases.map(phase => {
    const row = element("tr");
    const delta = Number.isFinite(phase.model_us) && Number.isFinite(phase.measured_us)
      ? phase.model_us - phase.measured_us : null;
    row.append(...[phase.phase, number(phase.measured_us), number(phase.previous_model_us),
      number(phase.model_us), number(delta), number(delta === null ? null : Math.abs(delta))]
      .map(value => element("td", value)));
    return row;
  }));
  delete measurement.ranking;
  const alignment = measurement.eager_stage_alignment || [];
  delete measurement.eager_stage_alignment;
  get("stage-panel").hidden = !alignment.length;
  get("stage-comparison").replaceChildren(...alignment.map(stage => {
    const row = element("tr");
    const cells = [stage.cpu_operator_stack.join(" → "), stage.stage, time(stage.actual_median_us),
                   time(stage.eager_reference_us), time(stage.actual_minus_eager_reference_us),
                   stage.grid.join(" × "), stage.block.join(" × "), number(stage.registers_per_thread)];
    row.title = stage.symbol;
    row.append(...cells.map(value => element("td", value)));
    return row;
  }));
  if (measurement.counters == null || Object.keys(measurement.counters).length === 0) {
    delete measurement.counters;
    measurement["硬件计数器"] = "本样本未提供硬件计数器读数。";
  }
  measurement["计时样本 (μs)"] = samples.length ? samples.map(number).join(", ") : "未提供";
  fields(get("measurement"), measurement);
  const policy = prediction.policy;
  const policyFields = policy && typeof policy === "object" ? {...policy} : { "策略": policy };
  fields(get("policy"), policyFields);
  get("analysis-box").hidden = !sample.analysis;
  get("analysis").textContent = describe(sample.analysis);
  const contract = sample.contract;
  get("contract-panel").hidden = !contract;
  if (contract) {
    const open = get("open-contract");
    open.hidden = !contract.code || !contract.inputs;
    open.href = "/evaluate-op?" + new URLSearchParams({round: round.round_id, case: sample.case_id});
    get("contract-code").textContent = contract.code || contract.schema || "";
    const descriptor = contract.inputs
      ? {"输入": contract.inputs, "输出": contract.outputs, "精度": contract.precision}
      : {"位置参数": contract.args, "关键字参数": contract.kwargs, "上下文张量": contract.context_inputs,
         "原位写入": contract.writes, "返回": contract.outputs};
    fields(get("contract-fields"), descriptor);
  }
  const revisions = sample.model_revisions || [];
  get("forecasts-panel").hidden = !revisions.length;
  get("forecasts").replaceChildren(...revisions.map(revision => {
    const row = element("tr");
    const error = Number.isFinite(revision.eager_error_pct) ? number(revision.eager_error_pct) + "%" : "—";
    const values = [revision.predicted_at, time(revision.eager_body_us), error, revision.candidate_dag,
                    time(revision.candidate_body_us), time(revision.candidate_amortized_us)];
    row.append(...values.map(value => element("td", value)));
    return row;
  }));

  rows = [];
  eventsWithLanes(actualEvents, "actual");
  eventsWithLanes(actual.comparison_events || [], "actual");
  // Device-clock intervals have their own local origin. They explain one
  // wave's progress and do not add to the Kineto device activity duration.
  eventsWithLanes(actual.wave_phases || [], "actual");
  eventsWithLanes(prediction.events || [], "model");
  extent = rows.reduce((maximum, row) => Math.max(maximum, row.end), 0);
  selected = null;
  get("viewport").scrollLeft = 0;
  get("zoom").value = "1";
  get("event-info").textContent = rows.length
    ? "选择时间线上的事件，或从下方事件表中选择，查看起点、终点、时长与数据来源。"
    : "本样本没有带时间戳的活动记录。";
  drawTimeline();
  drawTable();
}

function selectEvent(row) {
  selected = row;
  const event = row.event;
  const details = {
    "事件": event.name,
    "来源": sourceLabel[row.source] + " · " + row.lane,
    "区间": time(event.start_us) + " → " + time(row.end),
    "时长": time(event.duration_us),
    ...event.details
  };
  fields(get("event-info"), details);
  document.querySelectorAll(".bar").forEach(bar =>
    bar.setAttribute("aria-pressed", String(rows[Number(bar.dataset.row)] === row))
  );
}

function tickPositions(span, width) {
  if (!span) return [0];
  const rawStep = span / Math.max(1, width / 85);
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const step = [1, 2, 5, 10].find(n => n * magnitude >= rawStep) * magnitude;
  const positions = [0];
  for (let i = 1; i * step < span; i++) {
    if (width * (1 - i * step / span) >= 50) positions.push(i * step);
  }
  return positions;
}

function at(value) {
  return (extent > 0 ? 100 * value / extent : 0) + "%";
}

function barFor(row, index) {
  const event = row.event;
  const bar = element("button", undefined, "bar " + row.source);
  bar.append(element("span", event.name));
  bar.dataset.row = index;
  bar.style.left = at(event.start_us);
  bar.style.width = at(event.duration_us);
  bar.style.top = (5 + 27 * row.level) + "px";
  bar.title = [event.name, row.lane, time(event.start_us) + " → " + time(row.end),
    "时长 " + time(event.duration_us)].join("\n");
  bar.setAttribute("aria-label", bar.title);
  bar.setAttribute("aria-pressed", String(selected === row));
  bar.onclick = () => selectEvent(row);
  return bar;
}

function drawTimeline() {
  if (!sample) return;
  const timeline = get("timeline");
  const labelWidth = parseInt(getComputedStyle(timeline).getPropertyValue("--label-width"), 10);
  const width = (get("viewport").clientWidth - labelWidth) * Number(get("zoom").value);
  timeline.style.width = (labelWidth + width) + "px";
  const ticks = tickPositions(extent, width);
  const axis = element("div", undefined, "axis");
  const scale = element("div", undefined, "scale");
  for (const pos of ticks) {
    const tick = element("span", number(pos), "tick");
    tick.style.left = at(pos);
    scale.append(tick);
  }
  if (extent > 0) {
    const endTick = element("span", number(extent), "tick");
    endTick.style.right = "1px";
    scale.append(endTick);
  }
  axis.append(element("div", "相对时间 (μs)", "label"), scale);
  timeline.replaceChildren(axis);
  for (const source of ["actual", "model"]) {
    const groupRows = rows.filter(row => row.source === source);
    const group = element("div", undefined, "group " + source);
    const span = groupRows.length
      ? time(Math.max(...groupRows.map(row => row.end)) - groupRows[0].event.start_us) : "—";
    group.append(element("span", sourceLabel[source] + " · 事件跨度 " + span));
    timeline.append(group);
    if (!groupRows.length) {
      timeline.append(element("div", source === "actual" ? "本样本无真机活动时间戳。" : "本样本无预测阶段时间戳。", "empty-lane"));
    }
    for (const lane of new Set(groupRows.map(row => row.lane))) {
      const laneRows = groupRows.filter(row => row.lane === lane);
      const band = element("div", undefined, "lane");
      const track = element("div", undefined, "track");
      track.style.minHeight = (7 + 27 * (1 + Math.max(...laneRows.map(row => row.level)))) + "px";
      for (const pos of ticks) {
        const mark = element("span", undefined, "mark");
        mark.style.left = at(pos);
        track.append(mark);
      }
      for (const row of laneRows) track.append(barFor(row, rows.indexOf(row)));
      band.append(element("div", lane, "label"), track);
      timeline.append(band);
    }
  }
}

function drawTable() {
  get("event-count").textContent = "全部事件 (" + rows.length + ")";
  const body = get("events");
  body.replaceChildren();
  for (const row of rows) {
    const tr = element("tr");
    const button = element("button", row.event.name);
    button.onclick = () => selectEvent(row);
    const name = element("td");
    name.append(button);
    tr.append(element("td", sourceLabel[row.source] + " · " + row.lane), name,
      ...[row.event.start_us, row.end, row.event.duration_us].map(value => element("td", number(value))));
    body.append(tr);
  }
}

function showError(error) {
  get("status").textContent = "读取轮次失败：" + error.message;
}

get("round").onchange = () => loadRound().catch(showError);
get("case").onchange = showCase;
get("zoom").onchange = drawTimeline;
new ResizeObserver(drawTimeline).observe(get("viewport"));
loadRounds().catch(showError);
