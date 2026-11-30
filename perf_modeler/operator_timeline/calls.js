"use strict";
const el = id => document.getElementById(id);
const node = (tag, text) => Object.assign(document.createElement(tag), {textContent: text ?? ""});
const fmt = value => value == null ? "—" : Number(value).toLocaleString("zh-CN", {maximumFractionDigits: 3});
const json = value => JSON.stringify(value, null, 2);
const api = params => "/api/operator-calls?" + new URLSearchParams(params);
const coords = () => ({window: el("window").value, rank: el("rank").value, level: el("level").value});
let summary, offset = 0, request = 0, detailRequest = 0, selected = null;
const pageSize = 80;

async function get(params) {
  const response = await fetch(api(params));
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function options(id, items) {
  const select = el(id);
  select.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
}
function table(parent, headings, lines) {
  const scroll = node("div"); scroll.className = "table-scroll";
  const result = node("table"), head = result.createTHead().insertRow(), body = result.createTBody();
  headings.forEach(h => head.append(node("th", h)));
  lines.forEach(values => {
    const row = body.insertRow();
    values.forEach(value => row.insertCell().textContent = value == null ? "—" : String(value));
  });
  scroll.append(result); parent.append(scroll);
}
function section(parent, label, value, open = false) {
  const container = node("details"); container.open = open;
  container.append(node("summary", label), node("pre", value == null ? "本次采集未提供" :
    typeof value === "string" ? value : json(value)));
  parent.append(container);
}
function ranks() {
  const previous = el("rank").value;
  const available = summary.windows.filter(w => w.window === el("window").value).map(w => String(w.rank));
  options("rank", available.map(rank => [rank, rank]));
  if (available.includes(previous)) el("rank").value = previous;
}
function requests() {
  const cur = coords();
  const capture = summary.windows.find(w => w.window === cur.window && w.rank == cur.rank);
  const items = [["", cur.window === "b1" ? "整个采样窗口" : "并发批次"]];
  if (cur.window === "b1") {
    capture.requests.forEach(r => items.push([String(r.id), "请求 " + r.id]));
  }
  options("request", items);
}
function issue(error) { el("status").textContent = String(error.message || error); }
function reset() {
  offset = 0; selected = null; ++detailRequest; el("detail").hidden = true;
  reload().catch(issue);
}
function showCounts() {
  const cur = coords(), capture = summary.windows.find(w => w.window === cur.window && w.rank == cur.rank);
  const local = el("population").value === "local";
  const state = (local ? capture.counts : summary.counts)[cur.level];
  const counts = state.categories, total = state.total;
  el("denominator").textContent = (local ? "当前窗口和 rank" : "全部窗口和 rank") + "，共 " + fmt(total) + " 条，每次调用单独计数。";
  const errors = state.refuted_errors;
  el("errors").textContent = "有配对耗时 " + fmt(state.paired_times) + " 条。已反证 " + fmt(errors.count) +
    " 条，单次绝对差中位数 " + fmt(errors.median_abs_us) + " µs，最大 " + fmt(errors.max_abs_us) + " µs。";
  el("method").textContent = [summary.accounting, summary.classification, summary.input_scope].join(" ");
  el("captures").textContent = capture.request_scope + "\n" + capture.requests.map(r =>
    "请求 " + r.id + " · 输入 " + r.prompt_tokens + " token · 输出 " + r.completion_tokens + " token").join("\n");
  el("counts").replaceChildren();
  for (const [key, label] of Object.entries(summary.categories)) {
    const count = counts[key].count, span = node("span");
    span.append(node("strong", fmt(count) + " / " + (total ? (count * 100 / total).toFixed(1) : "0") + "%"), label);
    el("counts").append(span);
  }
}
async function reload() {
  const revision = ++request;
  showCounts();
  const params = {...coords(), view: "page", offset, limit: pageSize};
  if (el("request").value) params.request_id = el("request").value;
  if (el("category").value) params.category = el("category").value;
  if (el("query").value.trim()) params.query = el("query").value.trim();
  const data = await get(params);
  if (revision !== request) return;
  el("rows").replaceChildren(); el("status").textContent = data.total ? "" : "当前筛选没有记录。";
  for (const x of data.rows) {
    const tr = el("rows").insertRow(), button = node("button", "#" + x.ordinal);
    tr.dataset.ordinal = x.ordinal;
    tr.classList.toggle("selected", x.ordinal === selected);
    button.onclick = () => showDetail(x.ordinal).catch(issue);
    tr.insertCell().append(button);
    for (const value of [x.step ?? "—", x.name, fmt(x.predicted_us), fmt(x.native_us),
                         fmt(x.candidate_us), fmt(x.delta_us), summary.categories[x.category]]) {
      tr.insertCell().textContent = value;
    }
  }
  el("range").textContent = data.total ? (offset + 1) + "–" + (offset + data.rows.length) + " / " + fmt(data.total) : "0";
  el("prev").disabled = offset === 0; el("next").disabled = offset + data.rows.length >= data.total;
}

function timeline(parent, item, level) {
  const native = level === "device" ? [item] : (item.devices || []);
  const lanes = new Map();
  function add(lane, event) {
    if (!lanes.has(lane)) lanes.set(lane, []);
    lanes.get(lane).push(event);
  }
  const origin = Math.min(...native.map(event => event.start_us));
  for (const event of native) {
    add("原生 · 流 " + (event.stream ?? "未知"), {name: event.name, start: event.start_us - origin,
      duration: event.native_us, ordinal: event.ordinal});
  }
  if (item.predicted_us > 0) {
    const stages = item.selected?.stages || [];
    const durations = stages.map(stage => stage.stage_total_us - stage.launch_sync_us);
    const total = durations.reduce((a,b) => a + b, 0);
    if (durations.length && durations.every(v => v >= 0) &&
        Math.abs(total - item.predicted_us) <= 0.001 * durations.length) {
      let elapsed = 0;
      stages.forEach((stage, i) => {
        add("预测 · 核体", {name: stage.stage_name || stage.stage_id, start: elapsed, duration: durations[i]});
        elapsed += durations[i];
      });
    } else {
      add("预测 · 核体", {name: item.selected?.dag || item.name, start: 0, duration: item.predicted_us});
    }
  }
  if (!lanes.size) return;
  const end = Math.max(...[...lanes.values()].flat().map(e => e.start + e.duration));
  if (!(end > 0)) return;
  parent.append(node("h3","设备时间线"));
  const group = node("div"), readout = node("p", "各行从其首条活动开始，共用 0–" + fmt(end) + " µs 刻度。");
  for (const [label, events] of lanes) {
    const row = node("div"), track = node("div");
    row.className = "call-lane"; track.className = "call-track"; row.append(node("span",label),track);
    for (const event of events) {
      const btn = node("button");
      const hint = event.name + " · 起点 " + fmt(event.start) + " µs · 时长 " + fmt(event.duration) + " µs";
      btn.title = hint; btn.setAttribute("aria-label", hint);
      btn.className = label.startsWith("预测") ? "model-bar" : "device-bar";
      btn.style.left = (100 * event.start / end) + "%";
      btn.style.width = (100 * event.duration / end) + "%";
      btn.onclick = () => {readout.textContent = hint;}; track.append(btn);
    }
    group.append(row);
  }
  parent.append(group,readout);
}
async function showDetail(ordinal, scroll = true) {
  const revision = ++detailRequest, params = {...coords(), view: "detail", ordinal};
  const x = await get(params);
  if (revision !== detailRequest) return;
  const url = new URL(location.href);
  url.search = new URLSearchParams({...coords(), ordinal: x.ordinal});
  history.replaceState(null, "", url);
  selected = x.ordinal; el("ordinal").value = x.ordinal; el("status").textContent = "";
  document.querySelectorAll("#rows tr").forEach(tr => tr.classList.toggle("selected", Number(tr.dataset.ordinal) === x.ordinal));
  const host = el("detail"); host.hidden = false; host.replaceChildren();
  host.append(node("h2", "#" + x.ordinal + " · " + x.name),
              node("p", [summary.categories[x.category], x.time_status, x.source].filter(Boolean).join(" · ")));
  table(host, ["预测核体 µs", "原生独占 µs", "实作 µs", "预测 − 原生 µs", "绝对差 µs"],
    [[fmt(x.predicted_us), fmt(x.native_us), fmt(x.candidate_us), fmt(x.delta_us), fmt(x.delta_us == null ? null : Math.abs(x.delta_us))]]);
  timeline(host, x, params.level);
  const contract = x.contract, spec = x.kernel_spec, policy = x.selected;
  host.append(node("h3","输入、输出与精度"));
  if (contract) {
    host.append(node("pre", contract.code));
    section(host,"送入工具的完整契约", contract, true);
  }
  section(host,"采集的张量形状、步长和别名", x.raw_contract, !contract);
  host.append(node("h3","计算图与策略定价"));
  const dag = spec?.candidate_dags?.find(d => d.dag_id === policy?.dag);
  if (dag?.stages) {
    table(host, ["逻辑阶段", "数据与运算"], dag.stages.map(s => [s.stage_id ?? s.name, json(s.primitives ?? s.operations ?? s)]));
    section(host, "阶段依赖与中间张量", {edges: dag.edges, dependencies: policy?.input_dependencies}, true);
  }
  if (x.provenance?.kernel_spec) host.append(node("p", x.provenance.kernel_spec));
  section(host, "完整 KernelSpec", spec);
  section(host, "搜索结果与所选策略", policy?.strategy ?? policy, Boolean(policy));
  if (policy?.stages?.length) {
    table(host, ["阶段", "CTA", "HBM B", "L2 B", "Shared B", "访存 µs", "计算 µs", "同步 µs", "阶段合成 µs"],
      policy.stages.map(s => [s.stage_id, s.grid_blocks, s.hbm_bytes, s.l2_bytes, s.smem_bytes,
                              s.mem_net_us, s.comp_net_us, s.launch_sync_us, s.stage_total_us].map((v,i) => i ? fmt(v) : v)));
  }
  section(host,"逐阶段完整定价、占用率与启动方案", policy);
  section(host,"搜索空间与其他候选", x.search);
  section(host,"计时来源、判定与实作证据", {measurement: x.measurement, verification: x.verification, provenance: x.provenance}, true);
  for (const [title, rows, level] of [["子调用", x.children, params.level], ["关联设备事件", x.devices, "device"]]) {
    if (!rows?.length) continue;
    const group = node("div"); group.className = "detail-links";
    for (const child of rows) {
      const btn = node("button", "#" + child.ordinal + " " + child.name);
      btn.onclick = () => jump(level, child.ordinal); group.append(btn);
    }
    host.append(node("h3",title), group);
  }
  const link = node("a","打开本次调用的完整 JSON"); link.href = api(params); host.append(link);
  if (scroll) host.scrollIntoView({block:"start"});
}
async function jump(level, ordinal) {
  if (ordinal === "" || !Number.isInteger(Number(ordinal))) return;
  el("level").value = level; el("query").value = ""; el("category").value = ""; el("request").value = "";
  const data = await get({...coords(), view:"page", offset:0, limit:1});
  if (!data.rows.length) return;
  offset = Math.max(0, Math.floor((Number(ordinal) - data.rows[0].ordinal) / pageSize) * pageSize);
  await reload(); await showDetail(Number(ordinal));
}
async function init() {
  summary = await get({view:"summary"});
  el("scope").textContent = typeof summary.scope === "string" ? summary.scope : Object.values(summary.scope || {}).flat().join(" · ");
  const windows = [...new Set(summary.windows.map(w => w.window))];
  const link = new URLSearchParams(location.search);
  options("window", windows.map(w => [w, w.toUpperCase()]));
  if (windows.includes(link.get("window"))) el("window").value = link.get("window");
  ranks();
  if ([...el("rank").options].some(o => o.value === link.get("rank"))) el("rank").value = link.get("rank");
  options("level", Object.entries(summary.levels)); options("category", [["","全部判定"], ...Object.entries(summary.categories)]);
  if (summary.levels[link.get("level")]) el("level").value = link.get("level");
  requests();
  el("window").onchange = () => {ranks(); requests(); reset();};
  el("rank").onchange = () => {requests(); reset();};
  el("population").onchange = showCounts;
  ["request","level","category"].forEach(k => el(k).onchange = reset);
  let timer; el("query").oninput = () => {clearTimeout(timer); timer = setTimeout(reset, 180);};
  el("prev").onclick = () => {offset -= pageSize; reload().catch(issue);};
  el("next").onclick = () => {offset += pageSize; reload().catch(issue);};
  el("jump").onclick = () => jump(el("level").value, el("ordinal").value).catch(issue);
  el("ordinal").onkeydown = e => {if (e.key === "Enter") el("jump").click();};
  if (link.has("ordinal")) await jump(el("level").value, link.get("ordinal"));
  else await reload();
}
init().catch(issue);
