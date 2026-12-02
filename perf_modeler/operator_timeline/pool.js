"use strict";

const get = id => document.getElementById(id);
const time = value => Number.isFinite(value) ? value.toFixed(3) : "—";
const signedTime = value => Number.isFinite(value) ? (value >= 0 ? "+" : "") + value.toFixed(3) : "—";
const ratio = value => Number.isFinite(value) ? value.toFixed(2) + "×" : "—";
const percent = value => Number.isFinite(value) ? value.toFixed(1) + "%" : "—";
const CAT_SHORT = {
  cat1_strategy_match: "类别1 · 策略一致≤15%",
  cat2_faster_verified: "类别2 · 写核C<N",
  cat3_closed_time_match: "类别3 · 闭源≤15%",
  cat4_non_strategy_limit: "类别4 · 非策略未超",
  cat5a_wrong_prediction: "类别5A · 失败",
  cat5b_unmodeled: "类别5B · 未建模",
  excluded_host_dma: "范围外 · PCIe搬运",
};
const ACC_FIVE = new Set(["cat1_strategy_match", "cat2_faster_verified", "cat3_closed_time_match", "cat4_non_strategy_limit"]);
const pageSize = 75;
let contracts = [];
let page = 0;
let poolRound = new URLSearchParams(location.search).get("pool");

function append(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text ?? "";
  parent.append(node);
  return node;
}

function addLink(parent, text, url) {
  const link = append(parent, "a", text);
  link.href = url;
  return link;
}

async function fetchJson(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function contractStatus(contract) {
  if (contract.current_us == null) return "unknown";
  return contract.ape_pct <= 15 ? "pass" : "miss";
}

function drawContracts() {
  const query = get("find").value.trim().toLowerCase();
  const filter = get("filter").value;
  const rows = contracts.filter(contract => {
    const searchText = [contract.op, contract.id, contract.shape, contract.inference_axes].join(" ").toLowerCase();
    const status = contractStatus(contract);
    const previous = contract.preceding_us;
    const wasHit = Number.isFinite(previous) && contract.native_us > 0 &&
      Math.abs(previous - contract.native_us) / contract.native_us * 100 <= 15;
    const matches = filter === "entered" ? !wasHit && status === "pass"
      : filter === "exited" ? wasHit && status !== "pass"
      : filter === "acc_five" ? ACC_FIVE.has(contract.category)
      : filter === "pending_faster" ? contract.pending_faster_verify === true
      : filter === "excluded_host_dma" ? contract.category === "excluded_host_dma"
      : filter.startsWith("cat") ? contract.category === filter
      : !filter || status === filter;
    return searchText.includes(query) && matches;
  });

  const pages = get("pages");
  pages.replaceChildren();
  const pageCount = Math.ceil(rows.length / pageSize);
  const currentPage = pageCount ? page + 1 : 0;
  append(pages, "span", `共 ${rows.length} 项 · 第 ${currentPage} / ${pageCount} 页　`);
  for (const [caption, change] of [["上一页", -1], ["下一页", 1]]) {
    const nextPage = page + change;
    const button = append(pages, "button", caption);
    button.disabled = nextPage < 0 || nextPage >= pageCount;
    button.onclick = () => {
      page = nextPage;
      drawContracts();
    };
  }

  const body = get("rows");
  body.replaceChildren();
  for (const contract of rows.slice(page * pageSize, (page + 1) * pageSize)) {
    const row = body.insertRow();
    const button = append(row.insertCell(), "button", contract.op + " · " + (contract.inference_axes || contract.shape));
    button.onclick = () => showContract(contract);
    const catBase = CAT_SHORT[contract.category] || "—";
    const catLabel = contract.pending_faster_verify ? "类别5A · 待写核(P<N)" : catBase;
    const values = [
      catLabel, contract.calls, time(contract.old_us), time(contract.preceding_us), time(contract.current_us),
      time(contract.verified_c_us), time(contract.native_us), signedTime(contract.diff_p_c_us), ratio(contract.speedup_n_over_c),
      time(contract.abs_us), percent(contract.ape_pct), contract.precision, contract.rank,
    ];
    for (const value of values) row.insertCell().textContent = value ?? "—";
  }
}

async function showContract(contract) {
  const sections = get("sections");
  get("title").textContent = contract.op + " · " + (contract.inference_axes || contract.shape);
  sections.replaceChildren();
  get("detail").showModal();

  const native = addLink(sections, "原生契约与 profiling 记录",
    "/api/vllm-audit/contract?" + new URLSearchParams({id: contract.id}));
  native.target = "_blank";
  if (contract.native_trace) {
    append(sections, "span", " · ");
    addLink(sections, "原始计时与轨迹", contract.native_trace).target = "_blank";
  }
  const evidence = contract.reference_details;
  if (evidence) {
    const targets = evidence.replays || [evidence];
    for (const replay of targets.filter(item => item.round && item.case_id)) {
      append(sections, "span", " · ");
      const params = new URLSearchParams({round: replay.round, case: replay.case_id});
      addLink(sections, "查看独立重放 " + replay.case_id.slice(0,16), "/operator-timeline?" + params);
    }
  }

  try {
    const program = await fetchJson("/api/vllm-pool/program?" + new URLSearchParams({id: contract.program, pool: poolRound}));
    if (!sections.contains(native)) return;
    const report = program.report;
    const assessments = {
      search: report?.search,
      arithmetic_candidates: report?.matrix_arithmetic_candidates,
      numerical: report?.numerical_admission,
      conditional: report?.routed_experts,
      reason: report?.reason,
    };
    const groups = [
      ["契约与比较口径", contract],
      ["本次入参", program.input],
      ["KernelSpec 计算图", report?.kernel_spec],
      ["所选策略与阶段成本", report?.selected],
      ["搜索与误差证明", assessments],
      ["原生轨迹的设备活动", contract.native_activities],
    ];
    if (contract.reference_details) groups.unshift(["独立重放的输入、实作与计数器", contract.reference_details]);
    for (const [label, value] of groups) {
      const section = append(sections, "details");
      append(section, "summary", label);
      append(section, "pre", JSON.stringify(value ?? null, null, 2));
    }
  } catch (error) {
    if (sections.contains(native)) append(sections, "p", error.message);
  }
}

async function loadSummary() {
  const data = await fetchJson("/api/vllm-pool/summary" + (poolRound ? "?" + new URLSearchParams({pool: poolRound}) : ""));
  const summary = data.summary;
  poolRound = summary.round_number || poolRound || 98971;
  contracts = data.rows;
  get("status").textContent = [
    `${summary.total} 个有 GPU 设备耗时的契约`, `${summary.calls.toLocaleString()} 次调用`,
    `${summary.priced} 个点预测`, `${summary.total - summary.priced} 个条件预测或未建模`,
  ].join(" · ");
  for (const note of summary.notes) append(get("headline"), "p", note);
  const comparison = summary.comparison?.native;
  for (const option of get("filter").options) {
    if (["entered", "exited"].includes(option.value)) option.hidden = !comparison;
  }
  if (comparison) {
    get("changes").hidden = false;
    const overall = comparison.overall;
    append(get("headline"), "p", `同一原生参照下，第 ${summary.preceding_round} → ${poolRound} 轮达标 ${overall.previous} → ${overall.current} 项，进入 ${overall.entered} 项，退出 ${overall.exited} 项。`);
    const historical = summary.comparison.fixed?.overall;
    if (historical) {
      append(get("headline"), "p", `沿用各契约的历史参照（原生 N 或旧实作 C），同两轮命中 ${historical.previous} → ${historical.current} 项，进入 ${historical.entered} 项，退出 ${historical.exited} 项。`);
    }
    const groups = Object.entries(comparison.operators).sort((a,b) => b[1].total - a[1].total);
    for (const [op, values] of groups) {
      const row = get("changedOps").insertRow();
      const button = append(row.insertCell(), "button", op);
      button.onclick = () => { get("find").value = op; get("filter").value = ""; changeFilter(); get("find").focus(); };
      for (const value of [values.total, values.previous, values.current, values.entered, values.exited, time(values.median_abs_us)]) {
        row.insertCell().textContent = value;
      }
    }
  }
  const fiveCat = summary.five_categories;
  if (fiveCat) {
    get("fiveCatSection").hidden = false;
    const exNote = fiveCat.excluded_host_dma_contracts
      ? `（已排除 ${fiveCat.excluded_host_dma_contracts} 项 / ${fiveCat.excluded_host_dma_calls.toLocaleString()} 次 PCIe HtoD/DtoH/HtoA 搬运，原始总计 ${fiveCat.raw_total_contracts} 项）`
      : "";
    get("fiveCatHeadline").textContent =
      `预测成立（类别 1+2+3+4）：${fiveCat.accurate_contracts} / ${fiveCat.total_contracts}（${fiveCat.accurate_pct.toFixed(2)}%），覆盖调用 ${fiveCat.accurate_calls.toLocaleString()} / ${fiveCat.total_calls.toLocaleString()}（${fiveCat.accurate_calls_pct.toFixed(2)}%）。类别 2 统一判定为 P<N 且精度通过校验核 C<N。${exNote}`;
    const fcBody = get("fiveCategories");
    fcBody.replaceChildren();
    for (const cat of [...fiveCat.categories, ...(fiveCat.excluded_categories || [])]) {
      const row = fcBody.insertRow();
      const label = cat.key === "excluded_host_dma" ? cat.code : `${cat.code}（${cat.is_accurate ? "成立" : "失败"}）`;
      const btn = append(row.insertCell(), "button", label);
      btn.onclick = () => { get("filter").value = cat.key; changeFilter(); get("rows").scrollIntoView({behavior: "smooth"}); };
      let stdText = cat.short;
      if (cat.pending_faster_contracts) {
        stdText += `；其中 ${cat.pending_faster_contracts} 项（${cat.pending_faster_calls.toLocaleString()} 次调用）预测 P<N 待写核验证`;
      }
      for (const value of [
        stdText, cat.contracts, cat.pct.toFixed(2) + "%",
        cat.calls.toLocaleString(), cat.calls_pct.toFixed(2) + "%",
        time(cat.median_abs_us), percent(cat.median_ape_pct),
      ]) {
        row.insertCell().textContent = value;
      }
    }
  }
  const body = get("families");
  for (const family of summary.families) {
    const row = body.insertRow();
    for (const value of [family.label, family.total, family.priced, family.pass,
                         family.accurate_five_cat ?? "—", family.cat2_count ?? "—", family.pending_faster_count ?? "—",
                         percent(family.median_ape), time(family.median_abs)]) {
      row.insertCell().textContent = value;
    }
  }
  drawContracts();
}

const routedFirstContracts = new Set([
  "align-t37-e12-r2", "projection-t37-e12-r2", "align-t83-e16-r4", "projection-t83-e16-r4",
]);
const isNewShape = sample => sample.new_shape === true;
const verificationRounds = [
  ["gemm-issue-cadence-98962", isNewShape],
  ["paged-simt-issue-98963", isNewShape],
  ["routed-experts-98964", sample => routedFirstContracts.has(sample.case_id)],
  ["host-dma-98965", () => true],
  ["dot-proof-98966", isNewShape],
  ["routed-grid-98969", () => true],
  ["kv-slot-service-98973", isNewShape],
  ["gemm-shared-fma-98974", isNewShape],
  ["lookup-products-98976", isNewShape],
  ["paged-token-ownership-98978", isNewShape],
  ["paged-output-store-98979", sample => isNewShape(sample) && sample.strategy_evaluation],
];

function matchesGeometry(candidate) {
  return candidate.geometry_matches !== false && candidate.grid_matches !== false;
}

function precisionLabel(candidate) {
  if (candidate?.correct === true) return "满足容差";
  if (candidate?.correct === false) return "超差";
  return "待验证";
}

function samePrecisionRank(check, selected) {
  if (check?.implemented_as_selected === false || (selected && !matchesGeometry(selected))) {
    return "实作与所选策略未对齐";
  }
  if (!selected || check.implemented_as_selected !== true) return "缺少策略对应证据";
  if (selected.correct === false) return "所选实作超差";
  if (selected.correct !== true || !Number.isFinite(selected.median_us)) return "缺同精度实测";

  // The 98963 ledger has already collapsed identical LLVM programs and excluded
  // runs given intermediate tensors. Raw timing lanes would count repeat samples twice.
  const candidates = check.candidates.filter(candidate =>
    candidate.correct === true && matchesGeometry(candidate) && Number.isFinite(candidate.median_us));
  if (check.ranking_comparable === false || candidates.length < 2) return "缺同精度对照";
  const rank = 1 + candidates.filter(candidate => candidate.median_us < selected.median_us).length;
  const tied = candidates.some(candidate => candidate !== selected && candidate.median_us === selected.median_us);
  return (tied ? "并列 " : "") + rank + " / " + candidates.length;
}

function addVerificationSample(body, round, sample) {
  const check = sample.strategy_evaluation;
  const selected = check?.candidates.find(candidate => candidate.name === check.selected);
  const aligned = selected && check.implemented_as_selected === true && matchesGeometry(selected);
  const predicted = sample.prediction?.predicted_us;
  const measured = aligned ? selected.median_us : null;
  const absolute = Number.isFinite(predicted) && Number.isFinite(measured) ? Math.abs(predicted - measured) : null;
  const relative = absolute !== null && measured > 0 ? 100 * absolute / measured : null;

  const row = body.insertRow();
  const url = "/operator-timeline?" + new URLSearchParams({round, case: sample.case_id});
  addLink(row.insertCell(), sample.case_id, url);
  for (const value of [precisionLabel(selected), samePrecisionRank(check, selected), time(predicted),
                       time(measured), time(absolute), percent(relative)]) {
    row.insertCell().textContent = value;
  }
}

async function loadVerification() {
  const body = get("verifiedRows");
  const results = await Promise.allSettled(verificationRounds.map(([round]) =>
    fetchJson("/api/operator-rounds?" + new URLSearchParams({round}))));
  results.forEach((result, i) => {
    const [round, include] = verificationRounds[i];
    if (result.status === "rejected") {
      const cell = body.insertRow().insertCell();
      cell.colSpan = 7;
      cell.textContent = round + " · " + result.reason.message;
      return;
    }
    for (const sample of result.value.cases.filter(include)) addVerificationSample(body, round, sample);
  });
}

function changeFilter() {
  page = 0;
  drawContracts();
}

get("find").oninput = changeFilter;
get("filter").onchange = changeFilter;
get("close").onclick = () => get("detail").close();
get("verification").addEventListener("toggle", function () {
  if (!this.open || this.dataset.loaded) return;
  this.dataset.loaded = "1";
  loadVerification();
});
loadSummary().catch(error => { get("status").textContent = error.message; });
