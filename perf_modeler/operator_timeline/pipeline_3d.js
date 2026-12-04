"use strict";

/**
 * Three-Dimension Operator Pipeline Profiler (TorchProfiler-style View)
 * Compares side-by-side on a unified microsecond axis:
 *   Dimension 1: perf_modeler white-box strategy & concurrent hardware sub-unit pipeline
 *   Dimension 2: Existing PyTorch / Native / torch.compile / vLLM Kineto kernel streams
 *   Dimension 3: Handwritten strategy-faithful MACA / Triton kernel Kineto stream
 */

const dom = (id) => document.getElementById(id);
const fmtNum = (v, digits = 3) => (Number.isFinite(v) ? Number(v).toFixed(digits) : "—");
const fmtUs = (v) => (Number.isFinite(v) ? `${Number(v).toFixed(3)} µs` : "—");
const fmtBytes = (b) => {
  if (!Number.isFinite(b)) return "—";
  if (b >= 1048576) return `${(b / 1048576).toFixed(2)} MiB (${Math.round(b).toLocaleString()} B)`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KiB (${Math.round(b).toLocaleString()} B)`;
  return `${Math.round(b)} B`;
};

const state = {
  suites: [],
  activeSuiteIdx: 0,
  filteredRows: [],
  activeCaseId: null,
  scaleMode: "focus", // "focus" | "global"
  zoom: 1,
  selectedEventKey: null,
  liveOverrides: {}, // key: `${suiteId}::${caseId}` -> updated dim1_predictor + prev_predicted_us
};

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function shortKernelName(rawName) {
  if (!rawName) return "kernel";
  const s = String(rawName);
  if (s.includes("unrolled_elementwise_kernel_copy_cast") || s.includes("direct_copy_kernel_cuda")) {
    if (s.includes("BFloat16") && s.includes("float")) return "ATen CopyCast<bf16↔fp32>";
    return "ATen CopyCast";
  }
  if (s.includes("GeluCUDAKernelImpl")) return "ATen GeluKernel";
  if (s.includes("MulFunctor")) return "ATen MulKernel";
  if (s.includes("AddFunctor") || s.includes("CUDAFunctor_add")) return "ATen AddKernel";
  if (s.includes("SoftMaxForward")) {
    const m = s.match(/SoftMaxForward[a-zA-Z0-9_]*<[^>]+>/);
    return m ? m[0] : "ATen SoftMaxForward";
  }
  if (s.includes("layer_norm_kernel") || s.includes(" rms_norm") || s.includes("rms_norm_kernel")) {
    const m = s.match(/[a-zA-Z0-9_]*norm_kernel[a-zA-Z0-9_]*<[^>]+>/i);
    return m ? m[0] : "ATen NormKernel";
  }
  if (s.includes("ReduceKernel")) return "ATen ReduceKernel";
  if (s.includes("vectorized_gather_kernel")) return "ATen VectorizedGather";
  if (s.includes("index_elementwise_kernel")) return "ATen IndexGather";
  if (s.includes("gatherTopK_opt")) return "ATen gatherTopK_opt";
  if (s.includes("bitonicSortKVInPlace")) return "ATen bitonicSortKV";
  if (s.includes("sgemvn_kernel")) return "mcBLAS sgemvn_kernel";
  if (s.startsWith("mcblas__Mck_")) return s.replace("mcblas__Mck_", "mcBLAS ");
  if (s.includes("mcclKernel_")) {
    const m = s.match(/mcclKernel_[A-Za-z0-9_]+/);
    return m ? m[0] : "MCCL Collective";
  }
  if (s.startsWith("triton_")) return s;
  // Strip return type & args for custom C++/mcBLAS kernels
  const noRet = s.replace(/^(void|int|float)\s+/, "");
  const parenIdx = noRet.indexOf("(");
  const head = parenIdx > 0 ? noRet.slice(0, parenIdx) : noRet;
  return head.length > 54 ? head.slice(0, 51) + "..." : head;
}

function classifyKernelCategory(rawName, implKey, precisionOk) {
  if (precisionOk === false) return "cat-eager prec-fail";
  if (implKey === "dim3") return "cat-strategy";
  const s = String(rawName || "");
  if (s.startsWith("triton_") || implKey === "torch_compile" || implKey === "torch_compile_inductor") return "cat-triton";
  if (s.includes("copy_cast") || s.includes("direct_copy") || s.includes("CatArray")) return "cat-cast";
  if (implKey === "pytorch_eager") return "cat-eager";
  return "cat-native";
}

function getActiveSuite() {
  return state.suites[state.activeSuiteIdx] || null;
}

function getEffectiveDim1(suiteId, row) {
  const key = `${suiteId}::${row.case_id}`;
  return state.liveOverrides[key] || row.dim1_predictor;
}

function extractDim2Impls(row) {
  const d2 = row.dim2_existing_pytorch || {};
  const impls = d2.implementations || {};
  const known = ["pytorch_eager", "pytorch_native_opt", "vllm_custom", "torch_compile", "torch_compile_inductor"];
  const orderedKeys = [
    ...known.filter((k) => k in impls && !impls[k]?.unavailable),
    ...Object.keys(impls).filter((k) => !known.includes(k) && !impls[k]?.unavailable),
  ];
  return orderedKeys.map((key) => {
    const raw = impls[key] || {};
    return {
      key,
      label: implDisplayLabel(key),
      ...raw,
      achieved_hbm_bw_gbs: raw.achieved_hbm_bw_gbs ?? raw.effective_io_bw_gbs,
    };
  });
}

function implDisplayLabel(key) {
  const map = {
    pytorch_eager: "PyTorch Eager (默认逐算子派发)",
    pytorch_native_opt: "原生最优 API (ATen / mcBLAS / SDPA)",
    vllm_custom: "vLLM 定制算子实现",
    torch_compile: "torch.compile (Inductor / Triton)",
    torch_compile_inductor: "torch.compile (Inductor / Triton)",
  };
  return map[key] || key;
}

function extractDim3(row) {
  const raw = row.dim3_strategy_maca || row.dim3_strategy_impl || {};
  return {
    ...raw,
    achieved_hbm_bw_gbs: raw.achieved_hbm_bw_gbs ?? raw.effective_io_bw_gbs,
  };
}

function bestValidDim2(impls) {
  const valid = impls.filter((im) => im.precision_ok !== false && Number.isFinite(im.median_us) && im.median_us > 0);
  if (!valid.length) return null;
  return valid.reduce((a, b) => (a.median_us <= b.median_us ? a : b));
}

function evaluateVerdict(dim1, impls, dim3) {
  const predUs = Number(dim1?.predicted_us);
  const handUs = Number(dim3?.median_us);
  const precOk = dim3?.precision_ok !== false;
  const best2 = bestValidDim2(impls);
  const best2Us = best2 ? Number(best2.median_us) : Infinity;
  const ape = Number.isFinite(predUs) && Number.isFinite(handUs) && handUs > 0
    ? Math.abs(predUs - handUs) / handUs * 100
    : null;

  if (!precOk) {
    return { tag: "手写核精度未过", cls: "badge-err", tone: "warn", ape, best2 };
  }
  if (Number.isFinite(handUs) && handUs < best2Us * 0.96 && ape !== null && ape <= 15.0) {
    const gain = (best2Us / handUs).toFixed(2);
    return { tag: `策略超越最优框架 ${gain}× (APE ${ape.toFixed(1)}%)`, cls: "badge-ok", tone: "win", ape, best2 };
  }
  if (ape !== null && ape <= 15.0) {
    return { tag: `预测与真机极值吻合 (APE ${ape.toFixed(1)}%)`, cls: "badge-ok", tone: "win", ape, best2 };
  }
  if (Number.isFinite(handUs) && Number.isFinite(best2Us) && handUs > best2Us * 1.15) {
    return { tag: `手写核受编译器限制慢于 ${best2.key}`, cls: "badge-warn", tone: "warn", ape, best2 };
  }
  return { tag: `待修物理偏差 (APE ${ape !== null ? ape.toFixed(1) + "%" : "—"})`, cls: "badge-warn", tone: "warn", ape, best2 };
}

function renderInspector(title, subtitle, kvPairs) {
  dom("insp-title").textContent = title;
  dom("insp-subtitle").textContent = subtitle || "";
  const box = dom("insp-kv");
  box.replaceChildren();
  for (const [k, v] of kvPairs) {
    if (v === undefined || v === null || v === "") continue;
    const chip = makeEl("div", "kv-chip");
    chip.append(makeEl("span", "k", `${k}:`), makeEl("span", "v", String(v)));
    box.append(chip);
  }
}

function computeNiceTicks(maxSpanUs, pixelWidth) {
  if (!(maxSpanUs > 0)) return [0];
  const targetCount = Math.max(4, Math.floor(pixelWidth / 105));
  const rawStep = maxSpanUs / targetCount;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const candidates = [1, 2, 2.5, 5, 10];
  const step = (candidates.find((c) => c * mag >= rawStep) || 10) * mag;
  const ticks = [];
  for (let v = 0; v <= maxSpanUs + step * 0.001; v += step) {
    if (v <= maxSpanUs) ticks.push(Number(v.toFixed(6)));
  }
  return ticks;
}

function normalizeKernelStream(kernels) {
  if (!Array.isArray(kernels) || !kernels.length) return { items: [], spanUs: 0 };
  const hasRealStarts = kernels.every((k) => Number.isFinite(k.start_us));
  let items = [];
  if (hasRealStarts) {
    const t0 = Math.min(...kernels.map((k) => Number(k.start_us)));
    items = kernels.map((k, idx) => {
      const s = Math.max(0, Number(k.start_us) - t0);
      const d = Math.max(0, Number(k.duration_us) || 0);
      return { ...k, relStart: s, relEnd: s + d, duration: d, idx };
    });
  } else {
    let cursor = 0;
    items = kernels.map((k, idx) => {
      const d = Math.max(0, Number(k.duration_us) || 0);
      const out = { ...k, relStart: cursor, relEnd: cursor + d, duration: d, idx };
      cursor += d;
      return out;
    });
  }
  const spanUs = items.reduce((m, it) => Math.max(m, it.relEnd), 0);
  return { items, spanUs };
}

function buildPredictorSubTracks(dim1) {
  const predTotal = Math.max(0.001, Number(dim1?.predicted_us) || 0);
  const stages = Array.isArray(dim1?.stages) ? dim1.stages : [];
  const launches = Array.isArray(dim1?.modeled_launch_geometry) ? dim1.modeled_launch_geometry : [];
  if (!stages.length) {
    return {
      envelope: [{ id: "pred_total", label: dim1?.dag || "fused_kernel", start: 0, end: predTotal, duration: predTotal, raw: dim1 }],
      mem: [],
      comp: [],
      sync: [],
    };
  }
  // Compute each stage's body weight excluding standalone first-launch overhead
  const weights = stages.map((s, idx) => {
    const rawTot = Number(s.stage_total_us) || 0;
    const launch = Number(s.launch_sync_us) || 0;
    const bodyApprox = idx === 0 ? Math.max(0.05, rawTot - minNum(launch, rawTot * 0.85)) : Math.max(0.05, rawTot);
    return bodyApprox;
  });
  function minNum(a, b) {
    return a < b ? a : b;
  }
  const weightSum = weights.reduce((a, b) => a + b, 0) || 1;

  const envelope = [];
  const mem = [];
  const comp = [];
  const sync = [];

  if (launches.length > 1 && launches.every((l) => Number(l.predicted_us) > 0)) {
    const lSum = launches.reduce((a, l) => a + Number(l.predicted_us), 0) || 1;
    let lCursor = 0;
    launches.forEach((ln, idx) => {
      const slotUs = predTotal * (Number(ln.predicted_us) / lSum);
      const st0 = stages.find((s) => (ln.stages || []).includes(s.stage_id)) || stages[0] || {};
      const gTag = ln.grid_blocks ? `G=${ln.grid_blocks}×B=${ln.block_threads}` : "MCCL";
      envelope.push({
        id: `launch_${idx}`,
        label: `Launch#${idx + 1} ${ln.kind} [${gTag}] (${slotUs.toFixed(3)} µs)`,
        start: lCursor,
        end: lCursor + slotUs,
        duration: slotUs,
        stage: st0,
      });
      lCursor += slotUs;
    });
  }

  let cursor = 0;
  stages.forEach((st, idx) => {
    const slotUs = predTotal * (weights[idx] / weightSum);
    const start = cursor;
    const end = cursor + slotUs;
    cursor = end;

    const memRaw = Math.max(0, Number(st.mem_net_us) || 0);
    const compRaw = Math.max(0, Number(st.comp_net_us) || 0);
    const commRaw = Math.max(0, Number(st.comm_net_us) || 0);
    const maxSub = Math.max(slotUs, memRaw, compRaw, commRaw, 0.001);
    const scaleInSlot = slotUs / maxSub;

    if (!envelope.length || launches.length <= 1 || !launches.every((l) => Number(l.predicted_us) > 0)) {
      envelope.push({
        id: `env_${idx}`,
        label: `${st.stage_id}: ${st.stage_name || ""}`,
        start,
        end,
        duration: slotUs,
        stage: st,
      });
    }

    if (memRaw > 0) {
      const mDur = Math.min(slotUs, memRaw * scaleInSlot);
      mem.push({
        id: `mem_${idx}`,
        label: `HBM ${fmtBytes(st.hbm_bytes).split(" ")[0]} @ ${fmtNum(st.effective_hbm_bw_gbs, 0)} GB/s`,
        start,
        end: start + mDur,
        duration: memRaw,
        stage: st,
      });
    } else if (commRaw > 0) {
      const mDur = Math.min(slotUs, commRaw * scaleInSlot);
      mem.push({
        id: `comm_${idx}`,
        label: `Collective Comm (${fmtNum(commRaw, 3)} µs)`,
        start,
        end: start + mDur,
        duration: commRaw,
        stage: st,
      });
    }

    if (compRaw > 0) {
      const cDur = Math.min(slotUs, compRaw * scaleInSlot);
      comp.push({
        id: `comp_${idx}`,
        label: `${st.dominant_compute_unit || "compute"} (${fmtNum(compRaw, 3)} µs)`,
        start,
        end: start + cDur,
        duration: compRaw,
        stage: st,
      });
    }

    const residualSync = Math.max(0, slotUs - Math.max(memRaw * scaleInSlot, compRaw * scaleInSlot));
    if (residualSync >= 0.06 || (idx > 0 && Number(st.launch_sync_us) > 0)) {
      const sDur = Math.max(residualSync, Math.min(slotUs * 0.35, Number(st.launch_sync_us) || 0));
      sync.push({
        id: `sync_${idx}`,
        label: `barrier / tail (${fmtNum(sDur, 3)} µs)`,
        start: Math.max(start, end - sDur),
        end,
        duration: sDur,
        stage: st,
      });
    }
  });

  return { envelope, mem, comp, sync };
}

function renderKpiStrip(suite) {
  const rows = suite?.rows || [];
  const suiteId = suite?.id || "default";
  let precPass = 0;
  let winInductor = 0;
  let winNative = 0;
  const apes = [];

  for (const r of rows) {
    const d1 = getEffectiveDim1(suiteId, r);
    const impls = extractDim2Impls(r);
    const d3 = extractDim3(r);
    if (d3.precision_ok !== false) precPass += 1;
    const handUs = Number(d3.median_us);
    const predUs = Number(d1.predicted_us);
    if (d3.precision_ok !== false && Number.isFinite(handUs) && handUs > 0 && Number.isFinite(predUs)) {
      apes.push(Math.abs(predUs - handUs) / handUs * 100);
    }
    const ind = impls.find((i) => (i.key === "torch_compile" || i.key === "torch_compile_inductor") && i.precision_ok !== false);
    if (ind && Number.isFinite(handUs) && handUs <= ind.median_us) winInductor += 1;
    const nat = impls.find((i) => i.key === "pytorch_native_opt" && i.precision_ok !== false);
    if (nat && Number.isFinite(handUs) && handUs <= nat.median_us) winNative += 1;
  }

  const mape = apes.length ? apes.reduce((a, b) => a + b, 0) / apes.length : null;
  const sortedApes = [...apes].sort((a, b) => a - b);
  const mdape = sortedApes.length
    ? (sortedApes.length % 2 === 1
      ? sortedApes[(sortedApes.length - 1) / 2]
      : 0.5 * (sortedApes[sortedApes.length / 2 - 1] + sortedApes[sortedApes.length / 2]))
    : null;

  const cards = [
    ["当前评测算子数", `${rows.length} 个`, `${suite?.device || "MetaX C550"} · L2 Flush 64MiB`],
    ["③ 手写核数值精度通过", `${precPass} / ${rows.length}`, "对齐 FP32 参考容差"],
    ["① 预测 vs ③ 手写核 MAPE", mape !== null ? `${mape.toFixed(2)}%` : "—", `中位误差 MdAPE: ${mdape !== null ? mdape.toFixed(2) + "%" : "—"}`],
    ["③ 手写策略核 ≤ 原生最优 API", `${winNative} / ${rows.length}`, "含精度合格判别"],
    ["③ 手写策略核 ≤ torch.compile", `${winInductor} / ${rows.length}`, "对比 Inductor Triton"],
    ["真机运行时栈", suite?.torch_version || "PyTorch 2.8+metax", suite?.captured_utc ? `采集: ${suite.captured_utc.slice(0, 19)}Z` : "本地同步"],
  ];

  const strip = dom("kpi-strip");
  strip.replaceChildren();
  for (const [lbl, val, sub] of cards) {
    const c = makeEl("div", "kpi-card");
    c.append(makeEl("div", "kpi-label", lbl), makeEl("div", "kpi-value", val), makeEl("div", "kpi-sub", sub));
    strip.append(c);
  }
}

function renderSummaryTable(suite) {
  const tbody = dom("summary-tbody");
  tbody.replaceChildren();
  const suiteId = suite?.id || "default";

  for (const row of state.filteredRows) {
    const d1 = getEffectiveDim1(suiteId, row);
    const impls = extractDim2Impls(row);
    const d3 = extractDim3(row);
    const verdict = evaluateVerdict(d1, impls, d3);

    const eager = impls.find((i) => i.key === "pytorch_eager");
    const nativeOpt = impls.find((i) => i.key === "pytorch_native_opt") || impls.find((i) => i.key === "vllm_custom");
    const compileOpt = impls.find((i) => i.key === "torch_compile" || i.key === "torch_compile_inductor");

    const tr = makeEl("tr", row.case_id === state.activeCaseId ? "selected" : "");
    tr.onclick = () => {
      state.activeCaseId = row.case_id;
      dom("case-select").value = row.case_id;
      renderActiveCase();
      renderSummaryTable(suite);
    };

    const st = d1?.strategy || {};
    const occ = d1?.occupancy || {};
    const stratBrief = `G=${occ.grid_blocks ?? "—"} B=${st.block_threads ?? "—"} V=${st.vector_width_bytes ?? "—"}B`;

    const fmtImplCell = (im) => {
      if (!im || !Number.isFinite(im.median_us)) return "—";
      const kTag = im.kernel_count ? ` (k=${im.kernel_count})` : "";
      const pTag = im.precision_ok === false ? " [失真]" : "";
      return `${im.median_us.toFixed(3)} µs${kTag}${pTag}`;
    };

    const cells = [
      [row.case_id, "mono"],
      [row.archetype || "—", ""],
      [row.shape_desc || "—", "mono"],
      [fmtUs(d1?.predicted_us), "num"],
      [stratBrief, "mono"],
      [fmtImplCell(eager), "num"],
      [fmtImplCell(nativeOpt), "num"],
      [fmtImplCell(compileOpt), "num"],
      [Number.isFinite(d3?.median_us) ? `${d3.median_us.toFixed(3)} µs (k=${d3.kernel_count || 1})` : "—", "num"],
      [verdict.ape !== null ? `${verdict.ape.toFixed(2)}%` : "—", "num"],
    ];

    for (const [txt, cls] of cells) {
      tr.append(makeEl("td", cls, txt));
    }

    const precTd = makeEl("td");
    precTd.append(
      makeEl(
        "span",
        `badge ${d3.precision_ok === false ? "badge-err" : "badge-ok"}`,
        d3.precision_ok === false ? `失败 (${Number(d3.max_err || 0).toExponential(2)})` : `通过 (${Number(d3.max_err || 0).toExponential(2)})`
      )
    );
    tr.append(precTd);

    const verdTd = makeEl("td");
    verdTd.append(makeEl("span", `badge ${verdict.cls}`, verdict.tag));
    tr.append(verdTd);

    tbody.append(tr);
  }
}

function renderPipelineCanvas(suite, row) {
  const suiteId = suite?.id || "default";
  const d1 = getEffectiveDim1(suiteId, row);
  const impls = extractDim2Impls(row);
  const d3 = extractDim3(row);

  const predUs = Math.max(0.001, Number(d1?.predicted_us) || 0);
  const handStream = normalizeKernelStream(d3?.kernels || []);
  const handSpan = Math.max(Number(d3?.median_us) || 0, handStream.spanUs);

  const implStreams = impls.map((im) => {
    const norm = normalizeKernelStream(im.kernels || []);
    return {
      ...im,
      norm,
      spanUs: Math.max(Number(im.median_us) || 0, norm.spanUs),
    };
  });

  // Determine horizontal axis span (microseconds)
  const focusSpans = [predUs, handSpan];
  for (const im of implStreams) {
    if (im.key !== "pytorch_eager" && im.precision_ok !== false && im.spanUs > 0) {
      focusSpans.push(im.spanUs);
    }
  }
  // If native/compile were way slower (e.g. 6x bmm), cap focus at 2.6x max(pred, hand, triton) when possible
  const tightCore = [predUs, handSpan];
  const tritonIm = implStreams.find((i) => i.key === "torch_compile" || i.key === "torch_compile_inductor");
  if (tritonIm && tritonIm.spanUs > 0) tightCore.push(tritonIm.spanUs);
  const coreMax = Math.max(...tightCore, 0.5);
  const focusMax = Math.min(Math.max(...focusSpans, coreMax), coreMax * 2.8);
  const globalMax = Math.max(predUs, handSpan, ...implStreams.map((i) => i.spanUs), 0.5);

  const axisMaxUs = (state.scaleMode === "focus" ? focusMax : globalMax) * 1.08;
  dom("scale-caption").textContent =
    `时间轴范围: 0.000 ~ ${axisMaxUs.toFixed(3)} µs · 蓝虚线 = 预测 T_hat (${predUs.toFixed(3)} µs) · 绿虚线 = 手写核实测 (${handSpan.toFixed(3)} µs)`;

  const viewport = dom("profiler-viewport");
  const stageEl = dom("profiler-stage");
  const baseTrackPx = Math.max(580, viewport.clientWidth - 238);
  const trackPx = Math.round(baseTrackPx * state.zoom);
  stageEl.style.width = `${235 + trackPx}px`;

  const ticks = computeNiceTicks(axisMaxUs, trackPx);
  const pct = (us) => `${Math.min(100, Math.max(0, (us / axisMaxUs) * 100)).toFixed(4)}%`;
  const widthPct = (durUs, startUs = 0) => {
    const clampedEnd = Math.min(axisMaxUs, startUs + durUs);
    const clampedStart = Math.min(axisMaxUs, Math.max(0, startUs));
    return `${Math.max(0.25, ((clampedEnd - clampedStart) / axisMaxUs) * 100).toFixed(4)}%`;
  };

  stageEl.replaceChildren();

  // Crosshair overlay
  const crosshair = makeEl("div", "crosshair-line");
  const crosshairReadout = makeEl("div", "crosshair-readout", "0.000 µs");
  crosshair.append(crosshairReadout);
  stageEl.append(crosshair);

  stageEl.onmousemove = (ev) => {
    const rect = stageEl.getBoundingClientRect();
    const x = ev.clientX - rect.left - 235;
    if (x < 0 || x > trackPx) {
      crosshair.style.display = "none";
      return;
    }
    crosshair.style.display = "block";
    crosshair.style.left = `${235 + x}px`;
    const tUs = (x / trackPx) * axisMaxUs;
    crosshairReadout.textContent = `${tUs.toFixed(3)} µs`;
  };
  stageEl.onmouseleave = () => {
    crosshair.style.display = "none";
  };

  // Top Ruler
  const rulerRow = makeEl("div", "ruler-row");
  const rulerLbl = makeEl("div", "lane-label");
  rulerLbl.append(makeEl("div", "lane-title", "流 / 硬件子通道"), makeEl("div", "lane-meta", "相对起点对齐 (µs)"));
  const rulerTrack = makeEl("div", "ruler-track");
  for (const tv of ticks) {
    const tk = makeEl("div", "ruler-tick", `${tv}`);
    tk.style.left = pct(tv);
    rulerTrack.append(tk);
  }
  rulerRow.append(rulerLbl, rulerTrack);
  stageEl.append(rulerRow);

  const decorateTrackGuides = (track) => {
    for (const tv of ticks) {
      const g = makeEl("div", "grid-guide");
      g.style.left = pct(tv);
      track.append(g);
    }
    if (predUs <= axisMaxUs) {
      const m1 = makeEl("div", "ref-marker");
      m1.style.left = pct(predUs);
      track.append(m1);
    }
    if (handSpan > 0 && handSpan <= axisMaxUs) {
      const m3 = makeEl("div", "ref-marker dim3");
      m3.style.left = pct(handSpan);
      track.append(m3);
    }
  };

  const attachBarEvents = (bar, key, title, subtitle, kv) => {
    if (state.selectedEventKey === key) bar.classList.add("selected");
    const trigger = () => renderInspector(title, subtitle, kv);
    bar.addEventListener("mouseenter", trigger);
    bar.addEventListener("click", (e) => {
      e.stopPropagation();
      state.selectedEventKey = key;
      stageEl.querySelectorAll(".flame-bar.selected").forEach((b) => b.classList.remove("selected"));
      bar.classList.add("selected");
      trigger();
    });
  };

  // ==================== BAND 1: Predictor Sub-unit Pipeline ====================
  const b1 = makeEl("div", "band-banner dim1");
  b1.append(
    makeEl("span", "", `① 维度一：白盒预测器 (perf_modeler) 硬件流水线拆解 · DAG = ${d1?.dag || "—"}`),
    makeEl("span", "", `预测核体 T_hat = ${fmtUs(predUs)} (未融合参考 T_ref = ${fmtUs(d1?.reference_us)}, 瓶颈 = ${d1?.bottleneck || "—"})`)
  );
  stageEl.append(b1);

  const predTracks = buildPredictorSubTracks(d1);
  const predLaneSpecs = [
    ["1A · Stage 包络", `总计 ${fmtUs(predUs)}`, predTracks.envelope, "cat-pred-stage"],
    ["1B · 访存通道 (LSU/HBM)", `流量 ${fmtBytes(d1?.total_hbm_bytes).split(" (")[0]}`, predTracks.mem, "cat-pred-mem"],
    ["1C · 计算单元并发", `精度 ${d1?.strategy?.mul_dtype || "fp32"}/${d1?.strategy?.acc_dtype || "fp32"}`, predTracks.comp, "cat-pred-comp"],
    ["1D · 栅栏同步 / 尾波", `驻留 ${d1?.occupancy?.active_waves_per_cu ?? "—"} Waves/CU`, predTracks.sync, "cat-pred-sync"],
  ];

  for (const [laneTitle, laneMeta, items, barCls] of predLaneSpecs) {
    if (!items.length && laneTitle.startsWith("1D")) continue;
    const sRow = makeEl("div", "stream-row");
    const lbl = makeEl("div", "lane-label");
    lbl.append(makeEl("div", "lane-title", laneTitle), makeEl("div", "lane-meta", laneMeta));
    const track = makeEl("div", "stream-track");
    decorateTrackGuides(track);

    for (const item of items) {
      if (item.start >= axisMaxUs) continue;
      const bar = makeEl("button", `flame-bar ${barCls}`, item.label);
      bar.type = "button";
      bar.style.left = pct(item.start);
      bar.style.width = widthPct(item.end - item.start, item.start);
      const st = item.stage || {};
      const workPairs = st.work_by_unit
        ? Object.entries(st.work_by_unit).map(([u, c]) => `${u}=${Number(c).toLocaleString()}`).join(", ")
        : "—";
      attachBarEvents(
        bar,
        `pred_${laneTitle}_${item.id}`,
        `[维度① 预测阶段] ${item.label}`,
        `阶段 ID: ${st.stage_id || "total"} · 主导单元: ${st.dominant_compute_unit || "—"} · 各单元指令/操作量: ${workPairs}`,
        [
          ["窗口区间", `${item.start.toFixed(3)} → ${item.end.toFixed(3)} µs`],
          ["子项净耗时", fmtUs(item.duration)],
          ["阶段 Grid", st.grid_blocks ?? d1?.occupancy?.grid_blocks],
          ["HBM 流量", fmtBytes(st.hbm_bytes)],
          ["预测有效带宽", Number.isFinite(st.effective_hbm_bw_gbs) ? `${st.effective_hbm_bw_gbs} GB/s` : null],
          ["mem_net", fmtUs(st.mem_net_us)],
          ["comp_net", fmtUs(st.comp_net_us)],
          ["launch_sync", fmtUs(st.launch_sync_us)],
        ]
      );
      track.append(bar);
    }
    sRow.append(lbl, track);
    stageEl.append(sRow);
  }

  // ==================== BAND 2: Existing Framework Kineto Streams ====================
  const b2 = makeEl("div", "band-banner dim2");
  const best2 = bestValidDim2(implStreams);
  b2.append(
    makeEl("span", "", "② 维度二：已有 PyTorch / 原生 API / torch.compile 真机 Kineto Kernel 轨迹"),
    makeEl("span", "", best2 ? `已有合格最优: ${best2.key} = ${fmtUs(best2.median_us)}` : "")
  );
  stageEl.append(b2);

  for (const im of implStreams) {
    const sRow = makeEl("div", "stream-row");
    const lbl = makeEl("div", "lane-label");
    const statusTxt = im.precision_ok === false
      ? `精度失真 (err=${Number(im.max_err || 0).toExponential(1)})`
      : `${fmtUs(im.median_us)} · k=${im.kernel_count || 0} · ${im.achieved_hbm_bw_gbs ?? "—"} GB/s`;
    lbl.append(makeEl("div", "lane-title", im.label), makeEl("div", "lane-meta", statusTxt));

    const track = makeEl("div", "stream-track");
    decorateTrackGuides(track);

    const kItems = im.norm.items;
    for (let i = 0; i < kItems.length; i++) {
      const k = kItems[i];
      if (i > 0) {
        const prevEnd = kItems[i - 1].relEnd;
        const gap = k.relStart - prevEnd;
        if (gap > 0.15 && prevEnd < axisMaxUs) {
          const gapEl = makeEl("div", "bubble-gap", gap >= 1.2 ? `空隙 +${gap.toFixed(2)}µs` : "");
          gapEl.style.left = pct(prevEnd);
          gapEl.style.width = widthPct(gap, prevEnd);
          track.append(gapEl);
        }
      }
      if (k.relStart >= axisMaxUs) continue;
      const shortName = shortKernelName(k.name);
      const cls = classifyKernelCategory(k.name, im.key, im.precision_ok);
      const bar = makeEl("button", `flame-bar ${cls}`, `${shortName} (${k.duration.toFixed(2)}µs)`);
      bar.type = "button";
      bar.style.left = pct(k.relStart);
      bar.style.width = widthPct(k.duration, k.relStart);

      attachBarEvents(
        bar,
        `dim2_${im.key}_${i}`,
        `[维度② ${im.key}] ${shortName}`,
        k.name,
        [
          ["Kineto 区间", `${k.relStart.toFixed(3)} → ${k.relEnd.toFixed(3)} µs`],
          ["单核耗时", fmtUs(k.duration)],
          ["Grid", Array.isArray(k.grid) ? `[${k.grid.join(", ")}]` : k.grid],
          ["Block", Array.isArray(k.block) ? `[${k.block.join(", ")}]` : k.block],
          ["每线程寄存器", k.registers_per_thread],
          ["Shared Memory", Number.isFinite(k.shared_memory_bytes) ? `${k.shared_memory_bytes} B` : null],
          ["实测 Occupancy", Number.isFinite(k.occupancy_pct) ? `${k.occupancy_pct}%` : null],
          ["全算子有效带宽", Number.isFinite(im.achieved_hbm_bw_gbs) ? `${im.achieved_hbm_bw_gbs} GB/s` : null],
          ["最大绝对误差", im.max_err !== undefined ? Number(im.max_err).toExponential(2) : null],
        ]
      );
      track.append(bar);
    }

    if (im.spanUs > axisMaxUs) {
      const pill = makeEl(
        "button",
        "overflow-pill",
        `超出显微视口 → 总跨度 ${im.spanUs.toFixed(2)} µs (${im.kernel_count} 核，点击展开全局)`
      );
      pill.type = "button";
      pill.onclick = () => setScaleMode("global");
      track.append(pill);
    }

    sRow.append(lbl, track);
    stageEl.append(sRow);
  }

  // ==================== BAND 3: Strategy Handwritten MACA/Triton ====================
  const b3 = makeEl("div", "band-banner dim3");
  b3.append(
    makeEl("span", "", "③ 维度三：严格按预测器策略手写的 MACA / Triton 算子真机 Kineto 轨迹"),
    makeEl(
      "span",
      "",
      `实测 T_meas = ${fmtUs(d3?.median_us)} · 有效带宽 = ${d3?.achieved_hbm_bw_gbs ?? "—"} GB/s · max_err = ${d3?.max_err !== undefined ? Number(d3.max_err).toExponential(2) : "—"}`
    )
  );
  stageEl.append(b3);

  const s3Row = makeEl("div", "stream-row dim3-highlight");
  const l3 = makeEl("div", "lane-label");
  l3.append(
    makeEl("div", "lane-title", "手写策略核 (C550 真机)"),
    makeEl("div", "lane-meta", `${fmtUs(d3?.median_us)} · k=${d3?.kernel_count || handStream.items.length}`)
  );
  const t3 = makeEl("div", "stream-track");
  decorateTrackGuides(t3);

  const predLaunches = Array.isArray(d1?.modeled_launch_geometry) ? d1.modeled_launch_geometry : [];
  for (let i = 0; i < handStream.items.length; i++) {
    const k = handStream.items[i];
    if (i > 0) {
      const prevEnd = handStream.items[i - 1].relEnd;
      const gap = k.relStart - prevEnd;
      if (gap > 0.15 && prevEnd < axisMaxUs) {
        const gapEl = makeEl("div", "bubble-gap", gap >= 1.2 ? `空隙 +${gap.toFixed(2)}µs` : "");
        gapEl.style.left = pct(prevEnd);
        gapEl.style.width = widthPct(gap, prevEnd);
        t3.append(gapEl);
      }
    }
    if (k.relStart >= axisMaxUs) continue;
    const shortName = shortKernelName(k.name);
    const pl = predLaunches[i] || {};
    const expGrid = pl.grid_blocks ?? d1?.occupancy?.grid_blocks;
    const expBlk = pl.block_threads ?? d1?.strategy?.block_threads;
    const expPredUs = Number.isFinite(Number(pl.predicted_us)) ? Number(pl.predicted_us) : predUs;
    const bar = makeEl(
      "button",
      `flame-bar ${classifyKernelCategory(k.name, "dim3", d3?.precision_ok)}`,
      `${shortName} (${k.duration.toFixed(3)} µs · reg=${k.registers_per_thread ?? "—"} · smem=${k.shared_memory_bytes ?? 0}B · occ=${k.occupancy_pct ?? "—"}%)`
    );
    bar.type = "button";
    bar.style.left = pct(k.relStart);
    bar.style.width = widthPct(k.duration, k.relStart);
    attachBarEvents(
      bar,
      `dim3_${i}`,
      `[维度③ 按策略手写核 #${i + 1}] ${shortName}`,
      k.name,
      [
        ["Kineto 区间", `${k.relStart.toFixed(3)} → ${k.relEnd.toFixed(3)} µs`],
        ["真机单核耗时", fmtUs(k.duration)],
        ["预测对应耗时", fmtUs(expPredUs)],
        ["全算子总误差 APE", Number(d3.median_us) > 0 ? `${(Math.abs(predUs - Number(d3.median_us)) / Number(d3.median_us) * 100).toFixed(2)}%` : "—"],
        ["Grid (实测 vs 预测)", `${JSON.stringify(k.grid)} vs ${expGrid}`],
        ["Block (实测 vs 预测)", `${JSON.stringify(k.block)} vs ${expBlk}`],
        ["寄存器 (实测 vs 预测)", `${k.registers_per_thread} vs ${d1?.occupancy?.allocated_registers_per_thread}`],
        ["SMEM (实测 vs 预测)", `${k.shared_memory_bytes} B vs ${d1?.occupancy?.shared_mem_bytes_per_block} B`],
        ["实测 Occupancy", Number.isFinite(k.occupancy_pct) ? `${k.occupancy_pct}%` : null],
        ["最大绝对误差", d3?.max_err !== undefined ? Number(d3.max_err).toExponential(2) : null],
      ]
    );
    t3.append(bar);
  }
  s3Row.append(l3, t3);
  stageEl.append(s3Row);
}

function renderThreeDimCards(suite, row) {
  const suiteId = suite?.id || "default";
  const d1 = getEffectiveDim1(suiteId, row);
  const impls = extractDim2Impls(row);
  const d3 = extractDim3(row);
  const verdict = evaluateVerdict(d1, impls, d3);

  // ---------- Card 1: Predictor Strategy Expansion ----------
  dom("dim1-time-badge").textContent = `T_hat = ${fmtUs(d1?.predicted_us)}`;
  const c1 = dom("dim1-detail");
  c1.replaceChildren();

  if (d1?._prev_predicted_us !== undefined) {
    const revNote = makeEl(
      "div",
      "verdict-box win",
      `实时重算已生效：历史冻结预测 ${fmtUs(d1._prev_predicted_us)} → 当前物理模型预测 ${fmtUs(d1.predicted_us)}`
    );
    c1.append(revNote);
  }

  const st = d1?.strategy || {};
  const occ = d1?.occupancy || {};
  const tileStr = Array.isArray(st.tile_sizes)
    ? st.tile_sizes.map(([ax, sz]) => `${ax}:${sz}`).join(", ")
    : JSON.stringify(st.tile_sizes || {});

  const g1 = makeEl("div", "stat-grid");
  const dim1Stats = [
    ["预测核体 T_hat", fmtUs(d1?.predicted_us)],
    ["未融合参考 T_ref", fmtUs(d1?.reference_us)],
    ["预测融合加速比", d1?.pred_speedup ? `${d1.pred_speedup}×` : "—"],
    ["选中计算图 DAG", d1?.dag || "—"],
    ["主导硬件瓶颈", d1?.bottleneck || "—"],
    ["Grid × Block", `${occ.grid_blocks ?? "—"} × ${st.block_threads ?? "—"}`],
    ["向量化位宽 / 引擎", `${st.vector_width_bytes ?? "—"} B · ${st.movement_engine || "—"}`],
    ["计算 / 累加精度", `${st.mul_dtype || "—"} / ${st.acc_dtype || "—"}`],
    ["预测分配寄存器", `${occ.allocated_registers_per_thread ?? "—"} (live ${occ.live_registers_per_thread ?? "—"}, spill ${occ.spill_bytes_per_thread ?? 0}B)`],
    ["预测每块 SMEM", `${occ.shared_mem_bytes_per_block ?? 0} B`],
    ["CU 驻留波数", `${occ.active_waves_per_cu ?? "—"} Waves/CU (${occ.blocks_per_cu_residency ?? "—"} Blks/CU)`],
    ["活跃 CU / 尾波不均", `${occ.active_cu_count ?? "—"} CUs · imb=${occ.cu_imbalance_factor ?? "—"} (${occ.limiting_resource || "—"})`],
  ];
  for (const [k, v] of dim1Stats) {
    const cell = makeEl("div", "stat-cell");
    cell.append(makeEl("div", "k", k), makeEl("div", "v", String(v)));
    g1.append(cell);
  }
  c1.append(g1);

  c1.append(makeEl("div", "section-sub", `分块策略 Tile Sizes: [${tileStr}] · 总 HBM 流量: ${fmtBytes(d1?.total_hbm_bytes)}`));

  const stTable = makeEl("table");
  stTable.innerHTML = `<thead><tr><th>阶段</th><th class="num">Grid</th><th class="num">HBM (B)</th><th class="num">带宽 GB/s</th><th class="num">访存 µs</th><th class="num">计算 µs</th><th>主导单元</th></tr></thead>`;
  const stBody = makeEl("tbody");
  for (const s of d1?.stages || []) {
    const tr = makeEl("tr");
    tr.innerHTML = `
      <td class="mono" title="${s.stage_name || ""}">${s.stage_id}</td>
      <td class="num">${s.grid_blocks ?? "—"}</td>
      <td class="num">${Math.round(Number(s.hbm_bytes) || 0).toLocaleString()}</td>
      <td class="num">${fmtNum(s.effective_hbm_bw_gbs, 1)}</td>
      <td class="num">${fmtNum(s.mem_net_us, 3)}</td>
      <td class="num">${fmtNum(s.comp_net_us, 3)}</td>
      <td class="mono">${s.dominant_compute_unit || "—"}</td>
    `;
    stBody.append(tr);
  }
  stTable.append(stBody);
  c1.append(stTable);

  const srcCode = row.code || row.source;
  if (srcCode) {
    c1.append(makeEl("div", "section-sub", "输入 PyTorch 算子源码契约"));
    c1.append(makeEl("pre", "code-block", srcCode));
  }

  if (row.inputs && typeof row.inputs === "object") {
    const shaTag = row.kernel_spec_sha256 ? ` · SHA256=${String(row.kernel_spec_sha256).slice(0, 12)}` : "";
    const prec = row.precision || {};
    const precTag = prec.atol !== undefined ? ` · 精度契约 ${prec.min_mul_dtype || "fp32"}/${prec.min_acc_dtype || "fp32"} (atol=${prec.atol}, rtol=${prec.rtol})` : "";
    c1.append(makeEl("div", "section-sub", `KernelSpec 显式张量契约 vs C550 真机实测对齐${shaTag}${precTag}`));
    const ksTbl = makeEl("table");
    ksTbl.innerHTML = `<thead><tr><th>张量</th><th>角色</th><th>DType</th><th>Shape</th><th>Strides</th><th class="num">对齐</th><th>真机核验</th></tr></thead>`;
    const ksBody = makeEl("tbody");
    const obsMap = row.observed_inputs || {};
    const entries = Object.entries(row.inputs).map(([name, spec]) => [name, spec, obsMap[name]]);
    if (row.outputs && typeof row.outputs === "object") {
      entries.push(["out", row.outputs, d3?.output]);
    }
    for (const [name, spec, obs] of entries) {
      if (!spec || typeof spec !== "object") continue;
      const matched = obs
        ? (JSON.stringify(obs.shape) === JSON.stringify(spec.shape)
          && JSON.stringify(obs.strides) === JSON.stringify(spec.strides)
          && Number(obs.alignment_bytes) >= Number(spec.alignment_bytes || 128))
        : null;
      const tr = makeEl("tr");
      tr.innerHTML = `
        <td class="mono">${name}</td>
        <td class="mono">${spec.role || "input"}</td>
        <td class="mono">${spec.dtype || "bf16"}</td>
        <td class="mono">[${(spec.shape || []).join(", ")}]</td>
        <td class="mono">${spec.strides ? `[${spec.strides.join(", ")}]` : "contiguous"}</td>
        <td class="num">${spec.alignment_bytes ?? 128}B</td>
        <td>${matched === null ? "已声明" : (matched ? '<span class="badge badge-ok">100% 锁死</span>' : '<span class="badge badge-err">不一致</span>')}</td>
      `;
      ksBody.append(tr);
    }
    ksTbl.append(ksBody);
    c1.append(ksTbl);
  }

  // ---------- Card 2: Existing PyTorch / Native / Compile Profiling ----------
  const best2 = verdict.best2;
  dom("dim2-time-badge").textContent = best2 ? `最优 ${best2.key}: ${fmtUs(best2.median_us)}` : "真机基线";
  const c2 = dom("dim2-detail");
  c2.replaceChildren();

  const implSummaryTbl = makeEl("table");
  implSummaryTbl.innerHTML = `<thead><tr><th>已有实现路径</th><th class="num">实测中位数</th><th class="num">核数</th><th class="num">带宽 GB/s</th><th>精度 max_err</th></tr></thead>`;
  const implSummaryBody = makeEl("tbody");
  for (const im of impls) {
    const tr = makeEl("tr");
    const errBadge = im.precision_ok === false
      ? `<span class="badge badge-err">失真 ${Number(im.max_err || 0).toExponential(2)}</span>`
      : `<span class="badge badge-ok">${im.max_err !== undefined ? Number(im.max_err).toExponential(2) : "0.00e+00"}</span>`;
    tr.innerHTML = `
      <td class="mono">${im.key}</td>
      <td class="num">${fmtUs(im.median_us)}</td>
      <td class="num">${im.kernel_count ?? "—"}</td>
      <td class="num">${im.achieved_hbm_bw_gbs ?? "—"}</td>
      <td>${errBadge}</td>
    `;
    implSummaryBody.append(tr);
  }
  implSummaryTbl.append(implSummaryBody);
  c2.append(implSummaryTbl);

  for (const im of impls) {
    c2.append(makeEl("div", "section-sub", `${im.key} 逐核 Kineto Profiling 明细 (${im.kernel_count || 0} kernels)`));
    const kt = makeEl("table");
    kt.innerHTML = `<thead><tr><th>Kernel</th><th class="num">耗时 µs</th><th>Grid</th><th>Block</th><th class="num">Reg</th><th class="num">SMEM</th><th class="num">Occ%</th></tr></thead>`;
    const kb = makeEl("tbody");
    for (const k of im.kernels || []) {
      const tr = makeEl("tr");
      tr.innerHTML = `
        <td class="mono" title="${(k.name || "").replace(/"/g, "&quot;")}">${shortKernelName(k.name)}</td>
        <td class="num">${fmtNum(k.duration_us, 3)}</td>
        <td class="mono">${Array.isArray(k.grid) ? k.grid.join("×") : "—"}</td>
        <td class="mono">${Array.isArray(k.block) ? k.block.join("×") : "—"}</td>
        <td class="num">${k.registers_per_thread ?? "—"}</td>
        <td class="num">${k.shared_memory_bytes ?? 0}B</td>
        <td class="num">${k.occupancy_pct !== null && k.occupancy_pct !== undefined ? k.occupancy_pct + "%" : "—"}</td>
      `;
      kb.append(tr);
    }
    kt.append(kb);
    c2.append(kt);
  }

  // ---------- Card 3: Handwritten Strategy MACA/Triton + Mechanism Verification ----------
  dom("dim3-time-badge").textContent = `T_meas = ${fmtUs(d3?.median_us)}`;
  const c3 = dom("dim3-detail");
  c3.replaceChildren();

  const vBox = makeEl("div", `verdict-box ${verdict.tone}`);
  const predUs = Number(d1?.predicted_us);
  const handUs = Number(d3?.median_us);
  const k0 = (d3?.kernels && d3.kernels[0]) || {};
  const actualGridProd = Array.isArray(k0.grid) ? k0.grid.reduce((a, b) => a * b, 1) : null;
  const actualBlkProd = Array.isArray(k0.block) ? k0.block.reduce((a, b) => a * b, 1) : null;
  const predOccPct = Number.isFinite(occ.active_waves_per_cu) ? `${((occ.active_waves_per_cu / 32) * 100).toFixed(1)}% (${occ.active_waves_per_cu}/32 waves)` : "—";

  let diagText = `【三维度闭环判词】${verdict.tag}。`;
  if (best2 && Number.isFinite(handUs)) {
    const ratio = best2.median_us / handUs;
    diagText += ratio >= 1.0
      ? ` 按预测器策略编写的真机算子 (${handUs.toFixed(3)} µs) 相比已有最快合格实现 ${best2.key} (${best2.median_us.toFixed(3)} µs) 实测加速 ${ratio.toFixed(2)}×。`
      : ` 当前手写核 (${handUs.toFixed(3)} µs) 慢于 ${best2.key} (${best2.median_us.toFixed(3)} µs)，需核查指令级生成代码或策略分块。`;
  }
  if (row.mechanism_note) {
    diagText += ` ${row.mechanism_note}`;
  }
  vBox.textContent = diagText;
  c3.append(vBox);

  c3.append(makeEl("div", "section-sub", "预测器规划 vs 手写核真机 Kineto 硬件资源逐项对照"));
  const alignTbl = makeEl("table");
  alignTbl.innerHTML = `<thead><tr><th>核对维度</th><th class="num">① 预测器白盒规划</th><th class="num">③ 手写核真机实测</th><th class="num">偏差 / 对齐状态</th></tr></thead>`;
  const alignBody = makeEl("tbody");

  const predBw = predUs > 0 && d1?.total_hbm_bytes ? ((d1.total_hbm_bytes / (predUs * 1e-6)) / 1e9).toFixed(1) + " GB/s" : "—";
  const glock = d3?.geometry_lock;
  const gridStatus = glock
    ? (glock.exact_match ? "KernelSpec 严格锁定一致" : `不匹配 (${glock.predicted_grid} vs ${glock.launched_grid})`)
    : (actualGridProd === occ.grid_blocks ? "完全一致" : "几何折算");
  const blkStatus = glock
    ? (glock.exact_match ? "KernelSpec 严格锁定一致" : `不匹配 (${glock.predicted_block} vs ${glock.launched_block})`)
    : (actualBlkProd === st.block_threads ? "完全一致" : "分块调整");
  const alignRows = [
    ["设备核体耗时", fmtUs(predUs), fmtUs(handUs), verdict.ape !== null ? `APE = ${verdict.ape.toFixed(2)}% (${(predUs - handUs >= 0 ? "+" : "") + (predUs - handUs).toFixed(3)} µs)` : "—"],
    ["有效 HBM 带宽", predBw, d3?.achieved_hbm_bw_gbs ? `${d3.achieved_hbm_bw_gbs} GB/s` : "—", d1?.bottleneck || "—"],
    ["总线程块数 Grid", `${occ.grid_blocks ?? "—"} blocks`, Array.isArray(k0.grid) ? `${actualGridProd} ([${k0.grid.join(", ")}])` : "—", gridStatus],
    ["每块线程数 Block", `${st.block_threads ?? "—"} threads`, Array.isArray(k0.block) ? `${actualBlkProd} ([${k0.block.join(", ")}])` : "—", blkStatus],
    ["每线程寄存器 Regs", `${occ.allocated_registers_per_thread ?? "—"}`, `${k0.registers_per_thread ?? "—"}`, (k0.registers_per_thread && occ.allocated_registers_per_thread) ? `Δ = ${k0.registers_per_thread - occ.allocated_registers_per_thread}` : "—"],
    ["每块共享内存 SMEM", `${occ.shared_mem_bytes_per_block ?? 0} B`, `${k0.shared_memory_bytes ?? 0} B`, `${(k0.shared_memory_bytes ?? 0) <= (occ.shared_mem_bytes_per_block ?? 0) ? "未超预算" : "实测更高"}`],
    ["CU 驻留率 Occupancy", predOccPct, k0.occupancy_pct !== undefined && k0.occupancy_pct !== null ? `${k0.occupancy_pct}%` : "—", occ.limiting_resource || "—"],
    ["数值精度核验 (vs FP32)", "满足容差契约", d3?.max_err !== undefined ? `max_err = ${Number(d3.max_err).toExponential(2)}` : "—", d3?.precision_ok === false ? "未通过" : "真机验证通过"],
  ];

  for (const [label, pv, mv, stTxt] of alignRows) {
    const tr = makeEl("tr");
    tr.innerHTML = `<td>${label}</td><td class="num">${pv}</td><td class="num">${mv}</td><td class="num">${stTxt}</td>`;
    alignBody.append(tr);
  }
  alignTbl.append(alignBody);
  c3.append(alignTbl);

  if ((d3?.kernels || []).length > 0) {
    c3.append(makeEl("div", "section-sub", "手写核 Kineto 原始事件列表"));
    const kt = makeEl("table");
    kt.innerHTML = `<thead><tr><th>Kernel 符号</th><th class="num">耗时 µs</th><th>Grid</th><th>Block</th><th class="num">Reg</th><th class="num">SMEM</th><th class="num">Occ%</th></tr></thead>`;
    const kb = makeEl("tbody");
    for (const k of d3.kernels) {
      const tr = makeEl("tr");
      tr.innerHTML = `
        <td class="mono" title="${(k.name || "").replace(/"/g, "&quot;")}">${shortKernelName(k.name)}</td>
        <td class="num">${fmtNum(k.duration_us, 3)}</td>
        <td class="mono">${Array.isArray(k.grid) ? k.grid.join("×") : "—"}</td>
        <td class="mono">${Array.isArray(k.block) ? k.block.join("×") : "—"}</td>
        <td class="num">${k.registers_per_thread ?? "—"}</td>
        <td class="num">${k.shared_memory_bytes ?? 0}B</td>
        <td class="num">${k.occupancy_pct ?? "—"}%</td>
      `;
      kb.append(tr);
    }
    kt.append(kb);
    c3.append(kt);
  }
}

function renderActiveCase() {
  const suite = getActiveSuite();
  if (!suite) return;
  const row = state.filteredRows.find((r) => r.case_id === state.activeCaseId) || state.filteredRows[0];
  if (!row) return;
  state.activeCaseId = row.case_id;

  const d1 = getEffectiveDim1(suite.id, row);
  const impls = extractDim2Impls(row);
  const d3 = extractDim3(row);
  const verdict = evaluateVerdict(d1, impls, d3);

  dom("active-case-title").textContent = `${row.case_id} · ${row.archetype || ""}`;
  dom("active-case-shape").textContent = row.shape_desc || "";

  const badges = dom("active-case-badges");
  badges.replaceChildren(
    makeEl("span", "badge badge-dim1", `① 预测 T_hat: ${fmtUs(d1?.predicted_us)}`),
    makeEl("span", "badge badge-dim2", verdict.best2 ? `② 已有最优 (${verdict.best2.key}): ${fmtUs(verdict.best2.median_us)}` : "② 无合格基线"),
    makeEl("span", "badge badge-dim3", `③ 手写策略核: ${fmtUs(d3?.median_us)}`),
    makeEl("span", `badge ${verdict.cls}`, verdict.tag)
  );

  renderPipelineCanvas(suite, row);
  renderThreeDimCards(suite, row);
}

function applyFilterAndRefresh() {
  const suite = getActiveSuite();
  if (!suite) return;
  const q = dom("case-filter").value.trim().toLowerCase();
  const allRows = suite.rows || [];
  state.filteredRows = q
    ? allRows.filter((r) => {
        const d1 = getEffectiveDim1(suite.id, r);
        const blob = `${r.case_id} ${r.archetype || ""} ${r.shape_desc || ""} ${d1?.bottleneck || ""} ${d1?.dag || ""}`.toLowerCase();
        return blob.includes(q);
      })
    : [...allRows];

  const caseSel = dom("case-select");
  caseSel.replaceChildren(
    ...state.filteredRows.map((r) => new Option(`${r.case_id} — ${r.archetype || r.shape_desc || ""}`, r.case_id))
  );
  if (!state.filteredRows.some((r) => r.case_id === state.activeCaseId)) {
    state.activeCaseId = state.filteredRows[0]?.case_id || null;
  }
  if (state.activeCaseId) caseSel.value = state.activeCaseId;

  dom("suite-subtitle").textContent = `${suite.title} · 共 ${state.filteredRows.length} / ${allRows.length} 个算子`;
  renderKpiStrip(suite);
  renderSummaryTable(suite);
  renderActiveCase();
}

function setScaleMode(mode) {
  state.scaleMode = mode;
  dom("scale-focus-btn").classList.toggle("active", mode === "focus");
  dom("scale-global-btn").classList.toggle("active", mode === "global");
  renderActiveCase();
}

async function liveRepredictCurrentCase() {
  const suite = getActiveSuite();
  if (!suite) return;
  const row = (suite.rows || []).find((r) => r.case_id === state.activeCaseId);
  if (!row) return;
  const btn = dom("live-repredict-btn");
  const prevTxt = btn.textContent;
  btn.disabled = true;
  btn.textContent = "正在重算维度①...";
  try {
    const resp = await fetch("/api/pipeline-3d/repredict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ suite_id: suite.id, case_id: row.case_id }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.statusText);
    const oldPred = row.dim1_predictor?.predicted_us;
    state.liveOverrides[`${suite.id}::${row.case_id}`] = {
      ...data.dim1_predictor,
      _prev_predicted_us: oldPred,
    };
    renderKpiStrip(suite);
    renderSummaryTable(suite);
    renderActiveCase();
  } catch (err) {
    alert(`实时重算失败: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = prevTxt;
  }
}

async function init() {
  try {
    const resp = await fetch("/api/pipeline-3d");
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.error || resp.statusText);
    state.suites = payload.suites || [];
    if (!state.suites.length) {
      dom("meta-badge").textContent = "暂无三维度评测数据";
      return;
    }

    dom("meta-badge").textContent = `${state.suites.length} 个评测批次 · ${state.suites[0].device || "MetaX C550"}`;
    const suiteSel = dom("suite-select");
    suiteSel.replaceChildren(
      ...state.suites.map((s, idx) => new Option(`${s.title} (${(s.rows || []).length} ops)`, String(idx)))
    );
    suiteSel.value = "0";

    suiteSel.onchange = () => {
      state.activeSuiteIdx = Number(suiteSel.value) || 0;
      state.activeCaseId = null;
      applyFilterAndRefresh();
    };
    dom("case-select").onchange = (e) => {
      state.activeCaseId = e.target.value;
      renderSummaryTable(getActiveSuite());
      renderActiveCase();
    };
    dom("case-filter").oninput = () => applyFilterAndRefresh();
    dom("scale-focus-btn").onclick = () => setScaleMode("focus");
    dom("scale-global-btn").onclick = () => setScaleMode("global");
    dom("zoom-select").onchange = (e) => {
      state.zoom = Number(e.target.value) || 1;
      renderActiveCase();
    };
    dom("live-repredict-btn").onclick = liveRepredictCurrentCase;
    new ResizeObserver(() => renderActiveCase()).observe(dom("profiler-viewport"));

    applyFilterAndRefresh();
  } catch (err) {
    dom("meta-badge").textContent = `加载失败: ${err.message}`;
  }
}

init();
