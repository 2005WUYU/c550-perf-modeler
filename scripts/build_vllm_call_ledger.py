"""Build the local, occurrence-level operator ledger from existing C550 captures."""

import json
import sqlite3
import zlib
from collections import defaultdict
from statistics import mean, median, quantiles

from source_operator_round import read_json
from vllm_call_ledger import CATEGORIES, DATABASE, LEVELS, ROOT
from vllm_campaign_report import CAMPAIGN, EVIDENCE, GEMMS, MICRO, ROUNDS
from vllm_graph_mapping import match_decode_graphs, step_sequences
from vllm_replay_regions import operation_regions
from vllm_replay_windows import DEVICE_CATEGORIES, launch_owners, transfer_markers, union_us


CPU_INPUTS = ("Input Dims", "Input Strides", "Input type", "Concrete Inputs")
GEOMETRY = ("grid", "block", "registers per thread", "shared memory", "bytes", "device")
RUNTIME = {"cuda_runtime", "hip_runtime"}
ALIAS_VIEWS = {"aten::view", "aten::_unsafe_view", "aten::as_strided", "aten::slice", "aten::select",
               "aten::unsqueeze", "aten::squeeze", "aten::transpose", "aten::permute", "aten::expand",
               "aten::detach", "aten::alias", "aten::t"}
CATEGORY = {k: i for i, k in enumerate(CATEGORIES)}


def pack(value):
    if value is not None:
        return zlib.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(), 3)


def trace(directory, window, rank):
    (path,) = directory.glob(f"windows/*-{window}/*_rank{rank}.*pt.trace.json.gz")
    return path, read_json(path)["traceEvents"]


def base(name):
    return name.split(".", 1)[0]


def catalog_contracts():
    calls, raw = {}, {}
    for mode in ("marked", "eager"):
        table = {}
        for path in (EVIDENCE / f"{CAMPAIGN}-{mode}-kineto").rglob("contracts-*.json.gz"):
            span = read_json(path)
            raw.update(span["contracts"])
            for c in span["calls"]:
                key = c["id"]
                table[c["marker"]] = (key, raw[key]["schema"].split("(", 1)[0], c.get("parent"))
        calls[mode] = table
    return calls, raw


def forecast_catalog():
    plans = {}
    for scope in ("initial", "inner", "decode", "aten", "closure", "wrapper", "cache-child"):
        path = EVIDENCE / f"{CAMPAIGN}-{scope}-forecasts.json.gz"
        data = read_json(path)
        for key, record in data["forecasts"].items():
            if key in plans and record.get("device_body_us") is None:
                continue
            shared = data.get("plans", {}).get(record.get("kernel_spec_id"), {})
            plans[key] = {**shared, **{k: v for k, v in record.items() if k != "native_contract"},
                          "artifact": str(path.relative_to(ROOT))}
    path = EVIDENCE / "vllm-decode-paged-98915-plans.json.gz"
    for length, plan in read_json(path)["forecasts"].items():
        plans[f"decode_paged_kv_{length}"] = {**plan, "artifact": str(path.relative_to(ROOT))}
    return plans


def verification_catalog():
    cases = {}
    for name in MICRO:
        path = ROUNDS / f"{name}.json"
        for r in read_json(path)["contract_comparison"]:
            info = {**r, "artifact": str(path.relative_to(ROOT))}
            if "rms-" in name:
                accuracy = r.get("accuracy", {}).get("native", {})
                outputs = [v for v in accuracy.values() if isinstance(v, dict)] or [accuracy]
                info.update(matches_strategy=True, native_numeric_ok=all(v.get("outside_tolerance") == 0 for v in outputs),
                            lowering="scripts/vllm_rms_probe.py: schedule / scripts/vllm_fused_rms_probe.py")
            cases[r["case_id"]] = info
    for name in GEMMS:
        path = EVIDENCE / f"{name}-comparison.json"
        for r in read_json(path)["cases"]:
            cases[r["id"]] = {**r, "P_us": r["predicted_us"], "C_us": r["candidate_us"],
                              "N_us": r["native_us"], "numeric_ok": r["torch_defaults"]["candidate_vs_fp64"]["matches"],
                              "native_numeric_ok": r["torch_defaults"]["native_vs_fp64"]["matches"],
                              "artifact": str(path.relative_to(ROOT))}
    return cases


def nested_parents(rows):
    """Parent indices of complete host intervals on the same thread, independent of GPU time."""
    stack = defaultdict(list)
    parents = []
    for i, e in enumerate(rows):
        frames = stack[e["pid"], e["tid"]]
        stop = e["ts"] + e["dur"]
        while frames and (rows[frames[-1]]["ts"] + rows[frames[-1]]["dur"] < stop - 0.001
                          or rows[frames[-1]]["ts"] + rows[frames[-1]]["dur"] <= e["ts"]):
            frames.pop()
        parents.append(frames[-1] if frames else None)
        frames.append(i)
    return parents


def contained_owners(outer, inner):
    """Find the nearest enclosing host event for each selected event."""
    tagged = sorted([(e["ts"], 0, -e["dur"], i, e) for i, e in enumerate(outer)]
                    + [(e["ts"], 1, -e["dur"], i, e) for i, e in enumerate(inner)], key=lambda x: x[:4])
    stack = defaultdict(list)
    out = {}
    for start, is_inner, neg_duration, i, e in tagged:
        frames = stack[e["pid"], e["tid"]]
        while frames and frames[-1][1] <= start:
            frames.pop()
        if not is_inner:
            frames.append((i, start - neg_duration))
        else:
            for idx, stop in reversed(frames):
                if start - neg_duration <= stop + 0.001:
                    out[i] = idx
                    break
    return out


def args_for(e, keys):
    return {k: e["args"][k] for k in keys if k in e.get("args", {})}


def signature(e):
    return (e["name"], json.dumps(args_for(e, CPU_INPUTS), sort_keys=True, separators=(",", ":")))


def align_cpu_contracts(native_cpu, marked_cpu, markers, marker_inner, calls, native_step, marked_steps, steps_match):
    """Align a whole operator's input-signature sequence within one corresponding execution step."""
    if not steps_match:
        return {}
    # Dispatcher instrumentation introduces an outer ATen record, a dispatch frame,
    # a marker, and then the inner ATen record for the same call. Keep the inner one.
    outer_for_marker = contained_owners(marked_cpu, markers)
    parents = nested_parents(marked_cpu)
    discard = set()
    for j, marker in enumerate(markers):
        outer = outer_for_marker.get(j)
        name = base(calls[marker["name"]][1])
        while outer is not None and marked_cpu[outer]["name"] != name:
            outer = parents[outer]
        if outer is not None:
            discard.add(outer)
    native_groups, marked_groups = defaultdict(list), defaultdict(list)
    marked_step = steps_for(marked_cpu, marked_steps)
    for i, e in enumerate(native_cpu):
        native_groups[native_step.get(i), e["name"]].append(i)
    for i, e in enumerate(marked_cpu):
        if i not in discard:
            marked_groups[marked_step.get(i), e["name"]].append(i)
    result = {}
    for group, left in native_groups.items():
        right = marked_groups.get(group, ())
        if len(left) != len(right):
            continue
        if not all(signature(native_cpu[a]) == signature(marked_cpu[b]) for a,b in zip(left,right)):
            continue
        for a,b in zip(left,right):
            if b in marker_inner:
                key,name,_ = calls[markers[marker_inner[b]]["name"]]
                if base(name) == group[1]:
                    result[a] = key
    return result


def event_order(e):
    return e["ts"], -e["dur"]


def steps_and_requests(events, requests, window):
    steps = sorted((e for e in events if e.get("cat") == "user_annotation" and
                    e.get("name", "").startswith("execute_")), key=event_order)
    request_for_step = {}
    i = -1
    if window == "b1":
        for n, e in enumerate(steps):
            if e["name"].startswith("execute_context_1("):
                i += 1
            if 0 <= i < len(requests):
                request_for_step[n] = requests[i]["id"]
    return steps, request_for_step


def steps_for(events, steps):
    return contained_owners(steps, events)


def raw_alias(raw):
    if not raw or raw.get("writes"):
        return False
    args, out = raw["args"], raw["outputs"]
    return (isinstance(out, dict) and "alias" in out and
            any(isinstance(a, dict) and a.get("alias") == out["alias"] for a in args))


def classify(key, name, p, native, is_view, case, sample_range, opaque, service):
    if is_view:
        return CATEGORY["strategy_match"]
    if not key or p is None or native is None:
        return CATEGORY["insufficient"]
    if case and case.get("matches_strategy") is True and case.get("numeric_ok") is True and case.get("native_numeric_ok") is True:
        if service is not None:
            faster = service["C_us"] < service["N_us"]
        else:
            faster = case["C_us"] is not None and case["C_us"] < case["N_us"]
        if faster and round(case["P_us"],3) == round(p,3):
            return CATEGORY["verified_faster"]
    if sample_range and p > sample_range[-1] and opaque != "collective" and case.get("native_numeric_ok") is not False and native < p:
        return CATEGORY["prediction_refuted"]
    if case and case.get("matches_strategy") is False:
        return CATEGORY["implementation_gap"]
    if opaque is True and sample_range and sample_range[0] <= p <= sample_range[1]:
        return CATEGORY["timing_only"]
    return CATEGORY["insufficient"]


SCHEMA = """
CREATE TABLE symbol(id INTEGER PRIMARY KEY, name TEXT, args BLOB);
CREATE TABLE contract(id INTEGER PRIMARY KEY, key TEXT UNIQUE, raw BLOB, plan BLOB, verification BLOB);
CREATE TABLE summary(data BLOB);
CREATE TABLE service_pair(window TEXT,rank INTEGER,ordinal INTEGER,arm TEXT,role TEXT,c_us REAL,n_us REAL,following_d2d_us REAL,
 PRIMARY KEY(window,rank,ordinal,arm)) WITHOUT ROWID;
CREATE TABLE distribution(window TEXT,rank INTEGER,contract INTEGER,n INTEGER,min_us REAL,q1_us REAL,median_us REAL,q3_us REAL,max_us REAL, PRIMARY KEY(window,rank,contract)) WITHOUT ROWID;
CREATE TABLE event(window TEXT, rank INTEGER, level TEXT, ordinal INTEGER, symbol INTEGER,
 step INTEGER, request_id INTEGER, parent INTEGER, contract INTEGER, category INTEGER,
 predicted_us REAL, native_us REAL, candidate_us REAL, start_us REAL, kind TEXT, source INTEGER,
 device_count INTEGER, host_us REAL, owner INTEGER, inclusive_us REAL, correlation INTEGER, stream INTEGER,
 PRIMARY KEY(window,rank,level,ordinal)) WITHOUT ROWID;
"""


class Writer:
    def __init__(self, db):
        self.db = db
        self.symbols = {}
        self.ids = {}

    def symbol(self, name, args):
        key = (name, json.dumps(args, separators=(",", ":"), sort_keys=True))
        if key not in self.symbols:
            index = len(self.symbols) + 1
            self.symbols[key] = index
            self.db.execute("INSERT INTO symbol VALUES (?,?,?)", (index, name, pack(args)))
        return self.symbols[key]

    def contracts(self, raw, plans, cases):
        for i, key in enumerate(sorted(raw.keys() | plans.keys() | cases.keys()), 1):
            self.ids[key] = i
            self.db.execute("INSERT INTO contract VALUES (?,?,?,?,?)",
                            (i, key, pack(raw.get(key)), pack(plans.get(key)), pack(cases.get(key))))

    def events(self, window, rank, level, rows):
        self.db.executemany("INSERT INTO event VALUES (" + ",".join("?" for _ in range(22)) + ")",
                            ((window, rank, level, i, *row) for i, row in enumerate(rows, 1)))


def device_measure(events):
    if events:
        return round(union_us((e["ts"], e["ts"] + e["dur"]) for e in events), 6)


def capture_window(writer, window, rank, native, tagged, eager_templates, calls,
                   raw, plans, cases, regions, requests, distribution, service_runs):
    markers = sorted((e for e in tagged if e.get("name") in calls["marked"] and e.get("cat") == "user_annotation"),
                     key=event_order)
    cpu = sorted((e for e in native if e.get("cat") == "cpu_op"), key=event_order)
    tagged_cpu = sorted((e for e in tagged if e.get("cat") == "cpu_op"), key=event_order)
    devices = sorted((e for e in native if e.get("cat") in DEVICE_CATEGORIES and e.get("ph") == "X"), key=event_order)
    runtime = [e for e in native if e.get("cat") in RUNTIME and e.get("ph") == "X"]
    native_steps, request = steps_and_requests(native, requests, window)
    marked_steps, marked_req = steps_and_requests(tagged, requests, window)
    cpu_step, rt_step = steps_for(cpu, native_steps), steps_for(runtime, native_steps)
    rt_cpu = contained_owners(cpu, runtime)
    rt_by_id = {e["args"]["correlation"]: i for i, e in enumerate(runtime) if "correlation" in e["args"]}
    parents = nested_parents(cpu)
    marker_parent = nested_parents(markers)
    marked_step = steps_for(markers, marked_steps)
    marked_owners, _ = launch_owners(tagged, calls["marked"])
    marked_members = defaultdict(list)
    for e in tagged:
        if e.get("cat") in DEVICE_CATEGORIES:
            m = marked_owners.get(e["args"].get("correlation"))
            if m:
                marked_members[m].append(e)
    member_markers = {m for m in marked_members}
    for m in list(member_markers):
        while (m := calls["marked"][m][2]):
            member_markers.add(m)
    marker_for_inner = contained_owners(markers, tagged_cpu)
    observed_keys = defaultdict(set)
    for i, j in marker_for_inner.items():
        m = markers[j]["name"]
        key, op, _ = calls["marked"][m]
        if base(op) == tagged_cpu[i]["name"]:
            observed_keys[signature(tagged_cpu[i])].add(key)

    aligned_cpu = align_cpu_contracts(cpu, tagged_cpu, markers, marker_for_inner, calls["marked"], cpu_step,
                                      marked_steps, [e["name"] for e in native_steps] == [e["name"] for e in marked_steps])
    direct = transfer_markers(tagged, native, marked_owners)
    graph, graph_calls, graph_stats = match_decode_graphs(native, eager_templates, calls["eager"], launch_owners)
    region_keys = {(stream, ts): (i, region) for i, region in enumerate(regions) for stream, ts in region["members"]}
    call_rows = []
    for i, e in enumerate(cpu):
        keys = observed_keys.get(signature(e), ())
        key = aligned_cpu.get(i)
        source = 7 if key else 0
        if key is None and len(keys) == 1:
            key, source = next(iter(keys)), 6
        call_rows.append({"name": e["name"], "ts": e["ts"], "host": e["dur"], "step": cpu_step.get(i),
                          "kind": "cpu_op", "key": key, "source": source, "parent": parents[i],
                          "args": args_for(e, CPU_INPUTS), "members": [], "correlation": e.get("args", {}).get("External id")})
    synthetic = {}
    device_owner = []
    device_step = []
    def add_region(marker, key, name, source, step, host, e):
        if marker not in synthetic:
            synthetic[marker] = len(call_rows)
            call_rows.append({"name": name, "ts": e["ts"], "host": None, "step": step, "kind": "device_region",
                              "key": key, "source": source, "parent": host, "args": {}, "members": [],
                              "correlation": e["args"].get("correlation")})
        return synthetic[marker]
    def add_graph(marker, step, host, e):
        key, name, parent = graph_calls[marker]
        if marker in synthetic:
            return synthetic[marker]
        parent_index = add_graph(parent, step, host, e) if parent else host
        return add_region(marker, key, name, 2, step, parent_index, e)
    for i, e in enumerate(devices):
        a = e["args"]
        ri = rt_by_id.get(a.get("correlation"))
        step, host = rt_step.get(ri), rt_cpu.get(ri)
        stream = a.get("stream", e["tid"])
        region = region_keys.get((stream, e["ts"]))
        if region:
            index, r = region
            host = add_region(("region", index), r["key"], r["family"], 3, step, host, e)
        elif id(e) in direct:
            marker = direct[id(e)]
            key, name, _ = calls["marked"][marker]
            ancestor = host
            while ancestor is not None and cpu[ancestor]["name"] != base(name):
                ancestor = parents[ancestor]
            if ancestor is not None:
                host = ancestor
                call_rows[host].update(key=key, source=1)
            else:
                host = add_region(marker, key, name, 1, step, host, e)
        elif id(e) in graph:
            host = add_graph(graph[id(e)], step, host, e)
        elif ri is not None and "graphlaunch" in runtime[ri]["name"].lower():
            # The replay wrapper is not the logical operator that owns an unlabelled graph kernel.
            host = None
        if host is not None:
            call_rows[host]["members"].append(i)
        device_owner.append(host)
        device_step.append(step)
    descendant_members = defaultdict(list)
    for i, row in enumerate(call_rows):
        if row["members"]:
            parent = row["parent"]
            while parent is not None:
                descendant_members[parent].extend(row["members"])
                parent = call_rows[parent]["parent"]
    origin = min(e["ts"] for e in [*cpu, *devices, *native_steps])
    tagged_origin = min(e["ts"] for e in [*tagged_cpu, *markers, *marked_steps])
    order = sorted(range(len(call_rows)), key=lambda i: (call_rows[i]["ts"], i))
    ordinal = {idx: n for n, idx in enumerate(order, 1)}
    def operator_records():
        for idx in order:
            r = call_rows[idx]
            key = r["key"]
            plan, case = plans.get(key, {}), cases.get(key, {})
            p = plan.get("device_body_us")
            exclusive = [devices[i] for i in r["members"]]
            inclusive = [*exclusive, *(devices[i] for i in descendant_members.get(idx, ()))]
            cost = device_measure(exclusive)
            view = base(r["name"]) in ALIAS_VIEWS and raw_alias(raw.get(key)) and not inclusive and p == 0
            if view:
                cost = 0.0
            closed = bool(exclusive) and all("mcblas__" in e["name"].lower() or "b16gemvt" in e["name"].lower() for e in exclusive)
            if any("mccl" in e["name"].lower() for e in exclusive):
                closed = "collective"
            # Never compare a whole-operation prediction with a parent's residual exclusive launches.
            comparable = not descendant_members.get(idx) and (view or r["source"] in (1, 2, 3))
            pair_p = p if comparable else None
            service = None
            if len(exclusive) == 1 and not descendant_members.get(idx):
                e = exclusive[0]
                spot = (e["args"].get("stream",e["tid"]),e["ts"])
                for arm, arm_results in service_runs.items():
                    observed = arm_results.get(spot)
                    if observed:
                        writer.db.execute("INSERT INTO service_pair VALUES (?,?,?,?,?,?,?,?)",
                                          (window,rank,ordinal[idx],arm,observed["role"],observed["C_us"],
                                           observed["N_us"],observed["following_d2d_us"]))
                        # RMS-only replacement retains other native operators.
                        if service is None:
                            service = observed
            cat = classify(key, r["name"], pair_p, cost, view, case, distribution.get(key), closed, service)
            yield (writer.symbol(r["name"], r["args"]), r["step"], request.get(r["step"]),
                   ordinal.get(r["parent"]), writer.ids.get(key), cat, pair_p, cost,
                   service["C_us"] if service else case.get("C_us"), r["ts"] - origin, r["kind"], r["source"], len(exclusive),
                   r["host"], None, device_measure(inclusive) if inclusive else cost, r["correlation"], None)
    writer.events(window, rank, "operator", operator_records())
    def device_records():
        for i, e in enumerate(devices):
            owner, step = device_owner[i], device_step[i]
            a = e["args"]
            yield (writer.symbol(e["name"], args_for(e, GEOMETRY)), step, request.get(step), None,
                   writer.ids.get(call_rows[owner]["key"]) if owner is not None else None,
                   CATEGORY["insufficient"], None, e["dur"], None, e["ts"]-origin, e["cat"], 5, 1,
                   None, ordinal.get(owner), e["dur"], a.get("correlation"), a.get("stream", e["tid"]))
    writer.events(window, rank, "device", device_records())
    def dispatcher_records():
        for i, e in enumerate(markers):
            m = e["name"]
            key, name, parent_marker = calls["marked"][m]
            j = marker_parent[i]
            step = marked_step.get(i)
            p = plans.get(key, {}).get("device_body_us")
            case = cases.get(key, {})
            alias = base(name) in ALIAS_VIEWS and raw_alias(raw.get(key)) and m not in member_markers and p == 0
            yield (writer.symbol(name, {}), step, marked_req.get(step), j+1 if j is not None else None,
                   writer.ids[key], CATEGORY["strategy_match" if alias else "insufficient"], p, None,
                   case.get("C_us"), e["ts"]-tagged_origin, "dispatcher", 4, len(marked_members.get(m, [])),
                   e["dur"], None, None, None, None)
    writer.events(window, rank, "dispatcher", dispatcher_records())
    return dict(window=window, rank=rank, trace_origin_us=origin, marked_trace_origin_us=tagged_origin, requests=requests, graph_mapping=graph_stats, steps=[
        dict(step=i, annotation=e["name"], host_start_us=round(e["ts"]-origin,3), host_us=e["dur"],
             request_id=request.get(i)) for i,e in enumerate(native_steps)],
        levels=dict(operator=len(order), device=len(devices), dispatcher=len(markers)),
        unmatched_device_owners=device_owner.count(None))


def main():
    dirs = {k: EVIDENCE / f"{CAMPAIGN}-{k}-kineto" for k in ("native", "marked", "eager")}
    calls, raw = catalog_contracts()
    plans, cases = forecast_catalog(), verification_catalog()
    mrope_path = EVIDENCE / "vllm-mrope-98913-plans.json.gz"
    for row in read_json(mrope_path)["cases"]:
        key = f"mrope_{row['family']}_{row['tokens']}"
        plans[key] = dict(contract=row["contract"], device_body_us=row["P_us"], optimal_us=row["P_stream"],
                          selected={k:row[k] for k in ("dag", "strategy", "stages", "launches")},
                          body_scope=row["scope"], artifact=str(mrope_path.relative_to(ROOT)))
    mrope_comparison = ROUNDS / "vllm-mrope-98913.json"
    for row in read_json(mrope_comparison)["contract_comparison"]:
        if row["positions"] == "text":
            key = f"mrope_{row['family']}_{row['tokens']}"
            cases[key] = {**row, "artifact": str(mrope_comparison.relative_to(ROOT))}
    services = defaultdict(dict)
    for arm in ("rms", "combined"):
        run = read_json(EVIDENCE / f"{CAMPAIGN}-{arm}-realized.json.gz")
        for window, w in run["windows"].items():
            by_position = {}
            for raw_pair in w["matched_replacements"]:
                r = dict(zip(run["columns"],raw_pair))
                by_position[r["stream"],r["native_ts"]] = dict(role=r["role"],N_us=r["native_us"],
                    C_us=r["candidate_kernel_us"]+r["following_d2d_us"], following_d2d_us=r["following_d2d_us"])
            services[window][arm] = by_position
    regions = operation_regions(EVIDENCE)
    replay = read_json(EVIDENCE / f"{CAMPAIGN}-replay/summary.json.gz")["windows"]
    work = DATABASE.with_suffix(".building")
    if work.exists():
        work.unlink()
    db = sqlite3.connect(work)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.executescript(SCHEMA)
    writer = Writer(db)
    writer.contracts(raw, plans, cases)
    windows = []
    for rank in (0,1):
        templates = []
        for eager_path in sorted(dirs["eager"].glob(f"windows/*/*_rank{rank}.*pt.trace.json.gz")):
            events = read_json(eager_path)["traceEvents"]
            templates.extend(step_sequences(events, calls["eager"], launch_owners))
        for batch in ("b1","b2","b4"):
            path, native = trace(dirs["native"], batch, rank)
            marked_path, tagged = trace(dirs["marked"], batch, rank)
            records = [json.loads(line) for line in (path.parent / f"{batch}.jsonl").read_text().splitlines()]
            requests = [{k:r[k] for k in ("id","prompt_tokens","completion_tokens","request_start_s","request_end_s")} for r in records]
            replay_key = next(k for k in replay if f"-{batch}-" in k and f"_rank{rank}." in k)
            ranges = {}
            for key, r in replay[replay_key]["signatures"].items():
                v = r["native_samples_us"]
                if len(v) >= 2:
                    q = quantiles(v, n=4, method="inclusive")
                    ranges[key] = (q[0],q[2],max(v))
                    if key in writer.ids:
                        db.execute("INSERT INTO distribution VALUES (?,?,?,?,?,?,?,?,?)",
                                   (batch,rank,writer.ids[key],len(v),min(v),q[0],q[1],q[2],max(v)))
            w = capture_window(writer, batch, rank, native, tagged, templates, calls, raw, plans, cases,
                               regions.get(f"{batch}/rank{rank}", []), requests, ranges, services[f"{batch}/rank{rank}"])
            w.update(native_trace=str(path.relative_to(ROOT)), marked_trace=str(marked_path.relative_to(ROOT)),
                     request_scope=("两道请求先后完成，按两个 prefill 开始标记归属随后各执行步。主机采样窗口也含执行步外的调用。"
                                    if batch == "b1" else "窗口包含这些已完成请求的整批运行。并发步只有批级归属，不能逐调用分摊到题目。"))
            windows.append(w)
            db.commit()
            print(batch, rank, w["levels"], flush=True)
            del native, tagged
    db.executescript("""
    CREATE INDEX lookup_children ON event(window,rank,level,parent) WHERE parent IS NOT NULL;
    CREATE INDEX lookup_devices ON event(window,rank,level,owner) WHERE owner IS NOT NULL;
    CREATE INDEX lookup_category ON event(window,rank,level,category);
    """)
    def statistics(window=None, rank=None):
        scope = " AND window=? AND rank=?" if window is not None else ""
        location = (window, rank) if window is not None else ()
        result = {}
        for level in LEVELS:
            where = " FROM event WHERE level=?" + scope
            params = (level, *location)
            c = dict(db.execute("SELECT category,count(*)" + where + " GROUP BY category", params))
            total = sum(c.values())
            diff = [r[0] for r in db.execute(
                "SELECT abs(predicted_us-native_us)" + where + " AND category=?",
                (*params, CATEGORY["prediction_refuted"]))]
            pairs, with_cost = db.execute(
                "SELECT count(CASE WHEN predicted_us IS NOT NULL AND native_us IS NOT NULL THEN 1 END),"
                "count(CASE WHEN native_us>0 THEN 1 END)" + where, params).fetchone()
            result[level] = dict(total=total, paired_times=pairs, positive_native_times=with_cost,
                categories={k: {"count": c.get(idx,0), "percent": 100*c.get(idx,0)/total}
                            for k,idx in CATEGORY.items()},
                refuted_errors={"count": len(diff),"median_abs_us": median(diff) if diff else None,
                                "max_abs_us": max(diff, default=None),"mean_abs_us": mean(diff) if diff else None})
        return result
    counts = statistics()
    for w in windows:
        w["counts"] = statistics(w["window"],w["rank"])
    info = dict(windows=windows, categories=CATEGORIES, levels=LEVELS, counts=counts,
                scope="既有 vLLM 代表性采样的 B1、B2、B4 各两个 TP rank。每个层次从该窗口第一个到最后一个事件按起始时间列出。原生与标记运行有各自时钟。250 题性能运行没有全程算子轨迹。",
                accounting="operator 含父包装器及已识别设备区段，device 数每个实际核或内存活动一次，dispatcher 数独立标记运行中的调用。分母分别计，跨 rank 计物理发生次数。未归因设备活动在 device 中保留。",
                classification="已反证指至少两个同契约同窗口设备样本的最大值仍低于 P；通信到达等待不用于此判据。时间接近使用已识别闭源矩阵核实测分布的中间 50%。策略一致须另有结构证据。实作快于原生优先依据同服务已匹配设备区段（含尾随拷贝），其次为同精度单算子配对实验；每项详情列出依据和原始时间。实现偏离只说明已知实作与选中策略不同。"
                ,input_scope="输出张量的形状、精度、步长、别名来自 Dispatcher 契约。设备张量的元素值通常未采集。原生主机输入可在 measurement.kineto_args 查看。")
    db.execute("INSERT INTO summary VALUES (?)", (pack(info),))
    db.commit()
    db.close()
    work.replace(DATABASE)
    print(DATABASE, DATABASE.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
