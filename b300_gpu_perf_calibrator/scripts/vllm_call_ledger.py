"""Read the local chronological C550 operator ledger built from saved Kineto traces."""

import json
import sqlite3
import zlib
from contextlib import closing
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "build/operator_evidence/vllm-call-ledger-98923.sqlite"
LEVELS = {
    "operator": "原生 CPU 算子和可归因的设备算子",
    "device": "原生设备活动（逐核、拷贝、置零）",
    "dispatcher": "标记运行的 Dispatcher 调用（独立采集）",
}
CATEGORIES = {
    "strategy_match": "已核对原生策略",
    "verified_faster": "忠实实作通过精度对照且快于配对原生",
    "timing_only": "闭源核时间落在实测四分位区间，策略未知",
    "prediction_refuted": "原生已实现更低时间",
    "implementation_gap": "已有实作与选中策略不同",
    "insufficient": "证据不足",
}
SOURCES = {
    0: "原生 Kineto 主机事件",
    1: "原生运行与标记运行的完整流序列、调用几何匹配",
    2: "原生 Graph Replay 与禁图运行的符号序列及几何匹配",
    3: "原生设备区段与已核验的动态契约匹配",
    4: "独立标记运行的 Dispatcher 契约",
    5: "原生 Kineto 设备事件",
    7: "对应执行步内同名 CPU 事件的完整输入签名序列一致，按序恢复标记契约",
    6: "标记运行中同名且输入类型、大小、步长与标量唯一匹配的契约",
}
TIME_LABELS = {
    0: "无同口径对照", 1: "预测低于原生", 2: "预测高于原生", 3: "预测等于原生",
}


def database():
    db = sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def unpack(value):
    return json.loads(zlib.decompress(value)) if value is not None else None


def summary():
    with closing(database()) as db:
        return unpack(db.execute("SELECT data FROM summary").fetchone()[0])


SELECT = """
SELECT e.ordinal, s.name, e.step, e.request_id, e.parent, c.key AS contract_id,
       e.category, e.predicted_us, e.native_us, e.candidate_us, e.start_us,
       e.kind, e.source, e.device_count, e.host_us, e.owner, e.inclusive_us,
       e.correlation, e.symbol, e.stream
FROM event e JOIN symbol s ON e.symbol = s.id
LEFT JOIN contract c ON c.id = e.contract
"""


def occurrence(row):
    item = dict(row)
    item["category"] = list(CATEGORIES)[item["category"]]
    item["source"] = SOURCES[item["source"]]
    delta = None
    if item["predicted_us"] is not None and item["native_us"] is not None:
        delta = round(item["predicted_us"] - item["native_us"], 6)
    item["delta_us"] = delta
    item["abs_delta_us"] = abs(delta) if delta is not None else None
    item["candidate_minus_prediction_us"] = (round(item["candidate_us"]-item["predicted_us"],6)
                                             if item["candidate_us"] is not None and item["predicted_us"] is not None else None)
    item["time_status"] = TIME_LABELS[0 if delta is None else 1 if delta < 0 else 2 if delta > 0 else 3]
    return item


def page(window, rank, level, offset=0, limit=100, category=None, query=None, request_id=None):
    clauses = ["e.window=?", "e.rank=?", "e.level=?"]
    params = [window, int(rank), level]
    if request_id is not None:
        clauses.append("e.request_id=?")
        params.append(int(request_id))
    if category:
        if category not in CATEGORIES:
            return {"rows": [], "total": 0, "offset": int(offset), "limit": int(limit)}
        clauses.append("e.category=?")
        params.append(list(CATEGORIES).index(category))
    if query:
        clauses.append("(instr(lower(s.name),lower(?)) OR c.key=?)")
        params.extend([query, query])
    where = " WHERE " + " AND ".join(clauses)
    with closing(database()) as db:
        count = db.execute("SELECT count(*) FROM (" + SELECT + where + ")", params).fetchone()[0]
        rows = db.execute(SELECT + where + " ORDER BY e.ordinal LIMIT ? OFFSET ?", [*params, int(limit), int(offset)])
        return {"rows": [occurrence(r) for r in rows], "total": count, "offset": int(offset), "limit": int(limit)}


@lru_cache(maxsize=128)
def source_kernel_spec(serialized_contract):
    """Recover the symbolic graph only; the recorded candidate and cost remain in the archive."""
    from perf_modeler.extractor import extract_kernel_spec
    from perf_modeler.extractor.source_reader import read_tensor_function
    from perf_modeler.operator_entry import _apply_precision, _check_outputs
    from perf_modeler.schemas.types import ExecutionMode

    contract = json.loads(serialized_contract)
    function = read_tensor_function(contract["code"])
    spec = extract_kernel_spec(function, contract["inputs"], declared_outputs=contract["outputs"],
                               execution_mode=ExecutionMode.STREAM_AMORTIZED)
    _check_outputs(contract["outputs"], spec.tags["output_contracts"])
    _apply_precision(spec.numerical_contract, contract["precision"])
    return spec.to_dict()


def detail(window, rank, level, ordinal):
    coords = (window, int(rank), level, int(ordinal))
    with closing(database()) as db:
        row = db.execute(SELECT + " WHERE e.window=? AND e.rank=? AND e.level=? AND e.ordinal=?", coords).fetchone()
        if row is None:
            return None
        item = occurrence(row)
        plan, raw, verification = {}, None, None
        if item["contract_id"]:
            meta = db.execute("SELECT raw,plan,verification FROM contract WHERE key=?", (item["contract_id"],)).fetchone()
            raw, plan, verification = map(unpack, meta)
            plan = plan or {}
        args = unpack(db.execute("SELECT args FROM symbol WHERE id=?", (item["symbol"],)).fetchone()[0])
        def related(relationship, other_level):
            sql = SELECT + f" WHERE e.window=? AND e.rank=? AND e.level=? AND e.{relationship}=? ORDER BY e.ordinal"
            return [occurrence(r) for r in db.execute(sql, (*coords[:2], other_level, coords[-1]))]
        distribution = db.execute(
            "SELECT n,min_us,q1_us,median_us,q3_us,max_us FROM distribution d JOIN contract c ON c.id=d.contract "
            "WHERE window=? AND rank=? AND c.key=?", (*coords[:2], item["contract_id"])).fetchone()
        pair_rows = db.execute(
            "SELECT arm,role,c_us,n_us,following_d2d_us FROM service_pair WHERE window=? AND rank=? AND ordinal=? "
            "ORDER BY CASE arm WHEN 'rms' THEN 0 ELSE 1 END", (*coords[:2], coords[-1])) if level == "operator" else []
        service_pairs = [dict(r) for r in pair_rows]
        devices = related("owner", "device") if level == "operator" else []
        children = related("parent", level) if level != "device" else []
        contract = plan.get("contract")
        kernel_spec = plan.get("kernel_spec")
        graph_source = "已归档的历史 KernelSpec" if kernel_spec is not None else None
        if (kernel_spec is None and plan.get("selected") and contract
                and {"code", "inputs", "outputs", "precision"} <= contract.keys()):
            kernel_spec = source_kernel_spec(json.dumps(contract, ensure_ascii=False))
            graph_source = "当前 PyTorch 前端从已存源码、输入输出及精度重建，仅提取计算图"
        return dict(item, raw_contract=raw, contract=contract, kernel_spec=kernel_spec,
                    selected=plan.get("selected"), search=plan.get("search"), verification=verification,
                    measurement=dict(kineto_args=args, host_us=item["host_us"], exclusive_device_us=item["native_us"],
                                     inclusive_device_us=item["inclusive_us"], body_scope=plan.get("body_scope"),
                                     native_window_samples=dict(distribution) if distribution else None,
                                     same_context_replacements=service_pairs,
                                     candidate_scope=(service_pairs[0]["arm"]+" 已匹配服务设备区段"
                                                      if service_pairs else "同契约的独立单算子实测" if item["candidate_us"] is not None else None),
                                     forecast_device_us=plan.get("device_body_us"), forecast_stream_us=plan.get("optimal_us")),
                    devices=devices, children=children,
                    provenance=dict(mapping=item["source"], kernel_spec=graph_source, forecast=plan.get("artifact"), times=plan.get("body_scope"),
                                    phase=plan.get("capture_phase"), forecast_status=plan.get("status")))
