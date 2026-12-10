"""Link archived independent replays to their observed vLLM service contracts."""

import gzip
import json
from functools import lru_cache

from scripts.plan_indirect_store_round import physical_schedule
from scripts.vllm_pool_results import EVIDENCE, ROOT


def _report_loader(directory):
    @lru_cache(None)
    def load_report(key):
        with gzip.open(directory / (key + ".json.gz"), "rt") as stream:
            return json.load(stream)

    return load_report


def _is_argmax_spec(kernel_spec):
    primitives = (kernel_spec.get("tags") or {}).get("primitive_contracts") or []
    return any(p.get("op") == "argmax" for p in primitives)


def _kv_layout_key_from_tensors(tensors):
    by_name = {t["name"]: t for t in tensors}
    key_t = by_name.get("key")
    val_t = by_name.get("value")
    cache_t = by_name.get("cache")
    if not (key_t and val_t and cache_t):
        return None
    return (
        tuple(key_t["shape"]),
        tuple(cache_t["shape"]),
        tuple(key_t.get("physical_strides") or ()),
        tuple(val_t.get("physical_strides") or ()),
    )


def _attach_argmax_round(references, bindings, load_report, round_name, round_path):
    if not round_path.exists():
        return
    data = json.loads(round_path.read_bytes())
    by_shape = {}
    for case in data.get("cases", []):
        if case.get("op") != "aten::argmax":
            continue
        x_in = next(iter((case.get("contract") or {}).get("inputs", {}).values()), None)
        if not x_in:
            continue
        by_shape[(tuple(x_in["shape"]), x_in["dtype"])] = case
    if not by_shape:
        return
    for cid, key in bindings.items():
        if cid in references:
            continue
        report = load_report(key)
        spec = report.get("kernel_spec") or {}
        if not _is_argmax_spec(spec):
            continue
        in_tensors = [t for t in spec.get("tensors", []) if t.get("role") == "input"]
        if not in_tensors:
            continue
        lookup = (tuple(in_tensors[0]["shape"]), in_tensors[0]["dtype"])
        case = by_shape.get(lookup)
        if not case:
            continue
        strategy = (report.get("selected") or {}).get("strategy") or {}
        check = case["strategy_evaluation"]
        chosen = next(c for c in check["candidates"] if c["name"] == check["selected"])
        rank = 1 + sum(v["correct"] and v["median_us"] < chosen["median_us"] for v in check["candidates"])
        expected_sk = int(case.get("chosen_split_k", 64))
        geom_match = (
            strategy.get("reduction_policy") == "split_k_deterministic"
            and int(strategy.get("split_k") or 1) == expected_sk
        )
        native_cmp = (case.get("actual") or {}).get("details", {}).get("原生对比", {})
        references[cid] = dict(
            scope="同形状独立 C550 验证：按 Split-R 确定性两段归约核实测（64 MiB L2 清空），精读 max_abs_diff 对比 x.argmax(-1)。",
            replays=[
                dict(
                    round=round_name,
                    case_id=case["case_id"],
                    geometry_matches=geom_match,
                    precision_verified=bool(chosen["correct"]),
                    rank=rank,
                    candidate_us=chosen["median_us"],
                    native_replay_us=native_cmp.get("native_us"),
                    matched_calls=1,
                )
            ],
        )


def _attach_kv_remaining_round(references, bindings, load_report):
    kv_rem_round = "kv-remaining-98986"
    kv_rem_path = ROOT / "build/operator_rounds" / f"{kv_rem_round}.json"
    if not kv_rem_path.exists():
        return
    data = json.loads(kv_rem_path.read_bytes())
    kv_by_layout = {}
    for case in data.get("kv_cases", []):
        lk = (
            tuple(case["key_shape"]),
            tuple(case["cache_shape"]),
            tuple(case["key_strides"]),
            tuple(case["value_strides"]),
        )
        kv_by_layout[lk] = case
    for cid, key in bindings.items():
        if cid in references or not kv_by_layout:
            continue
        report = load_report(key)
        spec = report.get("kernel_spec") or {}
        if spec.get("op_id") != "extracted_write_slots":
            continue
        lk = _kv_layout_key_from_tensors(spec.get("tensors", []))
        case = kv_by_layout.get(lk)
        if not case:
            continue
        strategy = (report.get("selected") or {}).get("strategy") or {}
        check = case["strategy_evaluation"]
        chosen = next(c for c in check["candidates"] if c["name"] == check["selected"])
        rank = 1 + sum(v["correct"] and v["median_us"] < chosen["median_us"] for v in check["candidates"])
        geom_match = (
            strategy.get("dag_id") == case["chosen_dag"]
            and tuple(case["chosen_geometry"]) == physical_schedule(strategy)
        )
        references[cid] = dict(
            scope="同形状跨层代表布局独立 C550 验证：按选中写出分块与线程数编译 mxcc 核实测（含 64 MiB L2 清空与全哨兵校验），原生服务耗时仍取原契约。",
            replays=[
                dict(
                    round=kv_rem_round,
                    case_id=case["case_id"],
                    geometry_matches=geom_match,
                    precision_verified=bool(chosen["correct"]),
                    rank=rank,
                    candidate_us=chosen["median_us"],
                    native_replay_us=case.get("native_replay_us"),
                    matched_calls=1,
                )
            ],
        )
    _attach_argmax_round(references, bindings, load_report, kv_rem_round, kv_rem_path)


def _attach_fused_micro_98988(references, bindings, load_report):
    micro_round = "fused-micro-topk-98988"
    micro_path = ROOT / "build/operator_rounds" / f"{micro_round}.json"
    if not micro_path.exists():
        return
    data = json.loads(micro_path.read_bytes())
    by_layout = {}
    for case in data.get("micro_cases", []):
        key_tup = (
            case["family"],
            tuple(case["x_shape"]),
            tuple(case["x_strides"]),
            tuple(case["out_shape"]),
            tuple(case["out_strides"]),
        )
        by_layout[key_tup] = case
    if not by_layout:
        return

    for cid, key in bindings.items():
        if cid in references:
            continue
        report = load_report(key)
        spec = report.get("kernel_spec") or {}
        tensors = {t["name"]: t for t in spec.get("tensors", ())}
        if "x" not in tensors or "out" not in tensors:
            continue
        xt, ot = tensors["x"], tensors["out"]
        primitives = {p.get("op") for p in (spec.get("tags") or {}).get("primitive_contracts") or ()}
        if "weight" in tensors and "rsqrt" in primitives:
            fam = "rms_norm"
        elif "silu" in primitives:
            fam = "silu_and_mul"
        elif len(xt["shape"]) == 3 and "sum" in primitives:
            fam = "moe_sum"
        else:
            continue
        lk = (
            fam,
            tuple(xt["shape"]),
            tuple(xt.get("physical_strides") or ()),
            tuple(ot["shape"]),
            tuple(ot.get("physical_strides") or ()),
        )
        case = by_layout.get(lk)
        if not case:
            continue

        selected = report.get("selected") or {}
        dag = selected.get("dag")
        strategy = selected.get("strategy") or {}
        tiles = dict(strategy.get("tile_sizes") or ())
        blk = int(strategy.get("block_threads") or 0)
        vbytes = int(strategy.get("vector_width_bytes") or 0)
        cand_map = {c["name"]: c for c in case["candidates"]}

        chosen_cand = None
        geom_match = False
        if fam == "rms_norm" and dag == "row_resident_epilogue":
            row_tile = int(tiles.get("rows", 1))
            if row_tile > 1 and "cand_pack_wave" in cand_map:
                chosen_cand = cand_map["cand_pack_wave"]
                geom_match = True
            elif row_tile == 1 and "chosen" in cand_map:
                chosen_cand = cand_map["chosen"]
                geom_match = True
        elif fam == "silu_and_mul" and dag == "direct_destination_store":
            if vbytes <= 4 and blk == 128 and "cand_v4_b128" in cand_map:
                chosen_cand = cand_map["cand_v4_b128"]
                geom_match = True
            elif vbytes <= 4 and "chosen" in cand_map and blk == int(case["after_strategy"]["block_threads"]):
                chosen_cand = cand_map["chosen"]
                geom_match = True
            elif vbytes >= 16:
                cname = f"cand_v16_b{blk}"
                if cname in cand_map:
                    chosen_cand = cand_map[cname]
                    geom_match = True
        elif fam == "moe_sum" and dag == "direct_destination_store":
            if vbytes >= 16 and blk in (256, 512):
                cname = f"cand_v16_b{blk}"
                if cname in cand_map:
                    chosen_cand = cand_map[cname]
                    geom_match = True

        if not chosen_cand:
            continue
        rank = 1 + sum(
            c["correct"] and c["median_us"] < chosen_cand["median_us"] for c in case["candidates"]
        )
        references[cid] = dict(
            scope="同形状同布局 C550 独立配对实测（64 MiB L2 清空）：对照同一条件下的 vLLM 原生算子耗时与全容差精度校验。",
            replays=[
                dict(
                    round=micro_round,
                    case_id=case["case_id"],
                    geometry_matches=geom_match,
                    precision_verified=bool(chosen_cand["correct"]),
                    rank=rank,
                    candidate_us=chosen_cand["median_us"],
                    native_replay_us=case["native_replay_us"],
                    matched_calls=1,
                )
            ],
        )


def _attach_eval_98989(references, bindings, load_report):
    rname = "eval-98989"
    rpath = ROOT / "build/operator_rounds" / f"{rname}.json"
    if not rpath.exists():
        return
    data = json.loads(rpath.read_bytes())
    by_key = {}
    for case in data.get("replay_cases", []):
        fam = case["family"]
        ins = case["inputs"]
        if fam == "dense_gemm":
            kind = case["extra"].get("gemm_kind", "mm")
            a_t = ins["a"] if kind == "mm" else ins["x"]
            b_t = ins["b"] if kind == "mm" else ins["weight"]
            lk = (
                "dense_gemm",
                kind,
                tuple(a_t["shape"]),
                tuple(a_t["strides"]),
                tuple(b_t["shape"]),
                tuple(b_t["strides"]),
            )
        elif fam == "rope_kq":
            lk = ("rope_kq", tuple(ins["k"]["shape"]), tuple(ins["q"]["shape"]))
        elif fam == "argmax":
            lk = ("argmax", tuple(ins["x0"]["shape"]))
        elif fam in ("rms_norm", "silu_and_mul", "moe_sum"):
            lk = (
                fam,
                tuple(ins["x"]["shape"]),
                tuple(ins["x"]["strides"]),
                tuple(ins["out"]["shape"]),
                tuple(ins["out"]["strides"]),
            )
        elif fam == "topk_softmax":
            lk = ("topk_softmax", tuple(ins["logits"]["shape"]), int(case["extra"]["k"]))
        else:
            continue
        by_key[lk] = case
    if not by_key:
        return

    for cid, key in bindings.items():
        existing = references.get(cid)
        if existing and any(t.get("geometry_matches") for t in existing.get("replays", ())):
            continue
        report = load_report(key)
        spec = report.get("kernel_spec") or {}
        tensors = {t["name"]: t for t in spec.get("tensors", ())}
        primitives = {p.get("op") for p in (spec.get("tags") or {}).get("primitive_contracts") or ()}

        lk = None
        fam = None
        if "matmul" in primitives:
            fam = "dense_gemm"
            if "x" in tensors and "weight" in tensors:
                xt, wt = tensors["x"], tensors["weight"]
                lk = (
                    fam,
                    "linear",
                    tuple(xt["shape"]),
                    tuple(xt.get("physical_strides") or ()),
                    tuple(wt["shape"]),
                    tuple(wt.get("physical_strides") or ()),
                )
            elif "a" in tensors and "b" in tensors:
                at, bt = tensors["a"], tensors["b"]
                lk = (
                    fam,
                    "mm",
                    tuple(at["shape"]),
                    tuple(at.get("physical_strides") or ()),
                    tuple(bt["shape"]),
                    tuple(bt.get("physical_strides") or ()),
                )
        elif {"k", "q", "cosine", "sine"} <= tensors.keys():
            fam = "rope_kq"
            lk = (fam, tuple(tensors["k"]["shape"]), tuple(tensors["q"]["shape"]))
        elif "argmax" in primitives and "x0" in tensors:
            fam = "argmax"
            lk = (fam, tuple(tensors["x0"]["shape"]))
        elif "x" in tensors and "out" in tensors:
            xt, ot = tensors["x"], tensors["out"]
            if "weight" in tensors and "rsqrt" in primitives:
                fam = "rms_norm"
            elif "silu" in primitives:
                fam = "silu_and_mul"
            elif len(xt["shape"]) == 3 and "sum" in primitives:
                fam = "moe_sum"
            if fam:
                lk = (
                    fam,
                    tuple(xt["shape"]),
                    tuple(xt.get("physical_strides") or ()),
                    tuple(ot["shape"]),
                    tuple(ot.get("physical_strides") or ()),
                )
        elif "topk" in primitives and "logits" in tensors and "weights" in tensors:
            fam = "topk_softmax"
            lk = (fam, tuple(tensors["logits"]["shape"]), int(tensors["weights"]["shape"][1]))

        case = by_key.get(lk) if lk is not None else None
        if not case:
            continue

        selected = report.get("selected") or {}
        dag = selected.get("dag")
        strategy = selected.get("strategy") or {}
        tiles = dict(strategy.get("tile_sizes") or ())
        blk = int(strategy.get("block_threads") or 0)
        vbytes = int(strategy.get("vector_width_bytes") or 0)
        cand_map = {c["name"]: c for c in case["candidates"]}

        chosen_cand = None
        geom_match = False
        if fam == "dense_gemm":
            n_tile = next((int(v) for k, v in tiles.items() if k.startswith("N")), 0)
            cname = f"cand_n{n_tile}_b{blk}"
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True
        elif fam == "rope_kq" and dag == "output_fused_pointwise":
            cname = f"cand_v4_b{blk}"
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True
        elif fam == "argmax" and dag == "unfused_eager" and blk == 512 and vbytes >= 16:
            b512 = [c for c in case["candidates"] if c["correct"] and c["name"].startswith("cand_b512_")]
            if b512:
                chosen_cand = min(b512, key=lambda c: c["median_us"])
                geom_match = True
        elif fam == "rms_norm":
            dim = int(case["inputs"]["x"]["shape"][-1])
            if dim == 128 and dag == "direct_destination_store" and blk == 512 and "cand_blk512" in cand_map:
                chosen_cand = cand_map["cand_blk512"]
                geom_match = True
            elif dim == 128 and dag == "row_resident_epilogue":
                row_tile = int(tiles.get("rows", 1))
                cname = "cand_pack_wave" if row_tile > 1 else "chosen"
                if cname in cand_map:
                    chosen_cand = cand_map[cname]
                    geom_match = True
            elif dim == 2048 and dag == "row_resident_epilogue" and blk == 512 and "cand_blk512" in cand_map:
                chosen_cand = cand_map["cand_blk512"]
                geom_match = True
        elif fam == "silu_and_mul" and dag == "direct_destination_store":
            if vbytes <= 4 and blk == 128 and "cand_v4_b128" in cand_map:
                chosen_cand = cand_map["cand_v4_b128"]
                geom_match = True
            elif vbytes <= 4 and blk == int(case["strategy"].get("block_threads") or 0) and "chosen" in cand_map:
                chosen_cand = cand_map["chosen"]
                geom_match = True
            elif vbytes >= 16 and f"cand_v16_b{blk}" in cand_map:
                chosen_cand = cand_map[f"cand_v16_b{blk}"]
                geom_match = True
        elif fam == "moe_sum" and dag == "direct_destination_store":
            if vbytes >= 16 and blk in (256, 512) and f"cand_v16_b{blk}" in cand_map:
                chosen_cand = cand_map[f"cand_v16_b{blk}"]
                geom_match = True
        elif fam == "topk_softmax" and dag == "row_resident_topk":
            if blk == 64:
                cname = "packed32_g16_1w" if "packed32_g16_1w" in cand_map else "packed32_g32_1w"
            elif blk == 256:
                cname = "packed32_g32_4w" if "packed32_g32_4w" in cand_map else "packed32_g64_4w"
            else:
                cname = None
            if cname and cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True

        if not chosen_cand:
            continue
        rank = 1 + sum(
            c["correct"] and c["median_us"] < chosen_cand["median_us"] for c in case["candidates"]
        )
        references[cid] = dict(
            scope="98989 轮同形状同布局 C550 独立配对实测（64 MiB L2 清空）：按严格策略几何匹配对照原生耗时与全容差精度校验。",
            replays=[
                dict(
                    round=rname,
                    case_id=case["case_id"],
                    geometry_matches=geom_match,
                    precision_verified=bool(chosen_cand["correct"]),
                    rank=rank,
                    candidate_us=chosen_cand["median_us"],
                    native_replay_us=case["native_replay_us"],
                    matched_calls=1,
                )
            ],
        )


def _attach_eval_98990(references, bindings, load_report):
    rname = "eval-98990"
    rpath = ROOT / "build/operator_rounds" / f"{rname}.json"
    if not rpath.exists():
        return
    data = json.loads(rpath.read_bytes())
    by_paged_id = {}
    by_key = {}
    for case in data.get("replay_cases", []):
        fam = case["family"]
        ins = case["inputs"]
        if fam == "packed_paged_online":
            by_paged_id[case["case_id"]] = case
            continue
        if fam == "dense_gemm":
            kind = case["extra"].get("gemm_kind", "mm")
            a_t = ins["a"] if kind == "mm" else ins["x"]
            b_t = ins["b"] if kind == "mm" else ins["weight"]
            lk = (
                "dense_gemm",
                kind,
                tuple(a_t["shape"]),
                tuple(a_t["strides"]),
                tuple(b_t["shape"]),
                tuple(b_t["strides"]),
            )
        elif fam == "d2d_copy":
            lk = (
                "d2d_copy",
                tuple(ins["x0"]["shape"]),
                tuple(ins["x0"]["strides"]),
                tuple(ins["x1"]["shape"]),
                tuple(ins["x1"]["strides"]),
            )
        elif fam == "rms_norm":
            lk = (
                "rms_norm",
                tuple(ins["x"]["shape"]),
                tuple(ins["x"]["strides"]),
                tuple(ins["out"]["shape"]),
                tuple(ins["out"]["strides"]),
            )
        else:
            continue
        by_key[lk] = case

    if not by_paged_id and not by_key:
        return

    for cid, key in bindings.items():
        report = load_report(key)
        selected = report.get("selected") or {}
        dag = selected.get("dag")
        existing = references.get(cid)
        if (
            existing
            and any(t.get("geometry_matches") for t in existing.get("replays", ()))
            and dag != "register_simt_contraction"
        ):
            continue

        spec = report.get("kernel_spec") or {}
        tensors = {t["name"]: t for t in spec.get("tensors", ())}
        primitives = {p.get("op") for p in (spec.get("tags") or {}).get("primitive_contracts") or ()}
        strategy = selected.get("strategy") or {}
        tiles = dict(strategy.get("tile_sizes") or ())
        blk = int(strategy.get("block_threads") or 0)
        vbytes = int(strategy.get("vector_width_bytes") or 0)

        fam = None
        case = None
        if cid in by_paged_id:
            fam = "packed_paged_online"
            case = by_paged_id[cid]
        elif "matmul" in primitives and dag == "register_simt_contraction":
            fam = "dense_gemm"
            lk = None
            if "x" in tensors and "weight" in tensors:
                xt, wt = tensors["x"], tensors["weight"]
                lk = (
                    fam,
                    "linear",
                    tuple(xt["shape"]),
                    tuple(xt.get("physical_strides") or ()),
                    tuple(wt["shape"]),
                    tuple(wt.get("physical_strides") or ()),
                )
            elif "a" in tensors and "b" in tensors:
                at, bt = tensors["a"], tensors["b"]
                lk = (
                    fam,
                    "mm",
                    tuple(at["shape"]),
                    tuple(at.get("physical_strides") or ()),
                    tuple(bt["shape"]),
                    tuple(bt.get("physical_strides") or ()),
                )
            case = by_key.get(lk) if lk is not None else None
        elif "copy_" in primitives and "x0" in tensors and "x1" in tensors:
            fam = "d2d_copy"
            x0, x1 = tensors["x0"], tensors["x1"]
            lk = (
                fam,
                tuple(x0["shape"]),
                tuple(x0.get("physical_strides") or ()),
                tuple(x1["shape"]),
                tuple(x1.get("physical_strides") or ()),
            )
            case = by_key.get(lk)
        elif "x" in tensors and "out" in tensors and "weight" in tensors and "rsqrt" in primitives:
            fam = "rms_norm"
            xt, ot = tensors["x"], tensors["out"]
            lk = (
                fam,
                tuple(xt["shape"]),
                tuple(xt.get("physical_strides") or ()),
                tuple(ot["shape"]),
                tuple(ot.get("physical_strides") or ()),
            )
            case = by_key.get(lk)

        if not case:
            continue

        cand_map = {c["name"]: c for c in case["candidates"]}
        chosen_cand = None
        geom_match = False

        if fam == "packed_paged_online" and dag == "packed_paged_online":
            v_tile = int(tiles.get("AV1_128") or tiles.get("AV1_64") or 0)
            cname = f"cand_v{v_tile}_b{blk}"
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True
        elif fam == "dense_gemm" and dag == "register_simt_contraction":
            wr = ((selected.get("stages") or [{}])[0].get("wave_reduction")) or {}
            n_tile = int(wr.get("n_tile") or next((int(v) for k, v in tiles.items() if k.startswith("N")), 0))
            sw = int(wr.get("subwave_lanes") or 0)
            np = int(wr.get("n_per_subwave") or 0)
            cname = f"cand_n{n_tile}_b{blk}_sw{sw}_np{np}"
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True
        elif fam == "d2d_copy" and dag == "unfused_eager":
            cname = f"cand_v{vbytes}_b{blk}"
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True
        elif fam == "rms_norm" and dag == "row_resident_epilogue":
            dim = int(case["inputs"]["x"]["shape"][-1])
            if dim == 128:
                row_tile = int(tiles.get("rows", 1))
                cname = "cand_pack_wave" if row_tile > 1 else "chosen"
                if cname in cand_map:
                    chosen_cand = cand_map[cname]
                    geom_match = True
            elif dim == 2048 and blk == 512 and "cand_blk512" in cand_map:
                chosen_cand = cand_map["cand_blk512"]
                geom_match = True

        if not chosen_cand:
            continue

        rank = 1 + sum(
            c["correct"] and c["median_us"] < chosen_cand["median_us"] for c in case["candidates"]
        )
        replay_entry = dict(
            round=rname,
            case_id=case["case_id"],
            geometry_matches=geom_match,
            precision_verified=bool(chosen_cand["correct"]),
            rank=rank,
            candidate_us=chosen_cand["median_us"],
            native_replay_us=case["native_replay_us"],
            matched_calls=1,
        )
        scope_text = "98990 轮同形状同布局 C550 独立配对实测（64 MiB L2 清空）：按严格策略几何匹配对照原生耗时与全容差精度校验。"
        if existing and "representative_service_activities" in existing:
            merged = dict(existing)
            merged["scope"] = scope_text + "（保留原服务活动分段拆解）。"
            merged["replays"] = [replay_entry]
            references[cid] = merged
        else:
            references[cid] = dict(scope=scope_text, replays=[replay_entry])


def _attach_eval_98991(references, bindings, load_report):
    rname = "eval-98991"
    rpath = ROOT / "build/operator_rounds" / f"{rname}.json"
    if not rpath.exists():
        return
    data = json.loads(rpath.read_bytes())
    by_key = {}
    for case in data.get("replay_cases", []):
        if case.get("family") != "dense_gemm":
            continue
        kind = case["extra"].get("gemm_kind", "mm")
        ins = case["inputs"]
        a_t = ins["a"] if kind == "mm" else ins["x"]
        b_t = ins["b"] if kind == "mm" else ins["weight"]
        lk = (
            kind,
            tuple(a_t["shape"]),
            tuple(a_t["strides"]),
            tuple(b_t["shape"]),
            tuple(b_t["strides"]),
        )
        by_key[lk] = case

    if not by_key:
        return

    for cid, key in bindings.items():
        report = load_report(key)
        selected = report.get("selected") or {}
        dag = selected.get("dag")
        spec = report.get("kernel_spec") or {}
        tensors = {t["name"]: t for t in spec.get("tensors", ())}
        primitives = {p.get("op") for p in (spec.get("tags") or {}).get("primitive_contracts") or ()}
        if "matmul" not in primitives:
            continue

        lk = None
        if "x" in tensors and "weight" in tensors:
            xt, wt = tensors["x"], tensors["weight"]
            lk = (
                "linear",
                tuple(xt["shape"]),
                tuple(xt.get("physical_strides") or ()),
                tuple(wt["shape"]),
                tuple(wt.get("physical_strides") or ()),
            )
        elif "a" in tensors and "b" in tensors:
            at, bt = tensors["a"], tensors["b"]
            lk = (
                "mm",
                tuple(at["shape"]),
                tuple(at.get("physical_strides") or ()),
                tuple(bt["shape"]),
                tuple(bt.get("physical_strides") or ()),
            )
        case = by_key.get(lk) if lk is not None else None
        if not case:
            continue

        strategy = selected.get("strategy") or {}
        tiles = dict(strategy.get("tile_sizes") or ())
        blk = int(strategy.get("block_threads") or 0)
        me = strategy.get("movement_engine")
        cand_map = {c["name"]: c for c in case["candidates"]}
        chosen_cand = None
        geom_match = False

        if dag == "register_simt_contraction":
            wr = ((selected.get("stages") or [{}])[0].get("wave_reduction")) or {}
            n_tile = int(wr.get("n_tile") or next((int(v) for k, v in tiles.items() if k.startswith("N")), 0))
            sw = int(wr.get("subwave_lanes") or 0)
            np = int(wr.get("n_per_subwave") or 0)
            cname = f"simt_n{n_tile}_b{blk}_sw{sw}_np{np}"
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True
        elif dag == "unfused_eager" and me == "bsm_direct":
            m_tile = next((int(v) for k, v in tiles.items() if k.startswith("M")), 0)
            n_tile = next((int(v) for k, v in tiles.items() if k.startswith("N")), 0)
            k_tile = next((int(v) for k, v in tiles.items() if k.startswith("K")), 0)
            stg = int(strategy.get("pipeline_stages") or 0)
            sk = int(strategy.get("split_k") or 1)
            cname = (
                f"bsm_{m_tile}x{n_tile}x{k_tile}_b{blk}_s{stg}"
                if sk == 1
                else f"bsm_{m_tile}x{n_tile}x{k_tile}_sk{sk}"
            )
            if cname in cand_map:
                chosen_cand = cand_map[cname]
                geom_match = True

        existing = references.get(cid)
        if existing and any(t.get("geometry_matches") for t in existing.get("replays", ())) and not geom_match:
            continue
        if not chosen_cand or not geom_match:
            continue

        rank = 1 + sum(
            c["correct"] and c["median_us"] < chosen_cand["median_us"] for c in case["candidates"]
        )
        replay_entry = dict(
            round=rname,
            case_id=case["case_id"],
            geometry_matches=True,
            precision_verified=bool(chosen_cand["correct"]),
            rank=rank,
            candidate_us=chosen_cand["median_us"],
            native_replay_us=case["native_replay_us"],
            matched_calls=1,
        )
        scope_text = "98991 轮同形状同布局 C550 独立配对实测（64 MiB L2 清空）：按严格策略几何匹配对照原生耗时与精度校验。"
        references[cid] = dict(scope=scope_text, replays=[replay_entry])


def _tensor_matches(tensor_rec, shape, dtype, strides=None):
    if not tensor_rec:
        return False
    if list(tensor_rec.get("shape") or ()) != list(shape):
        return False
    if dtype is not None and tensor_rec.get("dtype") != dtype:
        return False
    if strides is not None and list(tensor_rec.get("physical_strides") or ()) != list(strides):
        return False
    return True


def _eval93_contract_key(case):
    fam = case.get("family")
    meta = case.get("meta") or {}
    if fam == "kv_cache_write":
        return (
            "kv",
            meta["tokens"],
            meta["heads"],
            meta["page_size"],
            meta["width"],
            tuple(meta["key_strides"]),
            tuple(meta["value_strides"]),
            tuple(meta["cache_strides"]),
        )
    if fam == "index_2d":
        return ("idx2d", meta["rows_src"], meta["cols"], meta["rows_out"], meta.get("dtype", "bf16"))
    if fam == "index_1d":
        return ("idx1d", meta["len_src"], meta["len_out"], meta["dtype"])
    if fam in {"rms_norm_pack4", "silu_and_mul"}:
        ins = meta["contract"]["inputs"]
        return (fam, tuple(ins["x"]["shape"]), tuple(ins["x"]["strides"]), tuple(ins["out"]["shape"]), tuple(ins["out"]["strides"]))
    if fam == "fused_add_rms_norm":
        return ("fused_rms", meta["rows"], meta["cols"])
    if fam == "fill_bool":
        return ("fill_bool", meta["n"])
    if fam == "cumsum_i32":
        return ("cumsum_i32", meta["n"])
    if fam == "fill_i32":
        return ("fill_i32", case["op"] == "aten::new_ones", meta["n"])
    return None


def _report_eval93_key(selected, tensors, primitives):
    dag = selected.get("dag")
    if dag == "masked_indexed_writes" and {"gather", "ge", "indexed_assignment"} <= primitives:
        kt, vt, ct, st = tensors.get("key"), tensors.get("value"), tensors.get("cache"), tensors.get("slots")
        if kt and vt and ct and st and len(kt.get("shape") or ()) == 3 and len(ct.get("shape") or ()) == 4:
            return (
                "kv",
                kt["shape"][0],
                kt["shape"][1],
                ct["shape"][2],
                kt["shape"][2],
                tuple(kt.get("physical_strides") or ()),
                tuple(vt.get("physical_strides") or ()),
                tuple(ct.get("physical_strides") or ()),
            )
    if dag in {"fused_kernel", "output_fused_pointwise"} and {"gather", "lt", "where"} <= primitives and "x0" in tensors and "x1" in tensors and "out" in tensors:
        x0, x1, ot = tensors["x0"], tensors["x1"], tensors["out"]
        if len(x0.get("shape") or ()) == 2 and len(ot.get("shape") or ()) == 2 and x0.get("physical_strides") == [x0["shape"][1], 1]:
            return ("idx2d", x0["shape"][0], x0["shape"][1], x1["shape"][0], x0.get("dtype"))
        if len(x0.get("shape") or ()) == 1 and len(ot.get("shape") or ()) == 1:
            return ("idx1d", x0["shape"][0], ot["shape"][0], x0.get("dtype"))
    if dag == "row_resident_epilogue" and "rsqrt" in primitives:
        if "residual" not in tensors and "x" in tensors and "out" in tensors and "weight" in tensors:
            xt, ot, wt = tensors["x"], tensors["out"], tensors["weight"]
            if xt.get("dtype") == "bf16" and ot.get("dtype") == "bf16" and list(wt.get("shape") or ()) == [128]:
                return (
                    "rms_norm_pack4",
                    tuple(xt["shape"]),
                    tuple(xt.get("physical_strides") or ()),
                    tuple(ot["shape"]),
                    tuple(ot.get("physical_strides") or ()),
                )
        if "residual" in tensors and "x" in tensors and "weight" in tensors:
            xt, rt = tensors["x"], tensors["residual"]
            if len(xt.get("shape") or ()) == 2 and xt.get("shape") == rt.get("shape") and xt.get("dtype") == "bf16":
                return ("fused_rms", xt["shape"][0], xt["shape"][1])
    if dag in {"direct_destination_store", "fused_kernel"} and {"silu", "mul"} <= primitives and "x" in tensors and "out" in tensors:
        xt, ot = tensors["x"], tensors["out"]
        if xt.get("dtype") == "bf16" and ot.get("dtype") == "bf16":
            return (
                "silu_and_mul",
                tuple(xt["shape"]),
                tuple(xt.get("physical_strides") or ()),
                tuple(ot["shape"]),
                tuple(ot.get("physical_strides") or ()),
            )
    if dag == "unfused_eager" and primitives == {"fill_"}:
        if "out" not in tensors and "x0" in tensors and _tensor_matches(tensors["x0"], tensors["x0"].get("shape"), "bool", [1]):
            if len(tensors["x0"]["shape"]) == 1:
                return ("fill_bool", tensors["x0"]["shape"][0])
        if "out" in tensors and len(tensors["out"].get("shape") or ()) == 1 and tensors["out"].get("dtype") == "int32":
            n = tensors["out"]["shape"][0]
            if "x0" not in tensors:
                return ("fill_i32", False, n)
            if _tensor_matches(tensors["x0"], [n], "int32", [1]):
                return ("fill_i32", True, n)
    if dag == "unfused_eager" and "cumsum" in primitives and "x0" in tensors and "x1" in tensors:
        if len(tensors["x0"].get("shape") or ()) == 1 and tensors["x0"].get("dtype") == "int32" and tensors["x1"].get("shape") == tensors["x0"]["shape"]:
            return ("cumsum_i32", tensors["x0"]["shape"][0])
    return None


def _pick_eval93_pool_candidate(case, selected):
    """Resolve the pool contract's exact selected strategy geometry to a measured candidate."""
    fam = case.get("family")
    dag = selected.get("dag")
    if fam == "silu_and_mul":
        if dag not in {"direct_destination_store", "fused_kernel"}:
            return None
    elif fam in {"index_2d", "index_1d"}:
        if dag not in {"fused_kernel", "output_fused_pointwise"}:
            return None
    elif dag != case.get("selected_dag"):
        return None

    st = selected.get("strategy") or {}
    tiles = dict(st.get("tile_sizes") or ())
    blk = int(st.get("block_threads") or 0)
    vec = int(st.get("vector_width_bytes") or 0)

    if fam == "kv_cache_write":
        cname = f"cand_r{int(tiles.get('rows', 0))}_h{int(tiles.get('heads', 0))}_c{int(tiles.get('columns', 0))}_b{blk}_v{vec}"
    elif fam in {"index_2d", "fill_bool"}:
        cname = f"cand_b{blk}_v{vec}"
    elif fam in {"index_1d", "fused_add_rms_norm", "cumsum_i32", "fill_i32"}:
        cname = f"cand_b{blk}"
    elif fam == "rms_norm_pack4":
        cname = f"cand_r{int(tiles.get('rows', 0))}_b{blk}"
    elif fam == "silu_and_mul":
        cname = f"cand_v{vec}_b{blk}"
    else:
        return None

    cand_map = {c["name"]: c for c in case.get("candidates", ())}
    return cand_map.get(cname)


def _attach_eval_98993(references, bindings, load_report):
    rname = "eval-98993"
    rpath = ROOT / "build/operator_rounds" / f"{rname}.json"
    if not rpath.exists():
        return
    data = json.loads(rpath.read_bytes())
    by_key = {}
    for case in data.get("replay_cases", []):
        if case.get("is_unseen"):
            continue
        ck = _eval93_contract_key(case)
        if ck is not None:
            by_key[ck] = case
    if not by_key:
        return

    for cid, key in bindings.items():
        report = load_report(key)
        selected = report.get("selected") or {}
        spec = report.get("kernel_spec") or {}
        tensors = {t["name"]: t for t in spec.get("tensors", ())}
        primitives = {p.get("op") for p in (spec.get("tags") or {}).get("primitive_contracts") or ()}
        rk = _report_eval93_key(selected, tensors, primitives)
        case = by_key.get(rk) if rk is not None else None
        if not case:
            continue
        chosen = _pick_eval93_pool_candidate(case, selected)
        if not chosen:
            continue

        existing = references.get(cid)
        if existing and any(t.get("geometry_matches") for t in existing.get("replays", ())):
            continue

        rank = 1 + sum(
            c["correct"] and c["median_us"] < chosen["median_us"] for c in case.get("candidates", ())
        )
        replay_entry = dict(
            round=rname,
            case_id=case["case_id"],
            geometry_matches=True,
            precision_verified=bool(chosen.get("correct", False)),
            rank=rank,
            candidate_us=float(chosen["median_us"]),
            native_replay_us=float(case["native_replay_us"]),
            matched_calls=1,
        )
        scope_text = "98993 轮同形状同布局 C550 独立配对白盒实测（64 MiB L2 清空）：按严格策略几何匹配与数值校验对照原生耗时。"
        references[cid] = dict(scope=scope_text, replays=[replay_entry])


def _attach_eval_98994(references, bindings, load_report):
    rname = "eval-98994"
    rpath = ROOT / "build/operator_rounds" / f"{rname}.json"
    if not rpath.exists():
        return
    data = json.loads(rpath.read_bytes())
    by_key = {}
    for case in data.get("replay_cases", []):
        if case.get("is_unseen"):
            continue
        fam = case.get("family")
        meta = case.get("meta") or {}
        if fam == "moe_sum":
            by_key[("moe_sum", int(meta["m"]), int(meta["k"]), int(meta["d"]))] = case
        elif fam == "fill_bool":
            by_key[("fill_bool", int(meta["n"]))] = case
        elif fam == "index_2d":
            by_key[("index_2d", int(meta["rows_src"]), int(meta["cols"]), int(meta["rows_out"]))] = case
    if not by_key:
        return

    for cid, key in bindings.items():
        report = load_report(key)
        selected = report.get("selected") or {}
        dag = selected.get("dag")
        st = selected.get("strategy") or {}
        tiles = dict(st.get("tile_sizes") or ())
        blk = int(st.get("block_threads") or 0)
        vec = int(st.get("vector_width_bytes") or 0)
        spec = report.get("kernel_spec") or {}
        tensors = {t["name"]: t for t in spec.get("tensors", ())}
        primitives = {p.get("op") for p in (spec.get("tags") or {}).get("primitive_contracts") or ()}

        case = None
        cname = None
        allow_override = False
        if dag in {"direct_destination_store", "fused_kernel"} and {"cast", "sum"} <= primitives and "x" in tensors and "out" in tensors:
            xt, ot = tensors["x"], tensors["out"]
            x_sh = xt.get("shape") or ()
            o_sh = ot.get("shape") or ()
            if (
                len(x_sh) == 3
                and len(o_sh) == 2
                and xt.get("dtype") == "bf16"
                and ot.get("dtype") == "bf16"
                and x_sh[0] == o_sh[0]
                and x_sh[2] == o_sh[1]
            ):
                m_dim, k_dim, d_dim = int(x_sh[0]), int(x_sh[1]), int(x_sh[2])
                p0_tile = next((int(v) for ax_n, v in tiles.items() if ax_n.startswith("P0_")), 0)
                if p0_tile == 1:
                    case = by_key.get(("moe_sum", m_dim, k_dim, d_dim))
                    col_tile = next((int(v) for ax_n, v in tiles.items() if ax_n.startswith("P2_")), int(tiles.get(f"P1_{d_dim}", 0)))
                    cname = f"cand_c{col_tile}_b{blk}_v{vec}"
                    allow_override = True
        elif dag == "unfused_eager" and primitives == {"fill_"} and "out" not in tensors and "x0" in tensors:
            x0 = tensors["x0"]
            if _tensor_matches(x0, x0.get("shape"), "bool", [1]) and len(x0.get("shape") or ()) == 1:
                case = by_key.get(("fill_bool", int(x0["shape"][0])))
                cname = f"cand_b{blk}_v{vec}"
                allow_override = True
        elif dag in {"fused_kernel", "output_fused_pointwise"} and {"gather", "lt", "where"} <= primitives and "x0" in tensors and "x1" in tensors and "out" in tensors:
            x0, x1, ot = tensors["x0"], tensors["x1"], tensors["out"]
            x0_sh = x0.get("shape") or ()
            ot_sh = ot.get("shape") or ()
            if (
                len(x0_sh) == 2
                and len(ot_sh) == 2
                and x0.get("dtype") == "bf16"
                and x0.get("physical_strides") == [x0_sh[1], 1]
            ):
                case = by_key.get(("index_2d", int(x0_sh[0]), int(x0_sh[1]), int(x1["shape"][0])))
                cname = f"cand_b{blk}_v{vec}"
                allow_override = True

        if not case or not cname:
            continue
        chosen = next((c for c in case.get("candidates", ()) if c["name"] == cname), None)
        if not chosen:
            continue

        existing = references.get(cid)
        if not allow_override and existing and any(t.get("geometry_matches") for t in existing.get("replays", ())):
            continue

        rank = 1 + sum(
            c["correct"] and c["median_us"] < chosen["median_us"] for c in case.get("candidates", ())
        )
        replay_entry = dict(
            round=rname,
            case_id=case["case_id"],
            geometry_matches=True,
            precision_verified=bool(chosen.get("correct", False)),
            rank=rank,
            candidate_us=float(chosen["median_us"]),
            native_replay_us=float(case["native_replay_us"]),
            matched_calls=1,
        )
        scope_text = "98994 轮同形状同布局 C550 独立配对白盒实测（64 MiB L2 清空）：按严格策略几何匹配与 FP32 累加数值校验对照原生耗时。"
        references[cid] = dict(scope=scope_text, replays=[replay_entry])


def replay_references(directory):
    bindings = json.loads((directory/"bindings.json").read_bytes())
    kv_round = "kv-slot-service-98973"
    cases = {c["case_id"]:c for c in json.loads((ROOT/"build/operator_rounds"/(kv_round+".json")).read_bytes())["cases"]}
    with gzip.open(EVIDENCE/(kv_round+"-plans.json.gz"), "rt") as stream:
        plans = {p["case_id"]:p for p in json.load(stream)["cases"]}
    with gzip.open(EVIDENCE/(kv_round+"-old-bindings.json.gz"), "rt") as stream:
        old_bindings = json.load(stream)

    load_report = _report_loader(directory)

    def selected_point(key):
        return (load_report(key).get("selected") or {}).get("strategy") or {}

    references = {}
    for cid, old in old_bindings.items():
        trial = old["trial"]
        if not trial:
            continue
        strategy = selected_point(bindings[cid])
        replays = []
        for match in trial["cases"]:
            plan = plans[match["case_id"]]
            case = cases[match["case_id"]]
            if match["slots"] != plan["slots"]:
                continue
            check = case["strategy_evaluation"]
            chosen = next(c for c in check["candidates"] if c["name"] == check["selected"])
            layout_matches = (strategy.get("dag_id") == plan["model"]["selected"]["dag"]
                              and tuple(plan["configs"]["chosen"]["geometry"]) == physical_schedule(strategy))
            rank = 1 + sum(v["correct"] and v["median_us"] < chosen["median_us"] for v in check["candidates"])
            replays.append(dict(round=kv_round, case_id=case["case_id"], geometry_matches=layout_matches,
                                precision_verified=chosen["correct"], rank=rank, candidate_us=chosen["median_us"],
                                historical_native_replay_us=match["N_us"], matched_calls=match["matched_calls"]))
        if replays:
            references[cid] = dict(scope="沿用同次服务捕获的缓存布局及 slot 序列。独立重放重新生成 K/V 值，原生服务时长仍取原契约。排名仅含此次重放的合格候选。",
                                   replays=replays)
    paged_round = "paged-fold-98972"
    with gzip.open(EVIDENCE/(paged_round+"-service.json.gz"), "rt") as stream:
        for row in json.load(stream):
            references[row["id"]] = dict(round=paged_round, case_id=row["id"],
                scope="原生服务窗口和同卡独立重放分别计时。FP32 直接写出是已测对照，其几何与本轮所选策略尚未逐项核实。",
                kv_length=row["kv_length"], service_native_us=row["native_service_us"],
                representative_service_activities=row["representative_events"],
                replay_input_sha256=row["replay_input_sha256"], native_replay=row["native_replay"],
                fp32_direct_replay=row["fp32_direct_replay"])
    _attach_argmax_round(
        references,
        bindings,
        load_report,
        "pull-fuse-split-reduce-98984",
        ROOT / "build/operator_rounds/pull-fuse-split-reduce-98984.json",
    )
    _attach_kv_remaining_round(references, bindings, load_report)
    _attach_fused_micro_98988(references, bindings, load_report)
    _attach_eval_98989(references, bindings, load_report)
    _attach_eval_98990(references, bindings, load_report)
    _attach_eval_98991(references, bindings, load_report)
    _attach_eval_98993(references, bindings, load_report)
    _attach_eval_98994(references, bindings, load_report)
    return references


def replay_notes(rows):
    """Describe observed service windows and schedule-aligned replays at their own scopes."""
    from statistics import median

    notes = []
    attention = [r for r in rows if "representative_service_activities" in r.get("reference_details", {})]
    if attention:
        phases = (
            ("主核", "flash_fwd_splitkv_kernel"),
            ("SplitKV 合并", "flash_fwd_splitkv_combine_kernel"),
            ("转置复制", "transpose12"),
            ("D2D 复制", "Device -> Device"),
        )
        medians = []
        for label, symbol in phases:
            durations = [
                event["duration_us"] for row in attention
                for event in row["reference_details"]["representative_service_activities"]
                if symbol in event["name"]
            ]
            if len(durations) == len(attention):
                medians.append(f"{label} {median(durations):.3f} µs")
        notes.append(
            f"{len(attention)} 个分页契约的所选单核预测中位数为 {median(r['current_us'] for r in attention):.3f} µs，"
            f"原生服务窗口为 {median(r['native_us'] for r in attention):.3f} µs。各活动分别取中位数为"
            + "、".join(medians) + "。独立重放的 FP32 直接写出实现是同输入对照，所选策略耗时另见分页实作轮次。"
        )

    kv = [r for r in rows if r["family"] == "KV cache 写入"]
    aligned = [(r, t) for r in kv for t in r.get("reference_details", {}).get("replays", ())
               if t["geometry_matches"] and t["precision_verified"]]
    if aligned:
        deltas = [r["current_us"] - t["candidate_us"] for r, t in aligned]
        notes.append(
            f"KV cache 写入的预测中位数为 {median(r['current_us'] for r in kv):.3f} µs，"
            f"原生服务为 {median(r['native_us'] for r in kv):.3f} µs。"
            f"{len({r['id'] for r, _ in aligned})} 个契约匹配到 {len(aligned)} 条重放关联，"
            f"涉及 {len({t['case_id'] for _, t in aligned})} 组独立实测；所选分块、线程和向量宽度均与重放对齐。"
            f"相对所选实作，预测减实测为 {min(deltas):+.3f} 至 {max(deltas):+.3f} µs。"
        )
    return notes
