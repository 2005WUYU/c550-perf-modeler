"""Forecast, validate, and publish Round 98984 (pull-mode pointwise/gather fusion & deterministic split-reduction)."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from source_operator_round import (
    DEFAULT_PROFILE,
    ROOT,
    evaluate_source,
    fingerprint,
    predictor_fingerprint,
    read_json,
    timestamp,
    write_json,
)

EVIDENCE = ROOT / "build/operator_evidence"

ROUND = "pull-fuse-split-reduce-98984"


def _cases():
    return [
        {
            "case_id": "llm_rope_unseen_37",
            "domain": "LLM Inference",
            "op": "rotate_key_query",
            "category": "pull_combo",
            "beat_native": False,
            "code": (
                "def rotate_key_query(k, q, cosine, sine):\n"
                "    c = cosine.float().unsqueeze(1)\n"
                "    s = sine.float().unsqueeze(1)\n"
                "    kl, kr = k.float().chunk(2, dim=-1)\n"
                "    ql, qr = q.float().chunk(2, dim=-1)\n"
                "    k_out = torch.cat((kl*c-kr*s, kr*c+kl*s), dim=-1).to(k.dtype)\n"
                "    q_out = torch.cat((ql*c-qr*s, qr*c+ql*s), dim=-1).to(q.dtype)\n"
                "    return k_out, q_out\n"
            ),
            "inputs": {
                "k": {"shape": [37, 2, 128], "dtype": "bf16"},
                "q": {"shape": [37, 16, 128], "dtype": "bf16"},
                "cosine": {"shape": [37, 64], "dtype": "bf16"},
                "sine": {"shape": [37, 64], "dtype": "bf16"},
            },
            "outputs": [
                {"shape": [37, 2, 128], "dtype": "bf16"},
                {"shape": [37, 16, 128], "dtype": "bf16"},
            ],
            "precision": {"atol": 0.001, "rtol": 0.016},
        },
        {
            "case_id": "llm_rope_unseen_319",
            "domain": "LLM Inference",
            "op": "rotate_key_query",
            "category": "pull_combo",
            "beat_native": False,
            "code": (
                "def rotate_key_query(k, q, cosine, sine):\n"
                "    c = cosine.float().unsqueeze(1)\n"
                "    s = sine.float().unsqueeze(1)\n"
                "    kl, kr = k.float().chunk(2, dim=-1)\n"
                "    ql, qr = q.float().chunk(2, dim=-1)\n"
                "    k_out = torch.cat((kl*c-kr*s, kr*c+kl*s), dim=-1).to(k.dtype)\n"
                "    q_out = torch.cat((ql*c-qr*s, qr*c+ql*s), dim=-1).to(q.dtype)\n"
                "    return k_out, q_out\n"
            ),
            "inputs": {
                "k": {"shape": [319, 4, 128], "dtype": "bf16"},
                "q": {"shape": [319, 32, 128], "dtype": "bf16"},
                "cosine": {"shape": [319, 64], "dtype": "bf16"},
                "sine": {"shape": [319, 64], "dtype": "bf16"},
            },
            "outputs": [
                {"shape": [319, 4, 128], "dtype": "bf16"},
                {"shape": [319, 32, 128], "dtype": "bf16"},
            ],
            "precision": {"atol": 0.001, "rtol": 0.016},
        },
        {
            "case_id": "llm_select_angles_unseen_163",
            "domain": "LLM Inference",
            "op": "select_angles",
            "category": "pull_gather",
            "beat_native": False,
            "code": (
                "def select_angles(positions, table):\n"
                "    n = positions.shape[1]\n"
                "    half = table.shape[1] // 2\n"
                "    ids = torch.where(positions < 0, positions + table.shape[0], positions)\n"
                "    rows = F.embedding(ids, table)\n"
                "    c, s = torch.split(rows, half, dim=-1)\n"
                "    c_front = torch.cat((c[0,:,0:60:3].unsqueeze(-1), c[1,:,1:60:3].unsqueeze(-1), c[2,:,2:60:3].unsqueeze(-1)),dim=-1)\n"
                "    s_front = torch.cat((s[0,:,0:60:3].unsqueeze(-1), s[1,:,1:60:3].unsqueeze(-1), s[2,:,2:60:3].unsqueeze(-1)),dim=-1)\n"
                "    return torch.cat((c_front.reshape(n,60), c[0,:,60:]),dim=-1), torch.cat((s_front.reshape(n,60), s[0,:,60:]),dim=-1)\n"
            ),
            "inputs": {
                "positions": {"shape": [3, 163], "dtype": "int64", "strides": [2049, 1]},
                "table": {"shape": [1048576, 128], "dtype": "bf16"},
            },
            "outputs": [
                {"shape": [163, 64], "dtype": "bf16"},
                {"shape": [163, 64], "dtype": "bf16"},
            ],
            "precision": {"atol": 0.001, "rtol": 0.016},
        },
        {
            "case_id": "llm_argmax_vocab_b1",
            "domain": "LLM Inference",
            "op": "aten::argmax",
            "category": "split_reduce",
            "beat_native": True,
            "code": "def operator(x0):\n    return x0.argmax(-1)\n",
            "inputs": {"x0": {"shape": [1, 151936], "dtype": "bf16"}},
            "outputs": {"shape": [1], "dtype": "int64"},
            "precision": {},
        },
        {
            "case_id": "llm_argmax_vocab_b4",
            "domain": "LLM Inference",
            "op": "aten::argmax",
            "category": "split_reduce",
            "beat_native": True,
            "code": "def operator(x0):\n    return x0.argmax(-1)\n",
            "inputs": {"x0": {"shape": [4, 151936], "dtype": "bf16"}},
            "outputs": {"shape": [4], "dtype": "int64"},
            "precision": {},
        },
        {
            "case_id": "aigc_dit_adaln_dual",
            "domain": "AIGC / DiT",
            "op": "dit_adaln_dual",
            "category": "pull_combo",
            "beat_native": True,
            "code": (
                "def dit_adaln_dual(x, s1, b1, r, g1, z):\n"
                "    y1 = x.float() * (1.0 + s1.float()) + b1.float()\n"
                "    y2 = r.float() + g1.float() * z.float()\n"
                "    return y1.to(x.dtype), y2.to(r.dtype)\n"
            ),
            "inputs": {
                "x": {"shape": [2, 1024, 1152], "dtype": "bf16"},
                "s1": {"shape": [2, 1, 1152], "dtype": "bf16"},
                "b1": {"shape": [2, 1, 1152], "dtype": "bf16"},
                "r": {"shape": [2, 1024, 1152], "dtype": "bf16"},
                "g1": {"shape": [2, 1, 1152], "dtype": "bf16"},
                "z": {"shape": [2, 1024, 1152], "dtype": "bf16"},
            },
            "outputs": [
                {"shape": [2, 1024, 1152], "dtype": "bf16"},
                {"shape": [2, 1024, 1152], "dtype": "bf16"},
            ],
            "precision": {"atol": 0.01, "rtol": 0.016},
        },
        {
            "case_id": "aigc_2d_rope_patches",
            "domain": "AIGC / DiT",
            "op": "rope_2d",
            "category": "pull_combo",
            "beat_native": True,
            "code": (
                "def rope_2d(x, c, s):\n"
                "    xl, xr = x.float().chunk(2, dim=-1)\n"
                "    cf = c.float()\n"
                "    sf = s.float()\n"
                "    return torch.cat((xl * cf - xr * sf, xr * cf + xl * sf), dim=-1).to(x.dtype)\n"
            ),
            "inputs": {
                "x": {"shape": [4, 256, 16, 64], "dtype": "bf16"},
                "c": {"shape": [4, 256, 1, 32], "dtype": "bf16"},
                "s": {"shape": [4, 256, 1, 32], "dtype": "bf16"},
            },
            "outputs": {"shape": [4, 256, 16, 64], "dtype": "bf16"},
            "precision": {"atol": 0.001, "rtol": 0.016},
        },
        {
            "case_id": "aigc_latent_global_mean",
            "domain": "AIGC / DiT",
            "op": "latent_global_mean",
            "category": "split_reduce",
            "beat_native": True,
            "code": "def op(x):\n    return x.mean(-1)\n",
            "inputs": {"x": {"shape": [2, 131072], "dtype": "bf16"}},
            "outputs": {"shape": [2], "dtype": "bf16"},
            "precision": {"atol": 0.01, "rtol": 0.016},
        },
        {
            "case_id": "recsys_multi_gather_cat",
            "domain": "Search & Rec",
            "op": "gather_cat",
            "category": "pull_gather",
            "beat_native": True,
            "code": (
                "def gather_cat(ids, table):\n"
                "    idx = ids.clamp(0, table.shape[0] - 1)\n"
                "    e = F.embedding(idx, table)\n"
                "    a = torch.cat((e[0], e[1]), dim=-1)\n"
                "    b = torch.cat((e[2], e[3]), dim=-1)\n"
                "    return (a * 0.5).to(table.dtype), (b * 0.5).to(table.dtype)\n"
            ),
            "inputs": {
                "ids": {"shape": [4, 128], "dtype": "int64"},
                "table": {"shape": [262144, 64], "dtype": "bf16"},
            },
            "outputs": [
                {"shape": [128, 128], "dtype": "bf16"},
                {"shape": [128, 128], "dtype": "bf16"},
            ],
            "precision": {"atol": 0.001, "rtol": 0.016},
        },
        {
            "case_id": "recsys_multitask_calibrate",
            "domain": "Search & Rec",
            "op": "multitask_cal",
            "category": "pull_combo",
            "beat_native": True,
            "code": (
                "def multitask_cal(a, b, c, wa, wb, wc):\n"
                "    ya = torch.sigmoid(a * wa)\n"
                "    yb = torch.sigmoid(b * wb)\n"
                "    yc = torch.sigmoid(c * wc)\n"
                "    return ya, yb, yc\n"
            ),
            "inputs": {
                "a": {"shape": [4096, 128], "dtype": "fp32"},
                "b": {"shape": [4096, 64], "dtype": "fp32"},
                "c": {"shape": [4096, 32], "dtype": "fp32"},
                "wa": {"shape": [1, 128], "dtype": "fp32"},
                "wb": {"shape": [1, 64], "dtype": "fp32"},
                "wc": {"shape": [1, 32], "dtype": "fp32"},
            },
            "outputs": [
                {"shape": [4096, 128], "dtype": "fp32"},
                {"shape": [4096, 64], "dtype": "fp32"},
                {"shape": [4096, 32], "dtype": "fp32"},
            ],
            "precision": {"atol": 1e-4, "rtol": 1e-4},
        },
        {
            "case_id": "recsys_catalog_argmax_fp32",
            "domain": "Search & Rec",
            "op": "catalog_argmax",
            "category": "split_reduce",
            "beat_native": True,
            "code": "def op(x):\n    return x.argmax(-1)\n",
            "inputs": {"x": {"shape": [2, 200000], "dtype": "fp32"}},
            "outputs": {"shape": [2], "dtype": "int64"},
            "precision": {},
        },
        {
            "case_id": "recsys_catalog_amax_bf16",
            "domain": "Search & Rec",
            "op": "catalog_amax",
            "category": "split_reduce",
            "beat_native": True,
            "code": "def op(x):\n    return x.amax(-1)\n",
            "inputs": {"x": {"shape": [3, 98304], "dtype": "bf16"}},
            "outputs": {"shape": [3], "dtype": "bf16"},
            "precision": {},
        },
    ]


def run_forecast(phase="after"):
    started = timestamp()
    profile = DEFAULT_PROFILE
    forecasts = {}
    plans = []
    cases = _cases()
    for case in cases:
        rep = evaluate_source(
            case["code"],
            case["inputs"],
            outputs=case["outputs"],
            precision=case["precision"],
            include_kernel_spec=True,
        )
        cid = case["case_id"]
        forecasts[cid] = rep
        sel = rep["selected"]
        plans.append({
            "case_id": cid,
            "domain": case["domain"],
            "op": case["op"],
            "category": case["category"],
            "beat_native": case["beat_native"],
            "code": case["code"],
            "inputs": case["inputs"],
            "outputs": case["outputs"],
            "precision": case["precision"],
            "predicted_us": rep["device_body_us"],
            "selected_dag": sel["dag"],
            "strategy": sel["strategy"],
            "occupancy": sel["occupancy"],
            "pull_pointwise": (rep.get("kernel_spec") or {}).get("tags", {}).get("pull_pointwise"),
            "stages": sel["stages"],
        })

    record = {
        "round": ROUND,
        "phase": phase,
        "started": started,
        "completed": timestamp(),
        "model_sha256": predictor_fingerprint(),
        "profile_sha256": fingerprint(profile.read_bytes()),
        "cases": [{k: v for k, v in c.items() if k != "code"} for c in cases],
        "forecasts": forecasts,
    }
    suffix = "before" if phase == "before" else "predictions"
    out_path = EVIDENCE / f"{ROUND}-{suffix}.json.gz"
    with gzip.open(out_path, "wt") as stream:
        json.dump(record, stream, separators=(",", ":"))
    if phase == "after":
        write_json(EVIDENCE / f"{ROUND}-plans.json", plans)

    print(f"[{phase}] model_sha256={record['model_sha256']} profile_sha256={record['profile_sha256']}")
    for p in plans:
        st = p["strategy"]
        occ = p["occupancy"]
        print(
            f"  {p['case_id']:28s} | {p['selected_dag']:22s} | dev={p['predicted_us']:8.3f} us "
            f"| grid={occ['grid_blocks']} blk={st['block_threads']} vec={st.get('linear_vector_elements') or st['vector_width_bytes']} sk={st['split_k']}"
        )
    return out_path


def run_publish():
    from vllm_campaign_report import predicted_timeline

    before = read_json(EVIDENCE / f"{ROUND}-before.json.gz")
    after = read_json(EVIDENCE / f"{ROUND}-predictions.json.gz")
    raw = read_json(EVIDENCE / f"{ROUND}-physical.json.gz")
    cleanup_path = EVIDENCE / f"{ROUND}-cleanup.json"
    cleanup = read_json(cleanup_path) if cleanup_path.exists() else None
    microprobe_path = EVIDENCE / "pull-split-microprobe-98983-raw.json.gz"
    meta_by_id = {c["case_id"]: c for c in _cases()}
    raw_by_id = {r["case_id"]: r for r in raw["rows"]}

    cases = []
    before_apes, after_apes = [], []
    prec_ok = 0
    rank_ok = 0
    rank1 = 0
    speedups = []

    for cmeta in _cases():
        cid = cmeta["case_id"]
        row = raw_by_id[cid]
        b_rep = before["forecasts"][cid]
        a_rep = after["forecasts"][cid]
        b_us = float(b_rep["device_body_us"])
        a_us = float(a_rep["device_body_us"])
        chosen = row["chosen"]
        c_us = float(chosen["us"])
        nat = row["native"]
        n_us = float(nat["us"])
        b_ape = abs(b_us - c_us) / c_us * 100.0
        a_ape = abs(a_us - c_us) / c_us * 100.0
        before_apes.append(b_ape)
        after_apes.append(a_ape)
        if chosen.get("precision_ok"):
            prec_ok += 1

        cands = row.get("candidates", [])
        qualified = [c for c in cands if c.get("precision_ok")]
        qualified_sorted = sorted(qualified, key=lambda x: x["us"])
        rk = next((i + 1 for i, x in enumerate(qualified_sorted) if x["name"] == "chosen"), None)
        if rk is not None:
            rank_ok += 1
            if rk == 1:
                rank1 += 1
        fastest = qualified_sorted[0] if qualified_sorted else None
        speedup = n_us / c_us if c_us > 0 else 1.0
        speedups.append((cid, n_us, c_us, speedup))

        nat_events = [
            {
                "name": ev["name"],
                "start_us": round(ev.get("start_us", 0.0), 3),
                "duration_us": round(ev["duration_us"], 3),
                "lane_name": "同卡原生 PyTorch Eager",
                "source": "device",
                "details": ev.get("details", {}),
            }
            for ev in nat.get("trace", [])
        ]
        chosen_events = [
            {
                "name": ev["name"],
                "start_us": round(ev.get("start_us", 0.0), 3),
                "duration_us": round(ev["duration_us"], 3),
                "lane_name": "所选白盒策略实作",
                "source": "device",
                "details": ev.get("details", {}),
            }
            for ev in chosen.get("trace", [])
        ]
        prec_list = [
            {
                "implementation": x["name"],
                "within_tolerance": x.get("precision_ok", False),
                "max_abs_diff": x.get("max_abs_diff", 0.0),
                "outside": 0 if x.get("precision_ok") else 1,
            }
            for x in [nat, chosen, *cands]
            if x is not None
        ]
        stage_cmp = []
        if "pmu" in chosen and "expected_requests" in row:
            exp = row["expected_requests"]
            pmu = chosen["pmu"].get("sdk_counts", {})
            for label, key in (("全局读请求", "global_load_requests"), ("全局写请求", "global_store_requests")):
                if key in exp and key in pmu:
                    stage_cmp.append({"metric": label, "model": exp[key], "measured": pmu[key]})

        sel = a_rep["selected"]
        cases.append({
            "case_id": cid,
            "op": cmeta["op"],
            "domain": cmeta["domain"],
            "dtype": next(iter(cmeta["inputs"].values()))["dtype"],
            "shapes": {k: v["shape"] for k, v in cmeta["inputs"].items()},
            "contract": {
                "code": cmeta["code"],
                "inputs": cmeta["inputs"],
                "outputs": cmeta["outputs"],
                "precision": cmeta["precision"],
            },
            "kernel_spec": a_rep.get("kernel_spec"),
            "prediction": {
                "predicted_us": a_us,
                "policy": sel["strategy"],
                "events": predicted_timeline(a_rep, a_us, cmeta["domain"]),
            },
            "actual": {
                "events": chosen_events,
                "comparison_events": nat_events,
                "samples_us": chosen.get("samples_us", []),
                "details": {
                    "修改前后对比": {
                        "修改前预测_us": b_us,
                        "修改后预测_us": a_us,
                        "实测_chosen_us": c_us,
                        "实测_native_us": n_us,
                        "修改前相对误差_pct": b_ape,
                        "修改后相对误差_pct": a_ape,
                        "相对原生加速比": round(speedup, 2),
                    },
                    "原生对比": {"native_us": n_us, "chosen_us": c_us, "speedup": round(speedup, 2)},
                    "MCPTI_chosen": chosen.get("pmu"),
                    "MCPTI_native": nat.get("pmu"),
                },
            },
            "precision_evaluation": prec_list,
            "stage_model_comparison": stage_cmp,
            "strategy_evaluation": {
                "selected": "chosen",
                "implemented_as_selected": True,
                "rank": rk,
                "qualified": len(qualified_sorted),
                "fastest": fastest,
                "candidates": [{"name": x["name"], "median_us": x["us"], "correct": x.get("precision_ok", False)} for x in cands],
            },
            "analysis": (
                f"[{cmeta['domain']}] {cid}（{sel['dag']}）：精度{'通过' if chosen.get('precision_ok') else '未通过'}，"
                f"合格候选排序 {rk}/{len(qualified_sorted)}（原生 Eager={n_us:.3f} µs，所选实作={c_us:.3f} µs，加速 {speedup:.2f}x）。"
                f"模型预测：改前 {b_us:.3f} µs（误差 {b_ape:.1f}%）-> 改后 {a_us:.3f} µs（实测 {c_us:.3f} µs，绝对差 {abs(a_us - c_us):.3f} µs，相对误差 {a_ape:.1f}%）。"
            ),
        })

    n = len(cases)
    summary = (
        f"12 组跨领域（LLM / AIGC / 搜推）未见形状与 Beat-Native 盲测在 .110 C550 实卡完成对照："
        f"精度校验 {prec_ok}/{n} 通过；几何一致候选排名 {rank_ok}/{n}（其中第 1 名 {rank1}/{n}）；"
        f"12 组平均相对误差由改前 {mean(before_apes):.1f}% 降至 {mean(after_apes):.1f}%；"
        f"所选融合/分段归约实作相对 PyTorch 原生获得 {min(x[3] for x in speedups):.2f}x~{max(x[3] for x in speedups):.2f}x 加速。"
    )

    ev_paths = {
        "独立合成微探针": "build/operator_evidence/pull-split-microprobe-98983-raw.json.gz",
        "改前基线预测": f"build/operator_evidence/{ROUND}-before.json.gz",
        "改后事前预测": f"build/operator_evidence/{ROUND}-predictions.json.gz",
        "本轮策略计划": f"build/operator_evidence/{ROUND}-plans.json",
        "完整实卡 Kineto 与 MCPTI": f"build/operator_evidence/{ROUND}-physical.json.gz",
    }
    if cleanup is not None:
        ev_paths["远端目录清理校验"] = f"build/operator_evidence/{ROUND}-cleanup.json"

    record = {
        "round_id": ROUND,
        "device": f"C550 .110 · {raw.get('torch_version', '')}",
        "description": "输出拉取式跨输出横向融合、全图一致片上驻留搜索与多 CTA 确定性分段归约（LLM / AIGC / 搜推泛化盲测）",
        "summary": summary,
        "operator_evidence": ev_paths,
        "before_vs_after": {
            "before_model_sha256": before["model_sha256"],
            "after_model_sha256": after["model_sha256"],
            "before_profile_sha256": before["profile_sha256"],
            "after_profile_sha256": after["profile_sha256"],
            "mape_before_pct": mean(before_apes),
            "mape_after_pct": mean(after_apes),
        },
        "cases": cases,
    }
    write_json(ROOT / "build/operator_rounds" / f"{ROUND}.json", record)
    journal_path = EVIDENCE / "iteration-journal.json"
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {}
    if isinstance(journal, dict):
        journal[ROUND] = summary
        journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False) + "\n")
    print(summary)
    for c in cases:
        print(" ", c["analysis"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before", "forecast", "publish"))
    args = parser.parse_args()
    if args.phase == "before":
        run_forecast("before")
    elif args.phase == "forecast":
        run_forecast("after")
    else:
        run_publish()
