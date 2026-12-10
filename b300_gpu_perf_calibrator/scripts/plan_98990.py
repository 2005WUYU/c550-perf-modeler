"""Freeze pre-execution C550 plans for Iteration Round 98990."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from math import ceil
import multiprocessing

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp


EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "eval-98990"

MM_CODE = (
    "def operator(a, b, out):\n"
    "    return torch.mm(a, b, out=out)"
)

LINEAR_CODE = (
    "def operator(x, weight):\n"
    "    return F.linear(x, weight)"
)

COPY_CODE = (
    "def operator(x0, x1):\n"
    "    return x0.copy_(x1)"
)

RMS_CODE = (
    "def operator(x, out, weight):\n"
    "    f = x.float()\n"
    "    normalized = f * torch.rsqrt((f*f).mean(-1, keepdim=True) + 1e-06)\n"
    "    normalized = normalized.to(weight.dtype) * weight\n"
    "    return out.copy_(normalized.to(x.dtype))"
)


def _paged_contract(b, hq, hkv, d, page, seqlen, num_blocks=38839):
    lines = ["def paged(query, pool, block_table, out):", "    pages = pool.transpose(1, 2)"]
    out_terms = []
    npages = ceil(seqlen / page)
    packed_d = 2 * d
    for bi in range(b):
        lines.append(f"    ids{bi} = block_table[{bi}, :{npages}].long()")
        lines.append(f"    packed{bi} = torch.index_select(pages, 0, ids{bi}).reshape(-1, {hkv}, {packed_d})[:{seqlen}]")
        lines.append(f"    k{bi}, v{bi} = packed{bi}.split({d}, dim=-1)")
        lines.append(f"    k{bi} = k{bi}.transpose(0,1).unsqueeze(0)")
        lines.append(f"    v{bi} = v{bi}.transpose(0,1).unsqueeze(0)")
        lines.append(f"    q{bi} = query[{bi}:{bi + 1}].transpose(0,1).unsqueeze(0)")
        lines.append(f"    ctx{bi} = F.scaled_dot_product_attention(q{bi}, k{bi}, v{bi}, attn_mask=None, is_causal=False, enable_gqa=True)")
        lines.append(f"    out[{bi}:{bi + 1}].copy_(ctx{bi}.squeeze(0).transpose(0,1))")
        out_terms.append(f"out[{bi}:{bi + 1}]")
    lines.append("    return out")
    q_spec = {"shape": [b, hq, d], "dtype": "bf16", "strides": [hq * d, d, 1], "offset_elements": 0}
    pool_spec = {
        "shape": [num_blocks, hkv, page, packed_d],
        "dtype": "bf16",
        "strides": [hkv * page * packed_d, packed_d, hkv * packed_d, 1],
        "offset_elements": 0,
    }
    bt_spec = {"shape": [b, 512], "dtype": "int32", "strides": [512, 1], "offset_elements": 0}
    return {
        "code": "\n".join(lines),
        "inputs": {"query": q_spec, "pool": pool_spec, "block_table": bt_spec, "out": dict(q_spec)},
        "outputs": dict(q_spec),
        "precision": {},
    }


def _mm_contract(m, k, n):
    out_spec = {"shape": [m, n], "dtype": "bf16", "strides": [n, 1], "offset_elements": 0}
    return {
        "code": MM_CODE,
        "inputs": {
            "a": {"shape": [m, k], "dtype": "bf16", "strides": [k, 1], "offset_elements": 0},
            "b": {"shape": [k, n], "dtype": "bf16", "strides": [1, k], "offset_elements": 0},
            "out": dict(out_spec),
        },
        "outputs": [out_spec],
        "precision": {},
    }


def _linear_contract(m, k, n):
    return {
        "code": LINEAR_CODE,
        "inputs": {
            "x": {"shape": [m, k], "dtype": "bf16", "strides": [k, 1], "offset_elements": 0, "alias": 0},
            "weight": {"shape": [n, k], "dtype": "bf16", "strides": [k, 1], "offset_elements": 0, "alias": 1},
        },
        "outputs": [{"shape": [m, n], "dtype": "bf16", "strides": [n, 1], "offset_elements": 0}],
        "precision": {},
    }


def _copy_contract(shape, dtype):
    strides = []
    stride = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    strides.reverse()
    spec = {"shape": list(shape), "dtype": dtype, "strides": strides, "offset_elements": 0}
    return {
        "code": COPY_CODE,
        "inputs": {"x0": dict(spec), "x1": dict(spec)},
        "outputs": [spec],
        "precision": {},
    }


_WORKER_PROFILE = None


def _eval_and_pack_worker(task):
    case_id, family, op, domain, is_unseen, contract, extra = task
    model = evaluate_source(**contract, profile=_WORKER_PROFILE, include_kernel_spec=False)
    selected = model.get("selected") or {}
    sb = (selected.get("stages") or [{}])[0]
    wr = sb.get("wave_reduction") or {}
    return {
        "case_id": case_id,
        "family": family,
        "op": op,
        "domain": domain,
        "is_unseen": is_unseen,
        "contract": contract,
        "predicted_us": model.get("device_body_us"),
        "selected_dag": selected.get("dag"),
        "strategy": selected.get("strategy") or {},
        "service_detail": wr,
        "candidate_graphs": model.get("candidate_graphs") or {},
        **extra,
    }


def build_plans():
    global _WORKER_PROFILE
    _WORKER_PROFILE = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    tasks = []

    # Suite 1: packed_paged_online (38 vLLM decode contracts + 2 unseen holdouts)
    vllm_seqlens = list(range(76, 95)) + list(range(113, 132))
    for sl in vllm_seqlens:
        contract = _paged_contract(1, 16, 2, 128, 16, sl, num_blocks=38839)
        tasks.append((
            f"decode_paged_kv_{sl}",
            "packed_paged_online",
            "vllm::unified_attention_with_output",
            "llm_inference",
            False,
            contract,
            {"b": 1, "hq": 16, "hkv": 2, "d": 128, "page": 16, "seqlen": sl, "num_blocks": 512},
        ))
    paged_unseen = [
        ("paged_recsys_b1_hq8_hkv2_d64_s160", "recsys", 1, 8, 2, 64, 16, 160),
        ("paged_aigc_b1_hq32_hkv8_d128_s256", "aigc_dit", 1, 32, 8, 128, 16, 256),
    ]
    for cid, dom, b, hq, hkv, d, page, sl in paged_unseen:
        contract = _paged_contract(b, hq, hkv, d, page, sl, num_blocks=1024)
        tasks.append((
            cid,
            "packed_paged_online",
            "vllm::unified_attention_with_output",
            dom,
            True,
            contract,
            {"b": b, "hq": hq, "hkv": hkv, "d": d, "page": page, "seqlen": sl, "num_blocks": 1024},
        ))

    # Suite 2: d2d_copy (10 unique vLLM D2D shapes + 2 unseen cross-domain holdouts)
    for m in (1, 56, 59, 70, 75, 86, 112, 142, 186, 281):
        shape = [m, 16, 128]
        tasks.append((
            f"copy_vllm_{m}x16x128",
            "d2d_copy",
            "aten::copy_",
            "llm_inference",
            False,
            _copy_contract(shape, "bf16"),
            {"shape": shape, "dtype": "bf16"},
        ))
    for cid, dom, shape, dt in [
        ("copy_recsys_1024x256_bf16", "recsys", [1024, 256], "bf16"),
        ("copy_aigc_64x32x128_fp16", "aigc_dit", [64, 32, 128], "fp16"),
    ]:
        tasks.append((
            cid,
            "d2d_copy",
            "aten::copy_",
            dom,
            True,
            _copy_contract(shape, dt),
            {"shape": shape, "dtype": dt},
        ))

    # Suite 3: dense_gemm (Hoisted-A register_simt_contraction & small-M GEMMs + 2 unseen holdouts)
    gemm_specs = [
        ("mm_1x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 1, 2048, 2048),
        ("mm_1x2048x2560", "aten::mm.out", "llm_inference", False, "mm", 1, 2048, 2560),
        ("lin_1x2048x128", "aten::linear", "llm_inference", False, "linear", 1, 2048, 128),
        ("mm_2x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 2, 2048, 2048),
        ("mm_2x2048x2560", "aten::mm.out", "llm_inference", False, "mm", 2, 2048, 2560),
        ("mm_4x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 4, 2048, 2048),
        ("mm_4x2048x2560", "aten::mm.out", "llm_inference", False, "mm", 4, 2048, 2560),
        ("mm_8x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 8, 2048, 2048),
        ("lin_2x2048x128", "aten::linear", "llm_inference", False, "linear", 2, 2048, 128),
        ("lin_4x2048x128", "aten::linear", "llm_inference", False, "linear", 4, 2048, 128),
        ("gemm_recsys_4x1024x512", "aten::mm.out", "recsys", True, "mm", 4, 1024, 512),
        ("gemm_aigc_4x3072x3072", "aten::mm.out", "aigc_dit", True, "mm", 4, 3072, 3072),
    ]
    for cid, op, domain, unseen, kind, m, k, n in gemm_specs:
        contract = _mm_contract(m, k, n) if kind == "mm" else _linear_contract(m, k, n)
        tasks.append((
            cid,
            "dense_gemm",
            op,
            domain,
            unseen,
            contract,
            {"gemm_kind": kind, "m": m, "k": k, "n": n},
        ))

    # Suite 4: remaining 9 nonzero-call _C::rms_norm shapes
    for t, h, d in [(282, 16, 128), (187, 16, 128), (142, 16, 128), (112, 16, 128), (282, 2, 128)]:
        shape = [t, h, d]
        out_spec = {"shape": shape, "dtype": "bf16", "strides": [h * d, d, 1], "offset_elements": 0}
        contract = {
            "code": RMS_CODE,
            "inputs": {
                "x": {"shape": shape, "dtype": "bf16", "strides": [2560, d, 1], "offset_elements": 0},
                "out": dict(out_spec),
                "weight": {"shape": [d], "dtype": "bf16", "strides": [1], "offset_elements": 0},
            },
            "outputs": [out_spec],
            "precision": {},
        }
        tasks.append((
            f"rms_vllm_{t}x{h}x{d}",
            "rms_norm",
            "_C::rms_norm",
            "llm_inference",
            False,
            contract,
            {"eps": 1e-6},
        ))
    for t in (57, 59, 142, 187):
        shape = [t, 2048]
        out_spec = {"shape": shape, "dtype": "bf16", "strides": [2048, 1], "offset_elements": 0}
        contract = {
            "code": RMS_CODE,
            "inputs": {
                "x": {"shape": shape, "dtype": "bf16", "strides": [2048, 1], "offset_elements": 0},
                "out": dict(out_spec),
                "weight": {"shape": [2048], "dtype": "bf16", "strides": [1], "offset_elements": 0},
            },
            "outputs": [out_spec],
            "precision": {},
        }
        tasks.append((
            f"rms_vllm_{t}x2048",
            "rms_norm",
            "_C::rms_norm",
            "llm_inference",
            False,
            contract,
            {"eps": 1e-6},
        ))

    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        cases = list(ex.map(_eval_and_pack_worker, tasks))

    return {
        "created": timestamp(),
        "round": ROUND,
        "model_sha256": predictor_fingerprint(),
        "cases": cases,
    }


def main():
    payload = build_plans()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    dest = EVIDENCE / f"{ROUND}-plans.json.gz"
    with gzip.open(dest, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    print("WROTE", dest, "cases=", len(payload["cases"]))
    for c in payload["cases"]:
        st = c["strategy"]
        print(
            f"  {c['case_id']:32s} pred={c['predicted_us']:7.3f} dag={str(c['selected_dag']):24s} "
            f"blk={st.get('block_threads')} vec={st.get('vector_width_bytes')}"
        )


if __name__ == "__main__":
    main()
