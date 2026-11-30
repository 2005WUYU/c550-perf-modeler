"""Freeze pre-execution C550 plans for Iteration Round 98989."""

import gzip
import json

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp


EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "eval-98989"

MM_CODE = (
    "def operator(a, b, out):\n"
    "    return torch.mm(a, b, out=out)"
)

LINEAR_CODE = (
    "def operator(x, weight):\n"
    "    return F.linear(x, weight)"
)

ROPE_CODE = (
    "def rotate_key_query(k, q, cosine, sine):\n"
    "    c = cosine.float().unsqueeze(1)\n"
    "    s = sine.float().unsqueeze(1)\n"
    "    kl, kr = k.float().chunk(2, dim=-1)\n"
    "    ql, qr = q.float().chunk(2, dim=-1)\n"
    "    k_out = torch.cat((kl*c-kr*s, kr*c+kl*s), dim=-1).to(k.dtype)\n"
    "    q_out = torch.cat((ql*c-qr*s, qr*c+ql*s), dim=-1).to(q.dtype)\n"
    "    return k_out, q_out"
)

ARGMAX_CODE = (
    "def operator(x0):\n"
    "    return x0.argmax(-1)"
)

RMS_CODE = (
    "def operator(x, out, weight):\n"
    "    f = x.float()\n"
    "    normalized = f * torch.rsqrt((f*f).mean(-1, keepdim=True) + 1e-06)\n"
    "    normalized = normalized.to(weight.dtype) * weight\n"
    "    return out.copy_(normalized.to(x.dtype))"
)

SILU_CODE = (
    "def operator(x, out):\n"
    "    gate, up = x.chunk(2, dim=-1)\n"
    "    return out.copy_(F.silu(gate) * up)"
)

MOE_SUM_CODE = (
    "def operator(x, out):\n"
    "    return out.copy_(x.float().sum(dim=1).to(out.dtype))"
)

TOPK_CODE = (
    "def router(logits, weights, ids, indices, padding):\n"
    "    rows, experts = logits.shape\n"
    "    k = weights.shape[1]\n"
    "    p = F.softmax(logits.float(), dim=-1)\n"
    "    v, i = torch.topk(p, k, dim=-1)\n"
    "    v = v / v.sum(dim=-1, keepdim=True)\n"
    "    v = v.masked_fill(padding.unsqueeze(1), 0.0)\n"
    "    i = i.masked_fill(padding.unsqueeze(1), -1)\n"
    "    row = torch.arange(rows, device=logits.device, dtype=indices.dtype)\n"
    "    slot = torch.arange(k, device=logits.device, dtype=indices.dtype)\n"
    "    indices.copy_(row.unsqueeze(1) + slot.unsqueeze(0) * rows)\n"
    "    weights.copy_(v)\n"
    "    ids.copy_(i.to(ids.dtype))\n"
    "    return weights, ids, indices"
)


def _eval_and_pack(case_id, family, op, domain, is_unseen, contract, extra, profile):
    model = evaluate_source(**contract, profile=profile, include_kernel_spec=False)
    selected = model.get("selected") or {}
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
        "candidate_graphs": model.get("candidate_graphs") or {},
        **extra,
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


def build_plans():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    cases = []

    # Suite 2: Small-M Dense GEMM (8 vLLM + 2 cross-domain unseen holdout)
    gemm_specs = [
        ("mm_2x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 2, 2048, 2048),
        ("mm_2x2048x2560", "aten::mm.out", "llm_inference", False, "mm", 2, 2048, 2560),
        ("mm_4x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 4, 2048, 2048),
        ("mm_4x2048x2560", "aten::mm.out", "llm_inference", False, "mm", 4, 2048, 2560),
        ("mm_8x2048x2048", "aten::mm.out", "llm_inference", False, "mm", 8, 2048, 2048),
        ("mm_8x2048x2560", "aten::mm.out", "llm_inference", False, "mm", 8, 2048, 2560),
        ("lin_2x2048x128", "aten::linear", "llm_inference", False, "linear", 2, 2048, 128),
        ("lin_4x2048x128", "aten::linear", "llm_inference", False, "linear", 4, 2048, 128),
        ("gemm_recsys_4x1024x512", "aten::mm.out", "recsys", True, "mm", 4, 1024, 512),
        ("gemm_aigc_4x3072x3072", "aten::mm.out", "aigc_dit", True, "mm", 4, 3072, 3072),
    ]
    for cid, op, domain, unseen, kind, m, k, n in gemm_specs:
        contract = _mm_contract(m, k, n) if kind == "mm" else _linear_contract(m, k, n)
        cases.append(
            _eval_and_pack(
                cid,
                "dense_gemm",
                op,
                domain,
                unseen,
                contract,
                {"gemm_kind": kind, "m": m, "k": k, "n": n},
                profile,
            )
        )

    # Suite 3A: rotate_key_query (1 vLLM + 1 unseen AIGC)
    rope_specs = [
        ("rope_vllm_1x2x128", "llm_inference", False, 1, 2, 16, 128),
        ("rope_aigc_4x8x128", "aigc_dit", True, 4, 8, 8, 128),
    ]
    for cid, domain, unseen, b, hk, hq, d in rope_specs:
        half = d // 2
        contract = {
            "code": ROPE_CODE,
            "inputs": {
                "k": {"shape": [b, hk, d], "dtype": "bf16"},
                "q": {"shape": [b, hq, d], "dtype": "bf16"},
                "cosine": {"shape": [b, half], "dtype": "bf16"},
                "sine": {"shape": [b, half], "dtype": "bf16"},
            },
            "outputs": [
                {"shape": [b, hk, d], "dtype": "bf16"},
                {"shape": [b, hq, d], "dtype": "bf16"},
            ],
            "precision": {},
        }
        cases.append(
            _eval_and_pack(
                cid,
                "rope_kq",
                "rotate_key_query",
                domain,
                unseen,
                contract,
                {"b": b, "hk": hk, "hq": hq, "d": d},
                profile,
            )
        )

    # Suite 3B: aten::argmax (2 pending decode shapes)
    for rows, cols in ((2, 151936), (3, 151936)):
        contract = {
            "code": ARGMAX_CODE,
            "inputs": {
                "x0": {"shape": [rows, cols], "dtype": "bf16", "strides": [cols, 1], "offset_elements": 0},
            },
            "outputs": [{"shape": [rows], "dtype": "int64", "strides": [1], "offset_elements": 0}],
            "precision": {},
        }
        cases.append(
            _eval_and_pack(
                f"argmax_vllm_{rows}x{cols}",
                "argmax",
                "aten::argmax",
                "llm_inference",
                False,
                contract,
                {"rows": rows, "cols": cols},
                profile,
            )
        )

    # Suite 3C: remaining pending rms_norm (22 layouts)
    rms_specs = [
        (1, 2, 128),
        (56, 2, 128), (57, 2, 128), (59, 2, 128), (75, 2, 128), (86, 2, 128),
        (112, 2, 128), (142, 2, 128), (187, 2, 128), (282, 2, 128),
        (56, 16, 128), (57, 16, 128), (59, 16, 128), (71, 16, 128), (86, 16, 128),
        (112, 16, 128), (142, 16, 128), (187, 16, 128), (282, 16, 128),
    ]
    for t, h, d in rms_specs:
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
        cases.append(
            _eval_and_pack(
                f"rms_vllm_{t}x{h}x{d}",
                "rms_norm",
                "_C::rms_norm",
                "llm_inference",
                False,
                contract,
                {"eps": 1e-6},
                profile,
            )
        )
    for t in (57, 59, 187):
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
        cases.append(
            _eval_and_pack(
                f"rms_vllm_{t}x2048",
                "rms_norm",
                "_C::rms_norm",
                "llm_inference",
                False,
                contract,
                {"eps": 1e-6},
                profile,
            )
        )

    # Suite 3D: remaining pending silu_and_mul (6 layouts)
    for m in (456, 472, 568, 688, 896, 1136):
        n2 = 768
        d = n2 // 2
        out_spec = {"shape": [m, d], "dtype": "bf16", "strides": [d, 1], "offset_elements": 0}
        contract = {
            "code": SILU_CODE,
            "inputs": {
                "x": {"shape": [m, n2], "dtype": "bf16", "strides": [n2, 1], "offset_elements": 0},
                "out": dict(out_spec),
            },
            "outputs": [out_spec],
            "precision": {},
        }
        cases.append(
            _eval_and_pack(
                f"silu_vllm_{m}x{n2}",
                "silu_and_mul",
                "_C::silu_and_mul",
                "llm_inference",
                False,
                contract,
                {},
                profile,
            )
        )

    # Suite 3E: remaining pending moe_sum (5 layouts)
    for t in (56, 57, 59, 71, 86):
        e, h = 8, 2048
        out_spec = {"shape": [t, h], "dtype": "bf16", "strides": [h, 1], "offset_elements": 0}
        contract = {
            "code": MOE_SUM_CODE,
            "inputs": {
                "x": {"shape": [t, e, h], "dtype": "bf16", "strides": [e * h, h, 1], "offset_elements": 0},
                "out": dict(out_spec),
            },
            "outputs": [out_spec],
            "precision": {},
        }
        cases.append(
            _eval_and_pack(
                f"moesum_vllm_{t}x{e}x{h}",
                "moe_sum",
                "_moe_C::moe_sum",
                "llm_inference",
                False,
                contract,
                {},
                profile,
            )
        )

    # Suite 4: Packed-32b topk_softmax validation (5 cases)
    topk_specs = [
        ("topk_vllm_4x128_k8", 4, 128, 8, "llm_inference", False),
        ("topk_vllm_75x128_k8", 75, 128, 8, "llm_inference", False),
        ("topk_recsys_64x64_k4", 64, 64, 4, "recsys", True),
        ("topk_sparse_128x256_k8", 128, 256, 8, "recsys", True),
        ("topk_wide_32x128_k16", 32, 128, 16, "aigc_dit", True),
    ]
    for cid, rows, experts, k, domain, unseen in topk_specs:
        w_spec = {"shape": [rows, k], "dtype": "fp32", "strides": [k, 1], "offset_elements": 0}
        i_spec = {"shape": [rows, k], "dtype": "int32", "strides": [k, 1], "offset_elements": 0}
        contract = {
            "code": TOPK_CODE,
            "inputs": {
                "logits": {"shape": [rows, experts], "dtype": "bf16", "strides": [experts, 1], "offset_elements": 0, "alias": 3},
                "weights": dict(w_spec, alias=0),
                "ids": dict(i_spec, alias=1),
                "indices": dict(i_spec, alias=2),
                "padding": {"shape": [rows], "dtype": "bool", "strides": [1], "offset_elements": 0, "alias": 4},
            },
            "outputs": [w_spec, i_spec, dict(i_spec)],
            "precision": {},
        }
        cases.append(
            _eval_and_pack(
                cid,
                "topk_softmax",
                "_moe_C::topk_softmax",
                domain,
                unseen,
                contract,
                {"rows": rows, "experts": experts, "k": k, "renormalize": True},
                profile,
            )
        )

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
            f"  {c['case_id']:26s} pred={c['predicted_us']:7.3f} dag={str(c['selected_dag']):24s} "
            f"blk={st.get('block_threads')} vec={st.get('vector_width_bytes')}"
        )


if __name__ == "__main__":
    main()
