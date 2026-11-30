"""Freeze pre-execution C550 plans for Iteration Round 98987 (29 cases across 4 families)."""

import gzip
import json

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp


EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "eval-98987"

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


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def _eval_and_pack(case_id, family, op, domain, is_unseen, contract, extra, profile):
    model = evaluate_source(**contract, profile=profile, include_kernel_spec=True)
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


def build_plans():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    cases = []

    # 1. rms_norm (10 cases: 8 vLLM strided QK-Norm + 2 cross-domain unseen contiguous)
    vllm_rms_shapes = [
        (1, 2, 128),
        (1, 16, 128),
        (2, 2, 128),
        (2, 16, 128),
        (4, 2, 128),
        (4, 16, 128),
        (71, 2, 128),
        (75, 16, 128),
    ]
    for t, h, d in vllm_rms_shapes:
        shape = [t, h, d]
        out_strides = [h * d, d, 1]
        x_strides = [2560, d, 1]
        out_spec = {"shape": shape, "dtype": "bf16", "strides": out_strides, "offset_elements": 0}
        contract = {
            "code": RMS_CODE,
            "inputs": {
                "x": {"shape": shape, "dtype": "bf16", "strides": x_strides, "offset_elements": 0},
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

    for cid, shape, domain in (
        ("rms_aigc_16x128", [16, 128], "aigc_dit"),
        ("rms_recsys_64x256", [64, 256], "recsys"),
    ):
        strides = _contiguous_strides(shape)
        d = shape[-1]
        out_spec = {"shape": shape, "dtype": "bf16", "strides": strides, "offset_elements": 0}
        contract = {
            "code": RMS_CODE,
            "inputs": {
                "x": {"shape": shape, "dtype": "bf16", "strides": strides, "offset_elements": 0},
                "out": dict(out_spec),
                "weight": {"shape": [d], "dtype": "bf16", "strides": [1], "offset_elements": 0},
            },
            "outputs": [out_spec],
            "precision": {},
        }
        cases.append(
            _eval_and_pack(cid, "rms_norm", "_C::rms_norm", domain, True, contract, {"eps": 1e-6}, profile)
        )

    # 2. silu_and_mul (7 cases: 6 vLLM + 1 unseen AIGC/FFN)
    silu_specs = [
        ("silu_vllm_8x768", 8, 768, "llm_inference", False),
        ("silu_vllm_16x768", 16, 768, "llm_inference", False),
        ("silu_vllm_448x768", 448, 768, "llm_inference", False),
        ("silu_vllm_600x768", 600, 768, "llm_inference", False),
        ("silu_vllm_1496x768", 1496, 768, "llm_inference", False),
        ("silu_vllm_2256x768", 2256, 768, "llm_inference", False),
        ("silu_aigc_256x2048", 256, 2048, "aigc_dit", True),
    ]
    for cid, m, n2, domain, unseen in silu_specs:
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
            _eval_and_pack(cid, "silu_and_mul", "_C::silu_and_mul", domain, unseen, contract, {}, profile)
        )

    # 3. moe_sum (5 vLLM shapes)
    for t in (1, 2, 4, 75, 112):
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

    # 4. topk_softmax (7 cases: 4 vLLM + 3 cross-domain unseen)
    topk_specs = [
        ("topk_vllm_1x128_k8", 1, 128, 8, "llm_inference", False),
        ("topk_vllm_4x128_k8", 4, 128, 8, "llm_inference", False),
        ("topk_vllm_75x128_k8", 75, 128, 8, "llm_inference", False),
        ("topk_vllm_282x128_k8", 282, 128, 8, "llm_inference", False),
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
                "logits": {"shape": [rows, experts], "dtype": "bf16", "strides": [experts, 1], "offset_elements": 0},
                "weights": dict(w_spec),
                "ids": dict(i_spec),
                "indices": dict(i_spec),
                "padding": {"shape": [rows], "dtype": "bool", "strides": [1], "offset_elements": 0},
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
            f"  {c['case_id']:24s} pred={c['predicted_us']:7.3f} dag={c['selected_dag']:24s} "
            f"blk={st.get('block_threads')} vec={st.get('vector_width_bytes')}"
        )


if __name__ == "__main__":
    main()
