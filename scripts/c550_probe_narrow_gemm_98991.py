"""Strategy-matched narrow-N & small-M BF16 GEMM benchmark on MetaX C550 (GPU 2)."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F
from probe_trace_utils import profile, representative


CASES = [
    # vLLM narrow-N linear: (M, K, N)
    ("vllm_lin_2x2048x128", "linear", 2, 2048, 128, "llm_inference", False),
    ("vllm_lin_4x2048x128", "linear", 4, 2048, 128, "llm_inference", False),
    ("vllm_lin_56x2048x128", "linear", 56, 2048, 128, "llm_inference", False),
    ("vllm_lin_71x2048x128", "linear", 71, 2048, 128, "llm_inference", False),
    ("vllm_lin_112x2048x128", "linear", 112, 2048, 128, "llm_inference", False),
    ("vllm_lin_142x2048x128", "linear", 142, 2048, 128, "llm_inference", False),
    ("vllm_lin_187x2048x128", "linear", 187, 2048, 128, "llm_inference", False),
    ("vllm_lin_282x2048x128", "linear", 282, 2048, 128, "llm_inference", False),
    # vLLM edge mm.out
    ("vllm_mm_24x2048x2048", "mm", 24, 2048, 2048, "llm_inference", False),
    ("vllm_mm_32x2048x2048", "mm", 32, 2048, 2048, "llm_inference", False),
    ("vllm_mm_59x2048x2048", "mm", 59, 2048, 2048, "llm_inference", False),
    ("vllm_mm_142x2048x2048", "mm", 142, 2048, 2048, "llm_inference", False),
    # 4 unseen cross-domain holdouts
    ("unseen_recsys_4x1024x256", "linear", 4, 1024, 256, "recsys", True),
    ("unseen_recsys_64x1536x96", "linear", 64, 1536, 96, "recsys", True),
    ("unseen_aigc_3x3072x192", "linear", 3, 3072, 192, "aigc_dit", True),
    ("unseen_llm_96x4096x128", "linear", 96, 4096, 128, "llm_inference", True),
]


def compile_lib(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    src = Path(__file__).with_name("c550_probe_narrow_gemm_98991.cu").resolve()
    so = (build_dir / "narrow_gemm_98991.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            "-I",
            str(src.parent),
            str(src),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.launch_bsm_panel_98991.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_bsm_panel_98991.restype = ctypes.c_int
    lib.launch_splitk_bsm_mma_98991.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_splitk_bsm_mma_98991.restype = ctypes.c_int
    lib.launch_hoisted_simt_98991.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 3 + [ctypes.c_void_p]
    lib.launch_hoisted_simt_98991.restype = ctypes.c_int
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    lib = compile_lib(Path("build_98991"))
    stream = torch.cuda.current_stream().cuda_stream
    flush = torch.empty(64 * 1024 ** 2, dtype=torch.uint8, device="cuda")

    def prepare():
        flush.fill_(3)
        torch.cuda.synchronize()

    results = []
    for cid, kind, m, k, n, domain, is_unseen in CASES:
        gen = torch.Generator(device="cuda").manual_seed(98991 + m * 13 + n * 7 + k)
        x = (torch.randn((m, k), dtype=torch.float32, device="cuda", generator=gen) * 0.25).bfloat16()
        w = (torch.randn((n, k), dtype=torch.float32, device="cuda", generator=gen) * 0.25).bfloat16()
        b_col = w.t()  # col-major [k, n], storage identical to row-major [n, k]
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        workspace = torch.empty((16 * m * n,), dtype=torch.float32, device="cuda")
        ref = F.linear(x, w) if kind == "linear" else torch.mm(x, b_col)
        ref_f = ref.float()

        methods = {}
        if kind == "linear":
            methods["native"] = lambda: F.linear(x, w, out=out)
        else:
            methods["native"] = lambda: torch.mm(x, b_col, out=out)

        bsm_configs = [
            ("bsm_16x16x256_b256_s2", 16, 16, 256, 256, 2),
            ("bsm_16x16x256_b256_s4", 16, 16, 256, 256, 4),
            ("bsm_16x16x256_b512_s2", 16, 16, 256, 512, 2),
            ("bsm_16x16x256_b512_s4", 16, 16, 256, 512, 4),
            ("bsm_16x16x64_b128_s4", 16, 16, 64, 128, 4),
            ("bsm_16x16x64_b256_s4", 16, 16, 64, 256, 4),
        ]
        if m >= 24:
            bsm_configs.append(("bsm_32x32x64_b256_s4", 32, 32, 64, 256, 4))
            bsm_configs.append(("bsm_16x32x128_b256_s2", 16, 32, 128, 256, 2))
        for name, tm, tn, tk, thr, stg in bsm_configs:
            if k % tk != 0:
                continue
            def make_bsm(tm_=tm, tn_=tn, tk_=tk, thr_=thr, stg_=stg):
                def run():
                    code = lib.launch_bsm_panel_98991(
                        tm_, tn_, tk_, thr_, stg_,
                        x.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k, stream,
                    )
                    if code:
                        raise RuntimeError(f"bsm launch error {code}")
                return run
            methods[name] = make_bsm()

        if m <= 8:
            for sk in (4, 8):
                for tk in (64, 128, 256):
                    if k % tk != 0 or (k // tk) < sk:
                        continue
                    stg = 2 if tk == 128 else 4
                    def make_sk(tk_=tk, stg_=stg, sk_=sk):
                        def run():
                            code = lib.launch_splitk_bsm_mma_98991(
                                16, 16, tk_, 256, stg_, sk_,
                                x.data_ptr(), w.data_ptr(), workspace.data_ptr(), out.data_ptr(),
                                m, n, k, stream,
                            )
                            if code:
                                raise RuntimeError(f"splitk launch error {code}")
                        return run
                    methods[f"bsm_16x16x{tk}_sk{sk}"] = make_sk()

            for name, nt, blk, sw, np in [
                ("simt_n4_b256_sw64_np1", 4, 256, 64, 1),
                ("simt_n8_b256_sw64_np2", 8, 256, 64, 2),
                ("simt_n16_b256_sw64_np4", 16, 256, 64, 4),
                ("simt_n16_b512_sw64_np2", 16, 512, 64, 2),
                ("simt_n16_b128_sw32_np4", 16, 128, 32, 4),
            ]:
                def make_simt(nt_=nt, blk_=blk, sw_=sw, np_=np):
                    def run():
                        code = lib.launch_hoisted_simt_98991(
                            m, nt_, blk_, sw_, np_, n, k,
                            x.data_ptr(), w.data_ptr(), out.data_ptr(), stream,
                        )
                        if code:
                            raise RuntimeError(f"simt launch error {code}")
                    return run
                methods[name] = make_simt()

        checks = {}
        for name, fn in methods.items():
            out.fill_(float("nan"))
            fn()
            torch.cuda.synchronize()
            ok = bool(torch.allclose(out.float(), ref_f, atol=2e-2, rtol=2e-2))
            max_abs = float((out.float() - ref_f).abs().max().item())
            checks[name] = {"correct": ok, "max_abs_diff": round(max_abs, 6)}

        traces = profile(methods, 9, prepare=prepare)
        timings = {}
        for name, inv in traces.items():
            p50, samples, evs = representative(inv)
            timings[name] = {
                "median_us": round(p50, 3),
                "samples_us": samples,
                "events": evs,
                **checks[name],
            }

        best = min((k2 for k2, v2 in timings.items() if k2 != "native" and v2["correct"]), key=lambda k2: timings[k2]["median_us"])
        print(
            f"{cid:24s} | native={timings['native']['median_us']:6.3f}us | "
            f"best={best}({timings[best]['median_us']:6.3f}us)",
            flush=True,
        )
        results.append({
            "case_id": cid,
            "kind": kind,
            "m": m,
            "k": k,
            "n": n,
            "domain": domain,
            "is_unseen": is_unseen,
            "timings": timings,
        })

    payload = {
        "probe": "c550_narrow_gemm_98991",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"SAVED {args.out} cases={len(results)}", flush=True)


if __name__ == "__main__":
    main()
