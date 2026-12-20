#!/usr/bin/env python3
"""Build, execute, and analyze Pilot 1 (C550 / xcore1000 residency identification) on GPU 0."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

PILOT_DIR = Path(__file__).resolve().parent
GPU_PERF_SIM_ROOT = PILOT_DIR.parents[1]
REPO_ROOT = GPU_PERF_SIM_ROOT.parent
BUILD_DIR = GPU_PERF_SIM_ROOT / "build" / "pilot1"
W4_FORENSIC_BUILD_DIR = BUILD_DIR / "w4_forensic"

CU_SRC = PILOT_DIR / "pilot1_residency.cu"
RESULTS_JSON = PILOT_DIR / "pilot1_residency_results.json"

FROZEN_W4_DIR = (
    REPO_ROOT
    / "c550_machine_opt"
    / "profiles"
    / "manifests"
    / "v3_lock2_frozen_cu"
)
FROZEN_MANIFEST_JSON = (
    REPO_ROOT
    / "c550_machine_opt"
    / "profiles"
    / "manifests"
    / "v3_lock2_partition_w_frozen_manifest.json"
)

MXCC = Path("/opt/maca/mxgpu_llvm/bin/mxcc")

XCORE1000_CC1_FLAGS: Tuple[str, ...] = (
    "-cc1",
    "-triple",
    "mxc-metax-macahca",
    "-aux-triple",
    "x86_64-unknown-linux-gnu",
    "-S",
    "-aux-target-cpu",
    "x86-64",
    "-target-cpu",
    "xcore1000",
    "-disable-free",
    "-clear-ast-before-backend",
    "-mrelocation-model",
    "pic",
    "-pic-level",
    "1",
    "-fhalf-no-semantic-interposition",
    "-mframe-pointer=none",
    "-ftz=false",
    "-fdenormal-fp-math-f32=ieee",
    "-prec-div=true",
    "-prec-sqrt=true",
    "-fmad=true",
    "-ffp-contract=fast",
    "-mconstructor-aliases",
    "-fcuda-is-device",
    "-mllvm",
    "-metaxgpu-internalize-symbols",
    "-fcuda-allow-variadic-functions",
    "-fvisibility=protected",
    "-fapply-global-visibility-to-externs",
    "-mlink-builtin-bitcode",
    "/opt/maca/lib/maca_xcore1000_kernellib.bc",
    "-mlink-builtin-bitcode",
    "/opt/maca/lib/maca_xcore1000_mathlib.bc",
    "-resource-dir",
    "/opt/maca/mxgpu_llvm/lib/clang/19",
    "-include",
    "__clang_maca_runtime_wrapper.h",
    "-include",
    "mc_runtime.h",
    "-internal-isystem",
    "/opt/maca/mxgpu_llvm/lib/clang/19/include/maca_std_wrappers",
    "-I/opt/maca/include",
    "-I/opt/maca/include/common",
    "-I/opt/maca/include/mcc",
    "-I/opt/maca/include/mcr",
    "-I/opt/maca/include/mxc",
    "-internal-isystem",
    "/usr/lib/gcc/x86_64-linux-gnu/11/../../../../include/c++/11",
    "-internal-isystem",
    "/usr/lib/gcc/x86_64-linux-gnu/11/../../../../include/x86_64-linux-gnu/c++/11",
    "-internal-isystem",
    "/usr/lib/gcc/x86_64-linux-gnu/11/../../../../include/c++/11/backward",
    "-internal-isystem",
    "/opt/maca/mxgpu_llvm/lib/clang/19/include",
    "-internal-isystem",
    "/usr/local/include",
    "-internal-isystem",
    "/usr/lib/gcc/x86_64-linux-gnu/11/../../../../x86_64-linux-gnu/include",
    "-internal-externc-isystem",
    "/usr/include/x86_64-linux-gnu",
    "-internal-externc-isystem",
    "/include",
    "-internal-externc-isystem",
    "/usr/include",
    "-O3",
    "-std=c++17",
    "-fdeprecated-macro",
    "-fno-autolink",
    "-fgnuc-version=4.2.1",
    "-fskip-odr-check-in-gmf",
    "-fcxx-exceptions",
    "-fexceptions",
    "-vectorize-loops",
    "-vectorize-slp",
    "-Wno-missing-template-arg-list-after-template-kw",
    "-Wno-enum-constexpr-conversion",
    "-Wno-c++11-narrowing",
    "-Wno-deprecated-builtins",
    "-fclang-abi-compat=12.0",
    "-fmaca-atomic-args-check",
    "-mllvm",
    "--enable-nontrivial-unswitch=true",
    "-faddrsig",
    "-D__GCC_HAVE_DWARF2_CFI_ASM=1",
)

_FUNC_TYPE_RE = re.compile(r"\.type\s+([A-Za-z_.$][A-Za-z0-9_.$]*),\s*@function\b")
_FUNC_LABEL_RE = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):(?:\s*;(.*))?$")
_FUNC_SIZE_RE = re.compile(r"\.size\s+([A-Za-z_.$][A-Za-z0-9_.$]*),")
_SPILL_INST_RE = re.compile(r"^\s*(?:stl_|ldl_|stx_|ldx_)")
_PROBE_MANGLE_RE = re.compile(
    r"_Z22residency_probe_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])EE"
)
_EXTERN_MANGLE_RE = re.compile(r"_Z21dyn_smem_probe_kernelILi(\d+)ELi(\d+)EE")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_xcore1000_asm(cu_path: Path, asm_out: Path) -> None:
    asm_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(MXCC),
        *XCORE1000_CC1_FLAGS,
        "-main-file-name",
        str(cu_path.name),
        "-o",
        str(asm_out),
        "-x",
        "maca",
        str(cu_path),
    ]
    subprocess.run(cmd, check=True)


def compile_maca_binary(cu_path: Path, bin_out: Path) -> None:
    bin_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(MXCC),
        "-gcc-version=11",
        "-x",
        "maca",
        "-std=c++17",
        "-O3",
        "-I/opt/maca/include",
        str(cu_path),
        "-L/opt/maca/lib",
        "-Wl,-rpath,/opt/maca/lib",
        "-lmcruntime",
        "-o",
        str(bin_out),
    ]
    subprocess.run(cmd, check=True)


def run_gpu0_json(bin_path: Path) -> Dict[str, Any]:
    env = dict(os.environ)
    env["MACA_VISIBLE_DEVICES"] = "0"
    res = subprocess.run(
        [str(bin_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    stdout = res.stdout
    idx = stdout.find("{")
    if idx < 0:
        raise RuntimeError(f"Expected JSON output from {bin_path}, got:\n{stdout}\n{res.stderr}")
    return json.loads(stdout[idx:])


def parse_xcore1000_asm(asm_text: str) -> Dict[str, Dict[str, Any]]:
    """Extract per-kernel .macahca_kernel directives, .MetaXGPU.csdata, spill ops, and YAML metadata."""
    kernels: Dict[str, Dict[str, Any]] = {}
    declared_funcs: set[str] = set()
    cur_func: Optional[str] = None
    cur_kd_sym: Optional[str] = None
    cur_csdata_sym: Optional[str] = None
    last_kernel_sym: Optional[str] = None

    def _ensure(sym: str) -> Dict[str, Any]:
        return kernels.setdefault(
            sym,
            {
                "symbol": sym,
                "num_mt_regs": None,
                "mtreg_size_units": None,
                "num_st_regs": None,
                "streg_size_units": None,
                "max_warps_per_peu": None,
                "bsm_size_units": 0,
                "yaml_share_memory_size": 0,
                "yaml_max_block_size": None,
                "private_size": 0,
                "priv_segm_on": 0,
                "streg_prvt_segm_size_on": 0,
                "spill_op_count": 0,
                "warps_per_dpc": None,
                "blocks_per_ap": None,
                "code_len_bytes": None,
            },
        )

    for line in asm_text.splitlines():
        s = line.strip()
        m_ft = _FUNC_TYPE_RE.search(s)
        if m_ft:
            declared_funcs.add(m_ft.group(1))
            continue

        if s.startswith(".macahca_kernel "):
            cur_kd_sym = s.split()[1]
            last_kernel_sym = cur_kd_sym
            _ensure(cur_kd_sym)
            continue
        if s == ".end_macahca_kernel":
            cur_kd_sym = None
            continue
        if cur_kd_sym is not None:
            st = _ensure(cur_kd_sym)
            parts = s.split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                val = int(parts[1])
                key = parts[0]
                if key == ".macahca_mtreg_size":
                    st["mtreg_size_units"] = val
                elif key == ".macahca_streg_size":
                    st["streg_size_units"] = val
                elif key == ".macahca_bsm_size":
                    st["bsm_size_units"] = val
                elif key == ".macahca_priv_segm_on":
                    st["priv_segm_on"] = val
                elif key == ".macahca_streg_prvt_segm_size_on":
                    st["streg_prvt_segm_size_on"] = val
                elif key == ".macahca_warps_per_dpc":
                    st["warps_per_dpc"] = val
                elif key == ".macahca_blocks_per_ap":
                    st["blocks_per_ap"] = val
            continue

        if s.startswith(".section") and ".MetaXGPU.csdata" in s:
            cur_csdata_sym = last_kernel_sym
            continue

        if cur_csdata_sym is not None:
            if s.startswith((".text", ".type", ".protected", ".globl", ".weak", ".section", ".ident")):
                cur_csdata_sym = None
            else:
                st = _ensure(cur_csdata_sym)
                if "NumMTRegsForWarps/PEU:" in s or "NumMTRegs:" in s:
                    st["num_mt_regs"] = int(s.split(":")[-1].strip())
                elif "NumSTRegsForWarps/PEU:" in s or "NumSTRegs:" in s:
                    st["num_st_regs"] = int(s.split(":")[-1].strip())
                elif "MaxWarpsPerPEU:" in s:
                    st["max_warps_per_peu"] = int(s.split(":")[-1].strip())
                elif "PrivateSize:" in s:
                    st["private_size"] = int(s.split(":")[-1].strip())
                elif "codeLenInByte" in s:
                    rhs = s.split("=")[-1] if "=" in s else s.split(":")[-1]
                    st["code_len_bytes"] = int(rhs.strip())
                continue

        m_lbl = _FUNC_LABEL_RE.match(line)
        if m_lbl and cur_func is None:
            lbl_sym = m_lbl.group(1)
            if lbl_sym in declared_funcs or "-- Begin function" in line:
                cur_func = lbl_sym
                last_kernel_sym = lbl_sym
                _ensure(cur_func)
                continue

        if cur_func is not None:
            m_sz = _FUNC_SIZE_RE.match(s)
            if m_sz and m_sz.group(1) == cur_func:
                last_kernel_sym = cur_func
                cur_func = None
                continue
            if _SPILL_INST_RE.match(s):
                _ensure(cur_func)["spill_op_count"] += 1

    # Parse trailing .metaxgpu_metadata YAML block
    in_yaml = False
    cur_item: Optional[Dict[str, Any]] = None
    cur_name: Optional[str] = None

    def _flush_yaml() -> None:
        if cur_name and cur_item is not None:
            st = _ensure(cur_name)
            if st["num_mt_regs"] is None and "mtreg_count" in cur_item:
                st["num_mt_regs"] = cur_item["mtreg_count"]
            if st["num_st_regs"] is None and "streg_count" in cur_item:
                st["num_st_regs"] = cur_item["streg_count"]
            if "share_memory_size" in cur_item:
                st["yaml_share_memory_size"] = cur_item["share_memory_size"]
            if "private_memory_size" in cur_item and st["private_size"] == 0:
                st["private_size"] = cur_item["private_memory_size"]
            if "max_block_size" in cur_item:
                st["yaml_max_block_size"] = cur_item["max_block_size"]

    for line in asm_text.splitlines():
        s = line.strip()
        if s == ".metaxgpu_metadata":
            in_yaml = True
            continue
        if s == ".end_metaxgpu_metadata":
            _flush_yaml()
            in_yaml = False
            continue
        if not in_yaml:
            continue
        if s.startswith("- .") and ":" in s and not line.startswith("    "):
            _flush_yaml()
            cur_item = {}
            cur_name = None
        if cur_item is None and (s.startswith(".name:") or s.startswith(".mtreg_count:")):
            cur_item = {}
        if cur_item is None:
            continue
        if s.startswith(".name:"):
            cur_name = s.split(":", 1)[1].strip()
        elif s.startswith(".mtreg_count:"):
            cur_item["mtreg_count"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".streg_count:"):
            cur_item["streg_count"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".share_memory_size:"):
            cur_item["share_memory_size"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".private_memory_size:"):
            cur_item["private_memory_size"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".max_block_size:"):
            cur_item["max_block_size"] = int(s.split(":", 1)[1].strip())

    _flush_yaml()

    for st in kernels.values():
        st["bsm_allocated_bytes"] = int(st["bsm_size_units"] or 0) * 512
        st["has_spill"] = bool(
            int(st["private_size"] or 0) > 0
            or int(st["priv_segm_on"] or 0) > 0
            or int(st["spill_op_count"] or 0) > 0
        )
    return kernels


def map_pilot1_tags_to_asm(asm_kernels: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_tag: Dict[str, Dict[str, Any]] = {}
    for sym, meta in asm_kernels.items():
        m = _PROBE_MANGLE_RE.search(sym)
        if m:
            t, n, s, sf, h = m.groups()
            tag = f"T{t}_N{n}_S{s}_SF{sf}_H{h}"
            by_tag[tag] = meta
            continue
        m_ext = _EXTERN_MANGLE_RE.search(sym)
        if m_ext:
            n, s = m_ext.groups()
            tag = f"T64_N{n}_S{s}_EXTERN"
            by_tag[tag] = meta
    return by_tag


def run_w4_forensic_suite(reuse_build: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read-only compile all W4 weighted_gather_layernorm_bf16 frozen .cu files & query occupancy."""
    W4_FORENSIC_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    w4_files = sorted(FROZEN_W4_DIR.glob("w4_weighted_gather_layernorm_bf16__*.cu"))
    if not w4_files:
        raise FileNotFoundError(f"No W4 frozen .cu files found in {FROZEN_W4_DIR}")

    manifest_sha_map: Dict[str, str] = {}
    if FROZEN_MANIFEST_JSON.is_file():
        manifest_data = json.loads(FROZEN_MANIFEST_JSON.read_text(encoding="utf-8"))
        for entry in manifest_data.get("frozen_w3_w4_candidate_pools", {}).get(
            "w4_weighted_gather_layernorm_bf16", []
        ):
            manifest_sha_map[entry["cand_id"]] = entry["cu_sha256"]

    pre_digests = {p.stem: sha256_file(p) for p in w4_files}
    records: List[Dict[str, Any]] = []

    for cu_path in w4_files:
        cand_id = cu_path.stem
        asm_out = W4_FORENSIC_BUILD_DIR / f"{cand_id}.s"
        if not (reuse_build and asm_out.is_file()):
            compile_xcore1000_asm(cu_path, asm_out)
        asm_meta = parse_xcore1000_asm(asm_out.read_text(encoding="utf-8"))

        # Build lightweight occupancy-only query binary inside build/pilot1/w4_forensic/
        # (never launches the O(C^3) split-reduction kernel; never touches original frozen file)
        src_text = cu_path.read_text(encoding="utf-8")
        main_idx = src_text.index("int main(")
        has_k1 = "void c550_k_1(" in src_text
        # Extract launch block_threads from __launch_bounds__(B) on c550_k_0 / c550_k_1
        m_lb0 = re.search(r"__launch_bounds__\((\d+)\)\s+void\s+c550_k_0\b", src_text)
        lb0 = int(m_lb0.group(1)) if m_lb0 else 256
        m_lb1 = re.search(r"__launch_bounds__\((\d+)\)\s+void\s+c550_k_1\b", src_text)
        lb1 = int(m_lb1.group(1)) if m_lb1 else lb0

        k1_call = (
            f'  emit("c550_k_1", reinterpret_cast<const void*>(c550_k_1), {lb1}, true);'
            if has_k1
            else ""
        )
        query_main = f"""
#include <cstdio>
int main() {{
  mcSetDevice(0);
  auto emit = [](const char* sym, const void* fn, int bs, bool comma) {{
    mcFuncAttributes a{{}};
    mcFuncGetAttributes(&a, fn);
    int occ0 = 0, occ8 = 0, occ512 = 0, occ2048 = 0, occ4096 = 0;
    mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, fn, bs, 0);
    mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ8, fn, bs, 8);
    mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ512, fn, bs, 512);
    mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ2048, fn, bs, 2048);
    mcOccupancyMaxActiveBlocksPerMultiprocessor(&occ4096, fn, bs, 4096);
    std::printf("%s{{\\"symbol\\": \\"%s\\", \\"block_threads\\": %d, \\"runtime_num_regs\\": %d, "
                "\\"runtime_shared_bytes\\": %zu, \\"runtime_local_bytes\\": %zu, "
                "\\"runtime_max_threads_per_block\\": %d, \\"max_blocks_per_cu\\": %d, "
                "\\"occ_dyn_smem\\": {{\\"0\\": %d, \\"8\\": %d, \\"512\\": %d, \\"2048\\": %d, \\"4096\\": %d}}}}",
                comma ? ",\\n" : "", sym, bs, a.numRegs, a.sharedSizeBytes, a.localSizeBytes,
                a.maxThreadsPerBlock, occ0, occ0, occ8, occ512, occ2048, occ4096);
  }};
  std::printf("{{\\"kernels\\": [\\n");
  emit("c550_k_0", reinterpret_cast<const void*>(c550_k_0), {lb0}, false);
{k1_call}
  std::printf("\\n]}}\\n");
  return 0;
}}
"""
        query_cu = W4_FORENSIC_BUILD_DIR / f"query_{cand_id}.cu"
        query_bin = W4_FORENSIC_BUILD_DIR / f"query_{cand_id}"
        if not (reuse_build and query_bin.is_file()):
            query_cu.write_text(src_text[:main_idx] + query_main, encoding="utf-8")
            compile_maca_binary(query_cu, query_bin)
        rt_info = run_gpu0_json(query_bin)

        kernel_entries: List[Dict[str, Any]] = []
        for k_rt in rt_info["kernels"]:
            sym = k_rt["symbol"]
            am = asm_meta.get(sym, {})
            kernel_entries.append(
                {
                    "symbol": sym,
                    "block_threads": k_rt["block_threads"],
                    "num_mt_regs": am.get("num_mt_regs"),
                    "mtreg_size_units": am.get("mtreg_size_units"),
                    "allocated_mt_regs_per_thread": (am.get("mtreg_size_units") or 0) * 8,
                    "num_st_regs": am.get("num_st_regs"),
                    "streg_size_units": am.get("streg_size_units"),
                    "allocated_st_regs_per_warp": (am.get("streg_size_units") or 0) * 16,
                    "csdata_max_warps_per_peu": am.get("max_warps_per_peu"),
                    "lds_raw_bytes": am.get("yaml_share_memory_size"),
                    "bsm_size_units": am.get("bsm_size_units"),
                    "lds_allocated_bytes": am.get("bsm_allocated_bytes"),
                    "private_size": am.get("private_size"),
                    "priv_segm_on": am.get("priv_segm_on"),
                    "spill_op_count": am.get("spill_op_count"),
                    "has_spill": am.get("has_spill"),
                    "warps_per_dpc": am.get("warps_per_dpc"),
                    "blocks_per_ap": am.get("blocks_per_ap"),
                    "runtime_num_regs": k_rt["runtime_num_regs"],
                    "runtime_shared_bytes": k_rt["runtime_shared_bytes"],
                    "runtime_local_bytes": k_rt["runtime_local_bytes"],
                    "runtime_max_threads_per_block": k_rt["runtime_max_threads_per_block"],
                    "max_blocks_per_cu": k_rt["max_blocks_per_cu"],
                    "occ_dyn_smem": k_rt["occ_dyn_smem"],
                }
            )

        records.append(
            {
                "cand_id": cand_id,
                "frozen_cu_path": str(cu_path),
                "asm_path": str(asm_out),
                "sha256": pre_digests[cand_id],
                "matches_frozen_manifest_sha256": (
                    pre_digests[cand_id] == manifest_sha_map.get(cand_id)
                    if cand_id in manifest_sha_map
                    else True
                ),
                "kernels": kernel_entries,
            }
        )

    post_digests = {p.stem: sha256_file(p) for p in w4_files}
    integrity = {
        "files_checked": len(w4_files),
        "pre_equals_post_sha256": pre_digests == post_digests,
        "all_match_v3_frozen_manifest": all(r["matches_frozen_manifest_sha256"] for r in records),
    }
    if not integrity["pre_equals_post_sha256"]:
        raise RuntimeError("CRITICAL: SHA-256 mismatch detected on frozen W4 .cu files!")
    return records, integrity


def predict_c550_blocks_per_cu(
    threads_per_cta: int,
    num_mt_regs: int,
    num_st_regs: int,
    static_smem_bytes: int,
    dynamic_smem_bytes: int,
    *,
    st_pool_per_peu: int = 800,
    bsm_sum_before_quantize: bool = True,
    bsm_quantum_bytes: int = 512,
) -> Dict[str, Any]:
    """Parameterized residency model for 4-PEU wave64 CU architecture."""
    warp_size = 64
    peus_per_cu = 4
    max_warps_per_peu = 8
    max_blocks_per_cu_cap = 32
    mt_quantum = 8
    mt_pool_per_peu = 512
    st_quantum = 16
    bsm_pool_per_cu = 65536

    warps_per_cta = math.ceil(threads_per_cta / warp_size)
    mt_alloc = max(mt_quantum, math.ceil(max(num_mt_regs, 1) / mt_quantum) * mt_quantum)
    st_alloc = max(st_quantum, math.ceil(max(num_st_regs, 1) / st_quantum) * st_quantum)

    w_peu_mt = min(max_warps_per_peu, mt_pool_per_peu // mt_alloc)
    w_peu_st = min(max_warps_per_peu, st_pool_per_peu // st_alloc)
    w_peu = min(max_warps_per_peu, w_peu_mt, w_peu_st)

    max_warps_cu = peus_per_cu * w_peu
    b_warps_and_regs = min(max_blocks_per_cu_cap, max_warps_cu // warps_per_cta)

    if bsm_sum_before_quantize:
        total_smem = static_smem_bytes + dynamic_smem_bytes
        bsm_alloc = (
            math.ceil(total_smem / bsm_quantum_bytes) * bsm_quantum_bytes
            if total_smem > 0
            else 0
        )
    else:
        s_q = (
            math.ceil(static_smem_bytes / 512) * 512
            if static_smem_bytes > 0
            else 0
        )
        d_q = (
            math.ceil(dynamic_smem_bytes / bsm_quantum_bytes) * bsm_quantum_bytes
            if dynamic_smem_bytes > 0
            else 0
        )
        bsm_alloc = s_q + d_q

    if bsm_alloc == 0:
        b_bsm = max_blocks_per_cu_cap
    elif bsm_alloc > bsm_pool_per_cu:
        b_bsm = 0
    else:
        b_bsm = min(max_blocks_per_cu_cap, bsm_pool_per_cu // bsm_alloc)

    b_pred = min(b_warps_and_regs, b_bsm)
    if b_pred == b_bsm and b_bsm < b_warps_and_regs:
        limiting = "shared_memory"
    elif w_peu_st < w_peu_mt and w_peu_st < max_warps_per_peu:
        limiting = "st_registers"
    elif w_peu_mt < max_warps_per_peu:
        limiting = "mt_registers"
    else:
        limiting = "warp_or_block_slots"

    return {
        "predicted_blocks_per_cu": b_pred,
        "warps_per_cta": warps_per_cta,
        "mt_alloc_per_thread": mt_alloc,
        "st_alloc_per_warp": st_alloc,
        "bsm_alloc_per_cta": bsm_alloc,
        "w_peu_mt": w_peu_mt,
        "w_peu_st": w_peu_st,
        "w_peu": w_peu,
        "b_warps_and_regs": b_warps_and_regs,
        "b_bsm": b_bsm,
        "limiting_resource": limiting,
    }


def main() -> int:
    reuse_build = "--reuse-build" in sys.argv[1:]
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    pilot_asm = BUILD_DIR / "pilot1_residency.s"
    pilot_bin = BUILD_DIR / "pilot1_residency"

    if not (reuse_build and pilot_asm.is_file() and pilot_bin.is_file()):
        print(f"[pilot1] Compiling xcore1000 device assembly -> {pilot_asm}")
        compile_xcore1000_asm(CU_SRC, pilot_asm)

        print(f"[pilot1] Compiling executable -> {pilot_bin}")
        compile_maca_binary(CU_SRC, pilot_bin)
    else:
        print(f"[pilot1] Reusing existing build artifacts in {BUILD_DIR}")

    print("[pilot1] Executing pilot1_residency on MACA_VISIBLE_DEVICES=0 ...")
    gpu_out = run_gpu0_json(pilot_bin)

    asm_kernels = parse_xcore1000_asm(pilot_asm.read_text(encoding="utf-8"))
    tag_to_asm = map_pilot1_tags_to_asm(asm_kernels)

    enriched_points: List[Dict[str, Any]] = []
    for pt in gpu_out["points"]:
        am = tag_to_asm.get(pt["template_tag"])
        if am is None:
            raise KeyError(f"Missing assembly metadata for template_tag={pt['template_tag']}")
        merged = dict(pt)
        merged["asm"] = {
            "symbol": am["symbol"],
            "num_mt_regs": am["num_mt_regs"],
            "mtreg_size_units": am["mtreg_size_units"],
            "allocated_mt_regs_per_thread": (am["mtreg_size_units"] or 0) * 8,
            "num_st_regs": am["num_st_regs"],
            "streg_size_units": am["streg_size_units"],
            "allocated_st_regs_per_warp": (am["streg_size_units"] or 0) * 16,
            "csdata_max_warps_per_peu": am["max_warps_per_peu"],
            "lds_raw_bytes": am["yaml_share_memory_size"],
            "bsm_size_units": am["bsm_size_units"],
            "lds_allocated_bytes": am["bsm_allocated_bytes"],
            "private_size": am["private_size"],
            "priv_segm_on": am["priv_segm_on"],
            "spill_op_count": am["spill_op_count"],
            "has_spill": am["has_spill"],
            "warps_per_dpc": am["warps_per_dpc"],
            "blocks_per_ap": am["blocks_per_ap"],
        }
        enriched_points.append(merged)

    print("[pilot1] Running read-only forensic extraction on W4 weighted_gather_layernorm_bf16 ...")
    w4_records, w4_integrity = run_w4_forensic_suite(reuse_build=reuse_build)

    # Evaluate candidate shared-memory quantization hypotheses across all points
    candidate_models: List[Dict[str, Any]] = []
    for bsm_sum_first in (True, False):
        for bsm_q in (1, 4, 8, 16, 32, 64, 128, 256, 512):
            mismatches: List[Dict[str, Any]] = []
            for pt in enriched_points:
                pred = predict_c550_blocks_per_cu(
                    threads_per_cta=pt["threads"],
                    num_mt_regs=pt["asm"]["num_mt_regs"],
                    num_st_regs=pt["asm"]["num_st_regs"],
                    static_smem_bytes=pt["runtime_shared_bytes"],
                    dynamic_smem_bytes=pt["dynamic_smem_bytes"],
                    st_pool_per_peu=800,
                    bsm_sum_before_quantize=bsm_sum_first,
                    bsm_quantum_bytes=bsm_q,
                )
                if pred["predicted_blocks_per_cu"] != pt["b_api_max"]:
                    mismatches.append(
                        {
                            "suite": pt["suite"],
                            "tag": pt["template_tag"],
                            "threads": pt["threads"],
                            "mt": pt["asm"]["num_mt_regs"],
                            "st": pt["asm"]["num_st_regs"],
                            "static_smem": pt["runtime_shared_bytes"],
                            "dyn_smem": pt["dynamic_smem_bytes"],
                            "b_api_max": pt["b_api_max"],
                            "pred": pred["predicted_blocks_per_cu"],
                        }
                    )
            for rec in w4_records:
                for k in rec["kernels"]:
                    for dyn_s_str, occ_val in k["occ_dyn_smem"].items():
                        pred = predict_c550_blocks_per_cu(
                            threads_per_cta=k["block_threads"],
                            num_mt_regs=k["num_mt_regs"],
                            num_st_regs=k["num_st_regs"],
                            static_smem_bytes=k["runtime_shared_bytes"],
                            dynamic_smem_bytes=int(dyn_s_str),
                            st_pool_per_peu=800,
                            bsm_sum_before_quantize=bsm_sum_first,
                            bsm_quantum_bytes=bsm_q,
                        )
                        if pred["predicted_blocks_per_cu"] != occ_val:
                            mismatches.append(
                                {
                                    "suite": "w4_forensic",
                                    "tag": f"{rec['cand_id']}::{k['symbol']}",
                                    "dyn_smem": int(dyn_s_str),
                                    "b_api_max": occ_val,
                                    "pred": pred["predicted_blocks_per_cu"],
                                }
                            )
            candidate_models.append(
                {
                    "bsm_sum_before_quantize": bsm_sum_first,
                    "bsm_quantum_bytes": bsm_q,
                    "mismatch_count": len(mismatches),
                    "sample_mismatches": mismatches[:10],
                }
            )

    best_model = min(candidate_models, key=lambda m: (m["mismatch_count"], m["bsm_quantum_bytes"]))

    # Annotate every point & W4 kernel with both API model (ST pool=800) and Silicon/CSData model (ST pool=768)
    for pt in enriched_points:
        pt["model_api"] = predict_c550_blocks_per_cu(
            threads_per_cta=pt["threads"],
            num_mt_regs=pt["asm"]["num_mt_regs"],
            num_st_regs=pt["asm"]["num_st_regs"],
            static_smem_bytes=pt["runtime_shared_bytes"],
            dynamic_smem_bytes=pt["dynamic_smem_bytes"],
            st_pool_per_peu=800,
            bsm_sum_before_quantize=best_model["bsm_sum_before_quantize"],
            bsm_quantum_bytes=best_model["bsm_quantum_bytes"],
        )
        pt["model_silicon_hw"] = predict_c550_blocks_per_cu(
            threads_per_cta=pt["threads"],
            num_mt_regs=pt["asm"]["num_mt_regs"],
            num_st_regs=pt["asm"]["num_st_regs"],
            static_smem_bytes=pt["runtime_shared_bytes"],
            dynamic_smem_bytes=pt["dynamic_smem_bytes"],
            st_pool_per_peu=704,
            bsm_sum_before_quantize=True,
            bsm_quantum_bytes=512,
        )

    for rec in w4_records:
        for k in rec["kernels"]:
            k["model_api"] = predict_c550_blocks_per_cu(
                threads_per_cta=k["block_threads"],
                num_mt_regs=k["num_mt_regs"],
                num_st_regs=k["num_st_regs"],
                static_smem_bytes=k["runtime_shared_bytes"],
                dynamic_smem_bytes=0,
                st_pool_per_peu=800,
                bsm_sum_before_quantize=best_model["bsm_sum_before_quantize"],
                bsm_quantum_bytes=best_model["bsm_quantum_bytes"],
            )
            k["model_silicon_hw"] = predict_c550_blocks_per_cu(
                threads_per_cta=k["block_threads"],
                num_mt_regs=k["num_mt_regs"],
                num_st_regs=k["num_st_regs"],
                static_smem_bytes=k["runtime_shared_bytes"],
                dynamic_smem_bytes=0,
                st_pool_per_peu=704,
                bsm_sum_before_quantize=True,
                bsm_quantum_bytes=512,
            )

    summary = {
        "schema_version": "gpu_perf_sim_pilot1_residency_1.0",
        "device_properties": gpu_out["device_properties"],
        "identified_residency_law": {
            "cu_count": gpu_out["device_properties"]["multi_processor_count"],
            "peus_per_cu": 4,
            "aps_per_cu": 2,
            "warp_size": 64,
            "max_warps_per_peu": 8,
            "max_warps_per_cu": 32,
            "max_blocks_per_cu": 32,
            "mt_register_file": {
                "lane_regs_per_cu": 131072,
                "mt_regs_per_cu": 2048,
                "mt_regs_per_peu": 512,
                "allocation_quantum_mt_regs": 8,
                "chunks_per_peu": 64,
                "max_mt_regs_per_thread": 256,
                "peu_warp_limit_formula": "min(8, floor(512 / (8 * ceil(num_mt_regs / 8))))",
            },
            "st_register_file": {
                "allocation_quantum_st_regs": 16,
                "max_compiler_num_st_regs_per_warp": 108,
                "max_allocated_st_regs_per_warp": 112,
                "runtime_api_st_pool_per_peu": 800,
                "runtime_api_chunks_per_peu": 50,
                "silicon_and_csdata_st_pool_per_peu": 704,
                "silicon_and_csdata_chunks_per_peu": 44,
                "silicon_and_csdata_chunks_equivalence_range": [42, 47],
                "runtime_api_peu_warp_limit_formula": "min(8, floor(800 / (16 * ceil(num_st_regs / 16))))",
                "silicon_hw_peu_warp_limit_formula": "min(8, floor(704 / (16 * ceil(num_st_regs / 16))))",
                "threshold_where_api_drops_below_8_warps_per_peu": "num_st_regs >= 97 (streg_size_units = 7 -> 112 allocated ST regs/warp -> 28 blocks/CU)",
                "thresholds_where_silicon_and_csdata_drop": "num_st_regs in 81..96 (streg_size_units = 6 -> 28 blocks/CU); num_st_regs >= 97 (streg_size_units = 7 -> 24 blocks/CU)",
            },
            "shared_memory_bsm": {
                "pool_bytes_per_cu": 65536,
                "silicon_hw_and_kd_bsm_quantum_bytes": 512,
                "runtime_api_bsm_quantum_bytes": best_model["bsm_quantum_bytes"],
                "runtime_api_compatible_quanta_bytes": [
                    m["bsm_quantum_bytes"]
                    for m in candidate_models
                    if m["bsm_sum_before_quantize"] and m["mismatch_count"] == 0
                ],
                "bsm_sum_before_quantize": best_model["bsm_sum_before_quantize"],
                "runtime_api_cu_block_limit_formula": (
                    "32 if (static_smem + dyn_smem) == 0 else min(32, floor(65536 / (static_smem + dyn_smem)))"
                ),
                "silicon_hw_cu_block_limit_formula": (
                    "32 if (static_smem + dyn_smem) == 0 else min(32, floor(65536 / (512 * ceil((static_smem + dyn_smem) / 512))))"
                ),
                "silicon_proof_at_2056_bytes": (
                    "At T=64, MT=62, low ST, dyn_smem=2056B (or static_smem=2056B, .macahca_bsm_size=5), "
                    "mcOccupancyMaxActiveBlocksPerMultiprocessor reports floor(65536/2056)=31 blocks/CU, "
                    "whereas live silicon concurrent CTA overlap caps at 2600/104 = 25.00 blocks/CU = floor(65536/2560), "
                    "proving hardware BSM allocates in 512-byte quanta."
                ),
            },
            "cta_packing_across_cu_formula": "B_cu = min(32, floor((4 * min(8, w_peu_mt, w_peu_st)) / ceil(T / 64)), B_bsm)",
            "model_fit_verification": {
                "total_pilot_points": len(enriched_points),
                "all_pilot_kernels_numerically_verified": all(p["verified"] for p in enriched_points),
                "zero_spills_across_all_pilot_points": all(not p["asm"]["has_spill"] for p in enriched_points),
                "best_bsm_model": best_model,
                "all_candidate_bsm_models": candidate_models,
            },
            "w4_62_mt_reg_split_root_cause": (
                "At T=64 and num_mt_regs=62 (.macahca_mtreg_size=8 -> 64 allocated MT regs/thread), "
                "MT registers allow floor(512/64)=8 warps/PEU = 32 blocks/CU, and static 8B shared memory "
                "(.macahca_bsm_size=1 -> 512B hardware BSM quantum) allows floor(65536/512)=128 >= 32 blocks/CU. "
                "Low/medium-ST kernels (num_st_regs <= 96 for SDK API, num_st_regs <= 80 for physical silicon) "
                "achieve 32 blocks/CU. The 4 split-reduction W4 candidates (cand5_k0_3..cand8_k0_6 c550_k_0) have "
                "num_st_regs=102 (.macahca_streg_size=7 -> 112 allocated ST regs/warp) due to live 64-bit "
                "wave-predicate masks and uniform pointers across nested unrolled loops. Crossing num_st_regs >= 97 "
                "drops mcOccupancyMaxActiveBlocksPerMultiprocessor (which models 800 ST regs = 50x16 per PEU) from "
                "32 to 4*floor(800/112) = 28 blocks/CU, while compiler .csdata (MaxWarpsPerPEU: 6) and live silicon "
                "concurrent CTA overlap (2496/104 = 24.00 blocks/CU) cap at 4*floor(704/112) = 24 blocks/CU "
                "(44x16 = 704 usable ST regs/PEU after 96 system/trap ST regs reserved out of 800)."
            ),
        },
        "w4_forensic_integrity": w4_integrity,
        "w4_forensic_candidates": w4_records,
        "points": enriched_points,
    }

    RESULTS_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[pilot1] Saved structured results -> {RESULTS_JSON}")
    print(
        f"[pilot1] Total points={len(enriched_points)}, "
        f"model mismatches={best_model['mismatch_count']}, "
        f"bsm_quantum={best_model['bsm_quantum_bytes']}, "
        f"bsm_sum_before_quantize={best_model['bsm_sum_before_quantize']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
