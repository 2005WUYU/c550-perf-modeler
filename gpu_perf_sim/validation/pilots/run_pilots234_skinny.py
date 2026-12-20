#!/usr/bin/env python3
"""Build, assemble (.s), execute (on GPU 1), and analyze Pilots 2, 3, and 4 (Skinny GEMV Causal Identification)."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PILOTS_DIR = Path(__file__).resolve().parent
BUILD_DIR = PILOTS_DIR.parents[1] / "build" / "pilots_skinny"
RESULTS_JSON = PILOTS_DIR / "pilots234_skinny_results.json"

MXCC_PATH = Path("/opt/maca/mxgpu_llvm/bin/mxcc")
MACA_INCLUDE_DIR = Path("/opt/maca/include")
MACA_LIB_DIR = Path("/opt/maca/lib")

XCORE1000_CC1_BASE: Tuple[str, ...] = (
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
)

XCORE1000_CC1_TAIL: Tuple[str, ...] = (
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
    f"-I{PILOTS_DIR}",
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
    "-x",
    "maca",
)

_FUNC_TYPE_RE = re.compile(r"\.type\s+([A-Za-z_.$][A-Za-z0-9_.$]*),\s*@function\b")
_FUNC_LABEL_RE = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):(?:\s*;(.*))?$")
_FUNC_SIZE_RE = re.compile(r"\.size\s+([A-Za-z_.$][A-Za-z0-9_.$]*),")
_CSDATA_SECTION_RE = re.compile(r'\.section\s+\.MetaXGPU\.csdata(?:\."([^"]+)")?')
_SPILL_INST_RE = re.compile(r"^\s*(?:stl_|ldl_|stx_|ldx_)")
_LDG_B128_RE = re.compile(r"^\s*ldg_b128\b")
_LDG_ANY_RE = re.compile(r"^\s*ldg_[A-Za-z0-9_]+\b")
_STG_B128_RE = re.compile(r"^\s*stg_b128\b")
_STG_ANY_RE = re.compile(r"^\s*stg_[A-Za-z0-9_]+\b")
_BPERM_RE = re.compile(r"\bsm_bperm_b32\b")
_FMA_RE = re.compile(r"^\s*(?:v_fma|fma|v_mad|mad)[A-Za-z0-9_]*\b")
_BARRIER_RE = re.compile(r"^\s*(?:s_barrier|barrier|bar_)[A-Za-z0-9_]*\b")

_RU_FUNC_RE = re.compile(r"Function properties for\s+([A-Za-z_.$][A-Za-z0-9_.$]*)")
_RU_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")
_RU_USED_RE = re.compile(
    r"Used\s+(\d+)\s+MTregisters,\s+(\d+)\s+STregisters,\s+(\d+)\s+bytes\s+shared\s+mem"
)
_RU_WARPS_RE = re.compile(r"staticMaxWarps/PEU\s*:\s*(\d+)")


def parse_resource_usage(text: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    cur_sym: Optional[str] = None
    for line in text.splitlines():
        m_fn = _RU_FUNC_RE.search(line)
        if m_fn:
            cur_sym = m_fn.group(1)
            out.setdefault(cur_sym, {})
            continue
        if cur_sym is None:
            continue
        m_st = _RU_STACK_RE.search(line)
        if m_st:
            out[cur_sym]["stack_frame_bytes"] = int(m_st.group(1))
        m_used = _RU_USED_RE.search(line)
        if m_used:
            out[cur_sym]["resource_mt_regs"] = int(m_used.group(1))
            out[cur_sym]["resource_st_regs"] = int(m_used.group(2))
            out[cur_sym]["resource_bsm_bytes"] = int(m_used.group(3))
        m_w = _RU_WARPS_RE.search(line)
        if m_w:
            out[cur_sym]["static_max_warps_per_peu"] = int(m_w.group(1))
    return out


def _empty_asm_state() -> Dict[str, Any]:
    return {
        "num_mt_regs": None,
        "num_st_regs": None,
        "max_warps_per_peu": None,
        "private_size": 0,
        "priv_segm_on": 0,
        "streg_prvt_segm_size_on": 0,
        "bsm_size_units": 0,
        "code_len_bytes": None,
        "ldg_b128_count": 0,
        "ldg_total_count": 0,
        "stg_b128_count": 0,
        "stg_total_count": 0,
        "sm_bperm_b32_count": 0,
        "fma_inst_count": 0,
        "barrier_inst_count": 0,
        "spill_op_count": 0,
    }


def _parse_csdata_line(stripped: str, meta: Dict[str, Any]) -> None:
    if "NumMTRegsForWarps/PEU:" in stripped or "NumMTRegs:" in stripped:
        val = int(stripped.split(":")[-1].strip())
        meta["num_mt_regs"] = val if meta["num_mt_regs"] is None else max(meta["num_mt_regs"], val)
    elif "NumSTRegsForWarps/PEU:" in stripped or "NumSTRegs:" in stripped:
        val = int(stripped.split(":")[-1].strip())
        meta["num_st_regs"] = val if meta["num_st_regs"] is None else max(meta["num_st_regs"], val)
    elif "MaxWarpsPerPEU:" in stripped:
        meta["max_warps_per_peu"] = int(stripped.split(":")[-1].strip())
    elif "PrivateSize:" in stripped:
        meta["private_size"] = int(stripped.split(":")[-1].strip())
    elif "codeLenInByte" in stripped:
        rhs = stripped.split("=")[-1] if "=" in stripped else stripped.split(":")[-1]
        meta["code_len_bytes"] = int(rhs.strip())
    elif stripped.startswith(".macahca_priv_segm_on"):
        meta["priv_segm_on"] = int(stripped.split()[-1])
    elif stripped.startswith(".macahca_bsm_size"):
        meta["bsm_size_units"] = int(stripped.split()[-1])
    elif stripped.startswith(".macahca_streg_prvt_segm_size_on"):
        meta["streg_prvt_segm_size_on"] = int(stripped.split()[-1])


def _parse_metaxgpu_yaml(asm_text: str) -> Dict[str, Dict[str, int]]:
    yaml_meta: Dict[str, Dict[str, int]] = {}
    in_yaml = False
    cur_item: Optional[Dict[str, int]] = None
    cur_name: Optional[str] = None

    def _flush() -> None:
        if cur_name and cur_item is not None:
            yaml_meta[cur_name] = dict(cur_item)

    for line in asm_text.splitlines():
        s = line.strip()
        if s == ".metaxgpu_metadata":
            in_yaml = True
            continue
        if s == ".end_metaxgpu_metadata":
            _flush()
            in_yaml = False
            continue
        if not in_yaml:
            continue
        if s.startswith("- .args:") or s.startswith("- .dcompcapab:") or (
            s.startswith("- .") and ":" in s and not line.startswith("    ")
        ):
            _flush()
            cur_item = {}
            cur_name = None
        if cur_item is None and (s.startswith(".mtreg_count:") or s.startswith(".name:") or s.startswith("- .")):
            cur_item = {}
        if cur_item is None:
            continue
        if s.startswith(".name:"):
            cur_name = s.split(":", 1)[1].strip()
        elif s.startswith(".mtreg_count:"):
            cur_item["mtreg_count"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".streg_count:"):
            cur_item["streg_count"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".private_memory_size:"):
            cur_item["private_memory_size"] = int(s.split(":", 1)[1].strip())
        elif s.startswith(".share_memory_size:"):
            cur_item["share_memory_size"] = int(s.split(":", 1)[1].strip())

    _flush()
    return yaml_meta


def parse_xcore1000_asm(asm_text: str, resource_usage: Mapping[str, Mapping[str, int]]) -> Dict[str, Dict[str, Any]]:
    raw: Dict[str, Dict[str, Any]] = {}
    declared_funcs: set[str] = set()
    cur_func: Optional[str] = None
    last_func: Optional[str] = None
    cur_csdata: Optional[str] = None

    for line in asm_text.splitlines():
        stripped = line.strip()
        m_ft = _FUNC_TYPE_RE.search(stripped)
        if m_ft:
            declared_funcs.add(m_ft.group(1))
            continue

        m_lbl = _FUNC_LABEL_RE.match(line)
        if m_lbl and cur_func is None:
            lbl_sym = m_lbl.group(1)
            comment = m_lbl.group(2) or ""
            if (
                lbl_sym in declared_funcs
                or "-- Begin function" in line
                or re.search(rf"@{re.escape(lbl_sym)}\b", comment)
            ):
                cur_func = lbl_sym
                last_func = lbl_sym
                raw.setdefault(cur_func, _empty_asm_state())
                cur_csdata = None
                continue

        if cur_func is not None:
            m_size = _FUNC_SIZE_RE.match(stripped)
            if m_size and m_size.group(1) == cur_func:
                last_func = cur_func
                cur_func = None
                continue
            if stripped.startswith(".macahca_"):
                _parse_csdata_line(stripped, raw[cur_func])
                continue
            if _LDG_B128_RE.match(stripped):
                raw[cur_func]["ldg_b128_count"] += 1
            if _LDG_ANY_RE.match(stripped):
                raw[cur_func]["ldg_total_count"] += 1
            if _STG_B128_RE.match(stripped):
                raw[cur_func]["stg_b128_count"] += 1
            if _STG_ANY_RE.match(stripped):
                raw[cur_func]["stg_total_count"] += 1
            if _BPERM_RE.search(stripped):
                raw[cur_func]["sm_bperm_b32_count"] += 1
            if _FMA_RE.match(stripped):
                raw[cur_func]["fma_inst_count"] += 1
            if _BARRIER_RE.match(stripped):
                raw[cur_func]["barrier_inst_count"] += 1
            if _SPILL_INST_RE.match(stripped):
                raw[cur_func]["spill_op_count"] += 1
            continue

        m_cs = _CSDATA_SECTION_RE.search(line)
        if m_cs:
            cs_sym = m_cs.group(1) or last_func
            if cs_sym is not None:
                cur_csdata = cs_sym
                raw.setdefault(cur_csdata, _empty_asm_state())
            continue

        if cur_csdata is not None:
            if (
                stripped.startswith(".section")
                or stripped.startswith(".ident")
                or stripped.startswith(".protected")
                or stripped.startswith(".globl")
                or stripped.startswith(".type")
            ):
                cur_csdata = None
                continue
            _parse_csdata_line(stripped, raw[cur_csdata])

    yaml_meta = _parse_metaxgpu_yaml(asm_text)
    for y_sym, y_info in yaml_meta.items():
        st = raw.setdefault(y_sym, _empty_asm_state())
        if st["num_mt_regs"] is None and "mtreg_count" in y_info:
            st["num_mt_regs"] = y_info["mtreg_count"]
        if st["num_st_regs"] is None and "streg_count" in y_info:
            st["num_st_regs"] = y_info["streg_count"]
        if st["private_size"] == 0 and "private_memory_size" in y_info:
            st["private_size"] = y_info["private_memory_size"]
        if st["bsm_size_units"] == 0 and "share_memory_size" in y_info:
            st["_yaml_bsm_bytes"] = y_info["share_memory_size"]

    parsed: Dict[str, Dict[str, Any]] = {}
    for sym, st in raw.items():
        ru = resource_usage.get(sym, {})
        bsm_units = int(st["bsm_size_units"])
        bsm_bytes = max(
            bsm_units * 512,
            int(st.get("_yaml_bsm_bytes", 0)),
            int(ru.get("resource_bsm_bytes", 0)),
        )
        mt_regs = st["num_mt_regs"] if st["num_mt_regs"] is not None else ru.get("resource_mt_regs")
        st_regs = st["num_st_regs"] if st["num_st_regs"] is not None else ru.get("resource_st_regs")
        max_warps = (
            st["max_warps_per_peu"]
            if st["max_warps_per_peu"] is not None
            else ru.get("static_max_warps_per_peu")
        )
        stack_b = ru.get("stack_frame_bytes", 0)
        spills = (
            int(st["private_size"]) > 0
            or int(st["priv_segm_on"]) > 0
            or int(st["spill_op_count"]) > 0
            or (stack_b is not None and stack_b > 0)
        )
        parsed[sym] = {
            "symbol": sym,
            "num_mt_regs": mt_regs,
            "num_st_regs": st_regs,
            "max_warps_per_peu": max_warps,
            "spills": spills,
            "spill_op_count": int(st["spill_op_count"]),
            "private_size_bytes": int(st["private_size"]),
            "priv_segm_on": int(st["priv_segm_on"]),
            "stack_frame_bytes": int(stack_b) if stack_b is not None else 0,
            "bsm_bytes": bsm_bytes,
            "resource_bsm_bytes": int(ru.get("resource_bsm_bytes", 0)),
            "code_len_bytes": st["code_len_bytes"],
            "ldg_b128_count": int(st["ldg_b128_count"]),
            "ldg_total_count": int(st["ldg_total_count"]),
            "stg_b128_count": int(st["stg_b128_count"]),
            "stg_total_count": int(st["stg_total_count"]),
            "sm_bperm_b32_count": int(st["sm_bperm_b32_count"]),
            "fma_inst_count": int(st["fma_inst_count"]),
            "barrier_inst_count": int(st["barrier_inst_count"]),
        }
    return parsed


def compile_and_assemble(cu_path: Path, bin_path: Path, asm_path: Path, ru_path: Path, rebuild_bin: bool) -> Dict[str, Dict[str, Any]]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if rebuild_bin or not bin_path.exists() or not ru_path.exists():
        cmd = [
            str(MXCC_PATH),
            "-gcc-version=11",
            "-x",
            "maca",
            "-std=c++17",
            "-O3",
            "-resource-usage",
            f"-I{MACA_INCLUDE_DIR}",
            f"-I{PILOTS_DIR}",
            str(cu_path),
            f"-L{MACA_LIB_DIR}",
            f"-Wl,-rpath,{MACA_LIB_DIR}",
            "-lmcruntime",
            "-lmcblas",
            "-o",
            str(bin_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        ru_path.write_text(proc.stderr + "\n" + proc.stdout, encoding="utf-8")

    if rebuild_bin or not asm_path.exists():
        asm_cmd = [
            str(MXCC_PATH),
            *XCORE1000_CC1_BASE,
            "-main-file-name",
            cu_path.name,
            *XCORE1000_CC1_TAIL,
            "-o",
            str(asm_path),
            str(cu_path),
        ]
        subprocess.run(asm_cmd, capture_output=True, text=True, check=True)

    ru_map = parse_resource_usage(ru_path.read_text(encoding="utf-8"))
    asm_text = asm_path.read_text(encoding="utf-8")
    return parse_xcore1000_asm(asm_text, ru_map)


def run_pilot_binary(bin_path: Path, json_out: Path, rerun: bool) -> Dict[str, Any]:
    if rerun or not json_out.exists():
        env = dict(os.environ)
        env["MACA_VISIBLE_DEVICES"] = "1"
        subprocess.run([str(bin_path), "--json-out", str(json_out)], env=env, check=True)
    return json.loads(json_out.read_text(encoding="utf-8"))


def compute_factorial_2x4_effects(variants: Sequence[Mapping[str, Any]], metric_key: str) -> Dict[str, Any]:
    """Compute exact 2^4 orthogonal contrasts on ln(T) across all 16 cells and across the 3 replicate blocks."""
    # Coding:
    # A (split_k):         -1 -> 8,    +1 -> 16
    # B (threads_per_cta): -1 -> 128,  +1 -> 256
    # C (scratch_m_pitch): -1 -> 1,    +1 -> 16
    # D (b_ld):            -1 -> 4096, +1 -> 4160
    assert len(variants) == 16, f"Expected 16 factorial cells, got {len(variants)}"

    cells = []
    num_blocks = len(variants[0]["timings_us"][metric_key]["block_medians_us"])
    for v in variants:
        xa = 1 if int(v["split_k"]) == 16 else -1
        xb = 1 if int(v["threads_per_cta"]) == 256 else -1
        xc = 1 if int(v["scratch_m_pitch"]) == 16 else -1
        xd = 1 if int(v["b_ld"]) == 4160 else -1
        t_med = float(v["timings_us"][metric_key]["pooled_median_us"])
        b_meds = [float(x) for x in v["timings_us"][metric_key]["block_medians_us"]]
        cells.append(
            {
                "id": v["id"],
                "signs": {"A": xa, "B": xb, "C": xc, "D": xd},
                "y_ln": math.log(t_med),
                "y_blocks_ln": [math.log(x) for x in b_meds],
                "t_us": t_med,
            }
        )

    grand_mean_ln = sum(c["y_ln"] for c in cells) / 16.0
    ss_total = sum((c["y_ln"] - grand_mean_ln) ** 2 for c in cells)

    factor_labels = {
        "A": "split_k (8 -> 16)",
        "B": "threads_per_cta (128 -> 256)",
        "C": "scratch_m_pitch (1 -> 16)",
        "D": "b_ld (4096 -> 4160)",
    }

    term_tuples: List[Tuple[str, ...]] = []
    for r in (1, 2, 3, 4):
        term_tuples.extend(itertools.combinations(("A", "B", "C", "D"), r))

    effects: Dict[str, Any] = {}
    main_effects: Dict[str, Any] = {}
    two_way_effects: Dict[str, Any] = {}
    higher_order_effects: Dict[str, Any] = {}

    for tup in term_tuples:
        tname = "*".join(tup)
        desc = " x ".join(factor_labels[k] for k in tup)

        def _contrast(y_key: str, blk_idx: Optional[int] = None) -> float:
            acc = 0.0
            for c in cells:
                prod = 1
                for f in tup:
                    prod *= c["signs"][f]
                yv = c["y_ln"] if blk_idx is None else c["y_blocks_ln"][blk_idx]
                acc += prod * yv
            return acc / 8.0  # mean(+1) - mean(-1), since 8 cells have +1 and 8 have -1

        eff_ln = _contrast("y_ln", None)
        blk_effs = [_contrast("y_blocks_ln", bi) for bi in range(num_blocks)]
        blk_se = (
            statistics.stdev(blk_effs) / math.sqrt(num_blocks)
            if num_blocks >= 2
            else 0.0
        )
        t_stat = abs(eff_ln) / blk_se if blk_se > 1e-12 else float("inf")
        # For N=16 orthogonal +/-1 contrast, sum_u (x_u)^2 = 16, beta = eff_ln / 2, SS = 16 * beta^2 = 4 * eff_ln^2
        ss_term = 4.0 * (eff_ln ** 2)
        ss_pct = (100.0 * ss_term / ss_total) if ss_total > 0 else 0.0
        entry = {
            "term": tname,
            "order": len(tup),
            "description": desc,
            "effect_ln": round(eff_ln, 6),
            "half_effect_beta_ln": round(eff_ln / 2.0, 6),
            "geom_multiplier_high_over_low": round(math.exp(eff_ln), 6),
            "pct_change_high_vs_low": round(100.0 * (math.exp(eff_ln) - 1.0), 3),
            "sum_of_squares_ln2": round(ss_term, 8),
            "variance_share_pct": round(ss_pct, 3),
            "block_effects_ln": [round(x, 6) for x in blk_effs],
            "replicate_se_ln": round(blk_se, 6),
            "t_stat_abs": round(t_stat, 2) if math.isfinite(t_stat) else 1e9,
        }
        effects[tname] = entry
        if len(tup) == 1:
            main_effects[tname] = entry
        elif len(tup) == 2:
            two_way_effects[tname] = entry
        else:
            higher_order_effects[tname] = entry

    # Exact path decomposition between cand2 (A=-1, B=+1, C=+1, D=-1) and cand0 (A=+1, B=-1, C=-1, D=-1)
    cand0_signs = {"A": +1, "B": -1, "C": -1, "D": -1}
    cand2_signs = {"A": -1, "B": +1, "C": +1, "D": -1}
    cand0_cell = next(c for c in cells if c["signs"] == cand0_signs)
    cand2_cell = next(c for c in cells if c["signs"] == cand2_signs)
    cand0_minus_cand2_contribs: Dict[str, float] = {}
    reconstructed_delta_ln = 0.0
    for tup in term_tuples:
        tname = "*".join(tup)
        s0 = 1
        s2 = 1
        for f in tup:
            s0 *= cand0_signs[f]
            s2 *= cand2_signs[f]
        beta = effects[tname]["effect_ln"] / 2.0
        contrib = beta * (s0 - s2)
        cand0_minus_cand2_contribs[tname] = round(contrib, 6)
        reconstructed_delta_ln += contrib

    return {
        "metric": metric_key,
        "coding": {
            "A_split_k": {"low_-1": 8, "high_+1": 16},
            "B_threads_per_cta": {"low_-1": 128, "high_+1": 256},
            "C_scratch_m_pitch": {"low_-1": 1, "high_+1": 16},
            "D_b_ld": {"low_-1": 4096, "high_+1": 4160},
        },
        "grand_mean_ln": round(grand_mean_ln, 6),
        "grand_geom_mean_us": round(math.exp(grand_mean_ln), 4),
        "total_sum_of_squares_ln2": round(ss_total, 8),
        "main_effects": main_effects,
        "two_way_interactions": two_way_effects,
        "higher_order_interactions": higher_order_effects,
        "cand0_minus_cand2_ln_decomposition": {
            "cand0_id": cand0_cell["id"],
            "cand2_id": cand2_cell["id"],
            "cand0_us": round(cand0_cell["t_us"], 4),
            "cand2_us": round(cand2_cell["t_us"], 4),
            "actual_delta_ln": round(cand0_cell["y_ln"] - cand2_cell["y_ln"], 6),
            "reconstructed_delta_ln": round(reconstructed_delta_ln, 6),
            "term_contributions_ln": cand0_minus_cand2_contribs,
        },
    }


def build_results(rebuild: bool = False, rerun: bool = False) -> Dict[str, Any]:
    p2_asm = compile_and_assemble(
        PILOTS_DIR / "c550_skinny_phase_dissection.cu",
        BUILD_DIR / "c550_skinny_phase_dissection",
        BUILD_DIR / "c550_skinny_phase_dissection.s",
        BUILD_DIR / "p2_resource_usage.txt",
        rebuild_bin=rebuild,
    )
    p3_asm = compile_and_assemble(
        PILOTS_DIR / "c550_skinny_factorial16.cu",
        BUILD_DIR / "c550_skinny_factorial16",
        BUILD_DIR / "c550_skinny_factorial16.s",
        BUILD_DIR / "p3_resource_usage.txt",
        rebuild_bin=rebuild,
    )
    p4_asm = compile_and_assemble(
        PILOTS_DIR / "c550_skinny_mechanism_controls.cu",
        BUILD_DIR / "c550_skinny_mechanism_controls",
        BUILD_DIR / "c550_skinny_mechanism_controls.s",
        BUILD_DIR / "p4_resource_usage.txt",
        rebuild_bin=rebuild,
    )

    p2_data = run_pilot_binary(
        BUILD_DIR / "c550_skinny_phase_dissection",
        BUILD_DIR / "pilot2_out.json",
        rerun=rerun,
    )
    p3_data = run_pilot_binary(
        BUILD_DIR / "c550_skinny_factorial16",
        BUILD_DIR / "pilot3_out.json",
        rerun=rerun,
    )
    p4_data = run_pilot_binary(
        BUILD_DIR / "c550_skinny_mechanism_controls",
        BUILD_DIR / "pilot4_out.json",
        rerun=rerun,
    )

    # Attach .s metadata to Pilot 2
    for cand in p2_data["candidates"].values():
        for rk in cand["runtime_kernels"]:
            rk["asm_metadata"] = p2_asm.get(rk["symbol"], {})
    p2_data["asm_kernels"] = p2_asm

    # Attach .s metadata & factorial ANOVA to Pilot 3
    for v in p3_data["variants"]:
        v["asm_main"] = p3_asm.get(v["main_symbol"], {})
        v["asm_merge"] = p3_asm.get(v["merge_symbol"], {})
    p3_data["asm_kernels"] = p3_asm
    p3_data["factorial_effects"] = {
        "log_T_main_batched16": compute_factorial_2x4_effects(p3_data["variants"], "main_batched16"),
        "log_T_merge_batched16": compute_factorial_2x4_effects(p3_data["variants"], "merge_batched16"),
        "log_T_full_batched16": compute_factorial_2x4_effects(p3_data["variants"], "full_batched16"),
        "log_T_main_single": compute_factorial_2x4_effects(p3_data["variants"], "main_single"),
        "log_T_merge_single": compute_factorial_2x4_effects(p3_data["variants"], "merge_single"),
        "log_T_full_single": compute_factorial_2x4_effects(p3_data["variants"], "full_single"),
    }

    # Attach .s metadata to Pilot 4
    for rk in p4_data["runtime_kernels"]:
        rk["asm_metadata"] = p4_asm.get(rk["symbol"], {})
    p4_data["asm_kernels"] = p4_asm

    combined = {
        "schema_version": "1.0",
        "experiment": "Phase 0 Part B — Skinny GEMV (M=1, N=6144, K=4096 FP16) Causal Identification on MetaX C550",
        "gpu_isolation": {
            "env_MACA_VISIBLE_DEVICES": "1",
            "verified_physical_gpu_index": 1,
            "verified_pci_bus_id_hex": "0x34",
            "device_properties": p2_data["device"],
        },
        "pilot2_phase_dissection": p2_data,
        "pilot3_factorial16": p3_data,
        "pilot4_mechanism_controls": p4_data,
    }

    RESULTS_JSON.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    return combined


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="Force recompile binaries and .s assembly")
    ap.add_argument("--rerun", action="store_true", help="Force re-execute binaries on GPU 1")
    args = ap.parse_args()
    res = build_results(rebuild=args.rebuild, rerun=args.rerun)
    print(f"Wrote {RESULTS_JSON} ({RESULTS_JSON.stat().st_size} bytes)")
    p2_cmp = res["pilot2_phase_dissection"]["comparison_cand0_vs_cand2"]
    print("Pilot 2 cand0 vs cand2:", json.dumps(p2_cmp, indent=2))
    for k in ("log_T_main_batched16", "log_T_merge_batched16", "log_T_full_batched16"):
        fe = res["pilot3_factorial16"]["factorial_effects"][k]
        print(f"=== Pilot 3 Factorial Effects: {k} (SS_total={fe['total_sum_of_squares_ln2']}) ===")
        for tname, info in {**fe["main_effects"], **fe["two_way_interactions"]}.items():
            print(
                f"  {tname:4s}: effect_ln={info['effect_ln']:+.5f}, mult={info['geom_multiplier_high_over_low']:.4f}x, "
                f"SS_share={info['variance_share_pct']:6.2f}%, SE={info['replicate_se_ln']:.5f}"
            )


if __name__ == "__main__":
    main()
