"""MetaX MACA (mxcc / xcore1000) compilation and device assembly metadata & instruction parser."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


DEFAULT_MXCC_PATH: Path = Path("/opt/maca/mxgpu_llvm/bin/mxcc")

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
_ANY_LABEL_RE = re.compile(r"^[A-Za-z0-9_.$]+:$")
_FUNC_SIZE_RE = re.compile(r"\.size\s+([A-Za-z_.$][A-Za-z0-9_.$]*),")
_SPILL_MNEMONICS = ("stl_", "ldl_", "stx_", "ldx_")
_WORD_BSM_RE = re.compile(r"\bbsm\b")
_GVMCNT_RE = re.compile(r"\bgvmcnt\s*\(")
_BSMCNT_RE = re.compile(r"\bbsmcnt\s*\(")


def sha256_file(path: Union[str, Path]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_mxcc_version(mxcc_path: Union[str, Path] = DEFAULT_MXCC_PATH) -> str:
    res = subprocess.run(
        [str(mxcc_path), "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    first_line = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), "")
    return first_line or res.stdout.strip()


def compile_xcore1000_assembly(
    src_path: Union[str, Path],
    asm_out: Union[str, Path],
    *,
    include_dirs: Sequence[Union[str, Path]] = (),
    extra_cc1_flags: Sequence[str] = (),
    mxcc_path: Union[str, Path] = DEFAULT_MXCC_PATH,
) -> Path:
    """Emit native xcore1000 device assembly (`.s`) using `mxcc -cc1 -target-cpu xcore1000 -S`."""
    cu_path = Path(src_path).resolve()
    out_path = Path(asm_out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inc_flags = [f"-I{Path(inc).resolve()}" for inc in include_dirs]
    cmd = [
        str(mxcc_path),
        *XCORE1000_CC1_FLAGS,
        *inc_flags,
        *extra_cc1_flags,
        "-main-file-name",
        cu_path.name,
        "-o",
        str(out_path),
        "-x",
        "maca",
        str(cu_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_path


def compile_maca_binary(
    src_path: Union[str, Path],
    bin_out: Union[str, Path],
    *,
    include_dirs: Sequence[Union[str, Path]] = (),
    extra_flags: Sequence[str] = (),
    mxcc_path: Union[str, Path] = DEFAULT_MXCC_PATH,
) -> Path:
    """Compile a host+device MACA executable using `mxcc -x maca -std=c++17 -O3`."""
    cu_path = Path(src_path).resolve()
    out_path = Path(bin_out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inc_flags = [f"-I{Path(inc).resolve()}" for inc in include_dirs]
    cmd = [
        str(mxcc_path),
        "-gcc-version=11",
        "-x",
        "maca",
        "-std=c++17",
        "-O3",
        "-I/opt/maca/include",
        *inc_flags,
        *extra_flags,
        str(cu_path),
        "-L/opt/maca/lib",
        "-Wl,-rpath,/opt/maca/lib",
        "-lmcruntime",
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_path


def _new_instruction_counts() -> Dict[str, int]:
    return {
        "total_instructions": 0,
        "ldg_b128": 0,
        "ldg_bsm": 0,
        "ldg": 0,
        "stg": 0,
        "lds": 0,
        "sts": 0,
        "bsm": 0,
        "mma": 0,
        "fma": 0,
        "barrier": 0,
        "bperm": 0,
        "gvmcnt": 0,
        "bsmcnt": 0,
        "spill_ops": 0,
    }


def _classify_instruction(inst_no_comment: str, counts: Dict[str, int], hist: Dict[str, int]) -> int:
    tokens = inst_no_comment.replace(",", " ").split()
    if not tokens:
        return 0
    mnemonic = tokens[0]
    counts["total_instructions"] += 1
    hist[mnemonic] = hist.get(mnemonic, 0) + 1

    spill_inc = 0
    if mnemonic.startswith(_SPILL_MNEMONICS):
        counts["spill_ops"] += 1
        spill_inc = 1

    has_bsm_mod = bool(_WORD_BSM_RE.search(inst_no_comment))
    if mnemonic == "ldg_b128":
        counts["ldg_b128"] += 1
    if mnemonic.startswith("ldg_"):
        counts["ldg"] += 1
        if has_bsm_mod:
            counts["ldg_bsm"] += 1
            counts["bsm"] += 1
    elif mnemonic.startswith("stg_"):
        counts["stg"] += 1
    elif mnemonic.startswith("lds_"):
        counts["lds"] += 1
        counts["bsm"] += 1
    elif mnemonic.startswith("sts_"):
        counts["sts"] += 1
        counts["bsm"] += 1
    elif mnemonic.startswith("atomic_") and has_bsm_mod:
        counts["bsm"] += 1

    if mnemonic.startswith("mma_"):
        counts["mma"] += 1

    if (
        mnemonic.startswith(("fma_", "fmac_", "pk_fma_", "pk_fmac_"))
        or "_fma_" in mnemonic
        or "_fmac_" in mnemonic
    ):
        counts["fma"] += 1

    if mnemonic == "barrier" or mnemonic.startswith("barrier_"):
        counts["barrier"] += 1

    if "bperm" in mnemonic:
        counts["bperm"] += 1

    if _GVMCNT_RE.search(inst_no_comment):
        counts["gvmcnt"] += 1
    if _BSMCNT_RE.search(inst_no_comment):
        counts["bsmcnt"] += 1

    return spill_inc


def parse_xcore1000_asm(asm_text: str) -> Dict[str, Dict[str, Any]]:
    """Parse xcore1000 `.s` text into per-function/kernel resource and instruction metadata."""
    functions: Dict[str, Dict[str, Any]] = {}
    declared_funcs: set[str] = set()
    cur_func: Optional[str] = None
    cur_kd_sym: Optional[str] = None
    cur_csdata_sym: Optional[str] = None
    last_func_sym: Optional[str] = None
    in_yaml_block = False

    def _ensure(sym: str) -> Dict[str, Any]:
        return functions.setdefault(
            sym,
            {
                "symbol": sym,
                "is_kernel": False,
                "num_mt_regs": None,
                "mtreg_size_units": None,
                "allocated_mt_regs_per_thread": None,
                "num_st_regs": None,
                "streg_size_units": None,
                "allocated_st_regs_per_warp": None,
                "max_warps_per_peu": None,
                "lds_raw_bytes": 0,
                "bsm_size": 0,
                "bsm_size_units": 0,
                "bsm_allocated_bytes": 0,
                "max_block_size": None,
                "private_size": 0,
                "priv_segm_on": 0,
                "streg_prvt_segm_size_on": 0,
                "spill_op_count": 0,
                "has_spill": False,
                "spills": {},
                "warps_per_dpc": None,
                "blocks_per_ap": None,
                "code_len_bytes": None,
                "instruction_counts": _new_instruction_counts(),
                "mnemonic_histogram": {},
            },
        )

    for line in asm_text.splitlines():
        s = line.strip()
        if not s:
            continue

        if s == ".metaxgpu_metadata":
            in_yaml_block = True
            continue
        if s == ".end_metaxgpu_metadata":
            in_yaml_block = False
            continue
        if in_yaml_block:
            continue

        m_ft = _FUNC_TYPE_RE.search(s)
        if m_ft:
            declared_funcs.add(m_ft.group(1))
            continue

        if s.startswith(".macahca_kernel "):
            cur_kd_sym = s.split()[1]
            last_func_sym = cur_kd_sym
            st = _ensure(cur_kd_sym)
            st["is_kernel"] = True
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
                    st["bsm_size"] = val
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
            cur_csdata_sym = last_func_sym
            continue

        if cur_csdata_sym is not None:
            if s.startswith(
                (".text", ".type", ".protected", ".globl", ".weak", ".section", ".ident", ".local", ".comm")
            ):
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
                last_func_sym = lbl_sym
                _ensure(cur_func)
                continue

        if cur_func is not None:
            m_sz = _FUNC_SIZE_RE.match(s)
            if m_sz and m_sz.group(1) == cur_func:
                last_func_sym = cur_func
                cur_func = None
                continue

            no_comment = s.split(";", 1)[0].strip()
            if not no_comment or no_comment.startswith(".") or _ANY_LABEL_RE.match(no_comment):
                continue

            st = _ensure(cur_func)
            spill_inc = _classify_instruction(
                no_comment, st["instruction_counts"], st["mnemonic_histogram"]
            )
            st["spill_op_count"] += spill_inc

    # Parse trailing .metaxgpu_metadata YAML section
    in_yaml = False
    cur_item: Optional[Dict[str, Any]] = None
    cur_name: Optional[str] = None

    def _flush_yaml() -> None:
        nonlocal cur_item, cur_name
        if cur_name and cur_item is not None:
            st = _ensure(cur_name)
            st["is_kernel"] = True
            if st["num_mt_regs"] is None and "mtreg_count" in cur_item:
                st["num_mt_regs"] = cur_item["mtreg_count"]
            if st["num_st_regs"] is None and "streg_count" in cur_item:
                st["num_st_regs"] = cur_item["streg_count"]
            if "share_memory_size" in cur_item:
                st["lds_raw_bytes"] = cur_item["share_memory_size"]
            if "private_memory_size" in cur_item and st["private_size"] == 0:
                st["private_size"] = cur_item["private_memory_size"]
            if "max_block_size" in cur_item:
                st["max_block_size"] = cur_item["max_block_size"]
        cur_item = None
        cur_name = None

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
        if line.startswith("macahca.") and not line.startswith("macahca.kernels"):
            _flush_yaml()
            continue
        if s == "...":
            _flush_yaml()
            continue
        if s.startswith("- .") and ":" in s and not line.startswith("    "):
            _flush_yaml()
            cur_item = {}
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

    for st in functions.values():
        if st["mtreg_size_units"] is not None:
            st["allocated_mt_regs_per_thread"] = int(st["mtreg_size_units"]) * 8
        if st["streg_size_units"] is not None:
            st["allocated_st_regs_per_warp"] = int(st["streg_size_units"]) * 16
        st["bsm_allocated_bytes"] = int(st["bsm_size"] or 0) * 512
        has_spill = bool(
            int(st["private_size"] or 0) > 0
            or int(st["priv_segm_on"] or 0) > 0
            or int(st["spill_op_count"] or 0) > 0
        )
        st["has_spill"] = has_spill
        st["spills"] = {
            "has_spill": has_spill,
            "spill_op_count": int(st["spill_op_count"]),
            "private_size": int(st["private_size"]),
            "priv_segm_on": int(st["priv_segm_on"]),
            "streg_prvt_segm_size_on": int(st["streg_prvt_segm_size_on"]),
        }

    return functions


def parse_xcore1000_asm_file(asm_path: Union[str, Path], *, kernels_only: bool = False) -> Dict[str, Dict[str, Any]]:
    """Parse an xcore1000 `.s` assembly file from disk."""
    parsed = parse_xcore1000_asm(Path(asm_path).read_text(encoding="utf-8"))
    if kernels_only:
        return {sym: meta for sym, meta in parsed.items() if meta.get("is_kernel")}
    return parsed
