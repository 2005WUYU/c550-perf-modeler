"""End-to-End Compilation, Sync Audit, ISA Verification & Modeler Integration Tests
for the NVIDIA B300 (Blackwell Ultra, sm_103a / sm_100a) GPU Perf Calibrator.
"""

import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fitters.b300_profile_fitter import build_hardware_profile_from_calibrator_json  # noqa: E402
import modeler  # noqa: E402
from perf_modeler.catalog import generate_operator_configs  # noqa: E402
from perf_modeler.tests.test_h200_calibrator_refactor import (  # noqa: E402
    CU_SOURCES,
    MOCK_CUDA_H,
    MOCK_CUDA_RUNTIME_H,
    transform_cuda_source_for_host_cpp,
)
from scripts import verify_isa  # noqa: E402


B300_DIR = os.path.join(REPO_ROOT, "b300_gpu_perf_calibrator")


def _make_b300_mock_cuda_runtime_h() -> str:
    txt = MOCK_CUDA_RUNTIME_H.replace("#define CUDART_VERSION 12040", "#define CUDART_VERSION 12090")
    txt = txt.replace("#define CUDA_VERSION   12040", "#define CUDA_VERSION   12090")
    old_block = (
        '    std::snprintf(prop->name, sizeof(prop->name), "NVIDIA H200 SXM Host-Stub");\n'
        "    prop->major = 9; prop->minor = 0;\n"
        "    prop->multiProcessorCount = 132;\n"
        "    prop->warpSize = 32;\n"
        "    prop->maxThreadsPerMultiProcessor = 2048;\n"
        "    prop->maxThreadsPerBlock = 1024;\n"
        "    prop->regsPerMultiprocessor = 65536;\n"
        "    prop->sharedMemPerMultiprocessor = 233472;\n"
        "    prop->sharedMemPerBlock = 49152;\n"
        "    prop->sharedMemPerBlockOptin = 232448;\n"
        "    prop->l2CacheSize = 50 * 1024 * 1024;\n"
        "    prop->totalGlobalMem = 141ULL * 1024ULL * 1024ULL * 1024ULL;\n"
        "    prop->memoryBusWidth = 6144;\n"
        "    prop->clockRate = 1980000;"
    )
    new_block = (
        '    std::snprintf(prop->name, sizeof(prop->name), "NVIDIA B300 SXM Host-Stub");\n'
        "    prop->major = 10; prop->minor = 3;\n"
        "    prop->multiProcessorCount = 160;\n"
        "    prop->warpSize = 32;\n"
        "    prop->maxThreadsPerMultiProcessor = 2048;\n"
        "    prop->maxThreadsPerBlock = 1024;\n"
        "    prop->regsPerMultiprocessor = 65536;\n"
        "    prop->sharedMemPerMultiprocessor = 233472;\n"
        "    prop->sharedMemPerBlock = 49152;\n"
        "    prop->sharedMemPerBlockOptin = 232448;\n"
        "    prop->l2CacheSize = 64 * 1024 * 1024;\n"
        "    prop->totalGlobalMem = 288ULL * 1024ULL * 1024ULL * 1024ULL;\n"
        "    prop->memoryBusWidth = 8192;\n"
        "    prop->clockRate = 1965000;"
    )
    assert old_block in txt, "Failed to patch MOCK_CUDA_RUNTIME_H for B300"
    txt = txt.replace(old_block, new_block)
    txt = txt.replace(
        "inline cudaError_t cudaDriverGetVersion(int* v) { *v = 12040; return cudaSuccess; }",
        "inline cudaError_t cudaDriverGetVersion(int* v) { *v = 12090; return cudaSuccess; }",
    )
    txt = txt.replace(
        "inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 12040; return cudaSuccess; }",
        "inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 12090; return cudaSuccess; }",
    )
    return txt


class TestB300Calibrator(unittest.TestCase):
    def test_b300_standalone_package_synced_with_root(self) -> None:
        self.assertTrue(os.path.isdir(B300_DIR))
        for rel_file in [
            "Makefile",
            "CMakeLists.txt",
            "README.md",
            "run_b300_calibration.sh",
            "fitters/b300_profile_fitter.py",
            "fitters/profile_schema_py.py",
            "fitters/profile_fitter.hpp",
            "scripts/verify_isa.py",
            "scripts/verify_sass.py",
        ]:
            self.assertTrue(
                os.path.exists(os.path.join(B300_DIR, rel_file)),
                f"Missing {rel_file} in b300_gpu_perf_calibrator",
            )
        self.assertTrue(os.access(os.path.join(B300_DIR, "run_b300_calibration.sh"), os.X_OK))

        for sub in ("include", "probes", "runner"):
            root_sub = os.path.join(REPO_ROOT, sub)
            b300_sub = os.path.join(B300_DIR, sub)
            for cur_root, _, files in os.walk(root_sub):
                rel_dir = os.path.relpath(cur_root, root_sub)
                for fname in files:
                    if fname.endswith((".pyc", ".o")):
                        continue
                    src = os.path.join(cur_root, fname)
                    dst = os.path.join(b300_sub, rel_dir, fname) if rel_dir != "." else os.path.join(b300_sub, fname)
                    self.assertTrue(os.path.exists(dst), f"Missing synced file {dst}")
                    self.assertTrue(filecmp.cmp(src, dst, shallow=False), f"Out-of-sync file: {dst}")

        for script_name in ("verify_isa.py", "verify_sass.py"):
            self.assertTrue(
                filecmp.cmp(
                    os.path.join(REPO_ROOT, "scripts", script_name),
                    os.path.join(B300_DIR, "scripts", script_name),
                    shallow=False,
                ),
                f"Out-of-sync script: {script_name}",
            )
        # Ensure standalone B300 scripts/ contains only calibration/ISA tools (no unrelated repo bloat)
        b300_scripts = sorted(os.listdir(os.path.join(B300_DIR, "scripts")))
        self.assertEqual(b300_scripts, ["verify_isa.py", "verify_sass.py"])

        self.assertTrue(
            filecmp.cmp(
                os.path.join(REPO_ROOT, "fitters", "b300_profile_fitter.py"),
                os.path.join(B300_DIR, "fitters", "b300_profile_fitter.py"),
                shallow=False,
            )
        )
        self.assertTrue(
            filecmp.cmp(
                os.path.join(REPO_ROOT, "fitters", "profile_fitter.hpp"),
                os.path.join(B300_DIR, "fitters", "profile_fitter.hpp"),
                shallow=False,
            )
        )

    def test_b300_ptx_and_synchronization_regression_guards(self) -> None:
        with open(os.path.join(REPO_ROOT, "include", "hal", "hal_nvidia_ptx.cuh"), "r", encoding="utf-8") as f:
            ptx_hal = f.read()
        self.assertNotIn("mov.b8", ptx_hal, "PTX mov does not support .b8")
        self.assertNotIn("mov.b16 %0, {b0, b1}", ptx_hal)
        self.assertIn("tcgen05_tmem_warp_addr", ptx_hal)
        self.assertIn("tcgen05_cp_32x128b_warpx4_2sm", ptx_hal)
        self.assertIn("nanosleep_u32", ptx_hal)

        with open(os.path.join(REPO_ROOT, "probes", "01_compute", "tensor_core_bench.cu"), "r", encoding="utf-8") as f:
            tc_bench = f.read()
        self.assertIn("tcgen05_cp_32x128b_warpx4_2sm", tc_bench)
        self.assertIn("tcgen05_commit_mbar_2sm(s_mbar_cluster_u32)", tc_bench)
        self.assertNotIn("hal::tcgen05_commit_mbar_1sm(s_mbar_u32);\n            hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);\n            mbar_phase ^= 1u;\n            hal::tcgen05_fence_before_thread_sync();\n        }\n        hal::cluster_barrier();", tc_bench)

        with open(os.path.join(REPO_ROOT, "probes", "02_memory", "hierarchy_topology_bench.cu"), "r", encoding="utf-8") as f:
            hier_bench = f.read()
        self.assertIn("uint32_t* turn_token", hier_bench)
        self.assertIn("kTurnTimeoutCycles", hier_bench)
        self.assertIn("nanosleep_u32", hier_bench)
        self.assertIn("if (raw == 0u) continue;", hier_bench)
        self.assertIn("atom_acq_rel_gpu_add_u32(turn_token, 1u)", hier_bench)

        with open(os.path.join(REPO_ROOT, "include", "core", "background_stress.cuh"), "r", encoding="utf-8") as f:
            bg_stress = f.read()
        self.assertNotIn("if (tid == 0) d64[0] += hal::bitcast_u32_to_f32(hal::tcgen05_ld_32x32b_x1", bg_stress)
        self.assertIn("tcgen05_fence_after_thread_sync()", bg_stress)

        with open(os.path.join(REPO_ROOT, "probes", "03_movement", "intra_sm_movement_bench.cu"), "r", encoding="utf-8") as f:
            intra_mv = f.read()
        self.assertIn("tcgen05_tmem_warp_addr", intra_mv)
        self.assertNotIn("if (hal::wave_id_in_cta() == 0u) {\n                CALIB_REP_16({\n                    hal::tcgen05_cp_32x128b_warpx4_1sm", intra_mv)

        with open(os.path.join(REPO_ROOT, "probes", "01_compute", "pipeline_concurrency_bench.cu"), "r", encoding="utf-8") as f:
            conc = f.read()
        self.assertIn("tcgen05_tmem_warp_addr", conc)
        self.assertIn("tcgen05_fence_after_thread_sync()", conc)

        with open(os.path.join(REPO_ROOT, "probes", "01_compute", "roofline_sweep_bench.cu"), "r", encoding="utf-8") as f:
            roof = f.read()
        self.assertIn("smem_buf[tid & 255u].x = v.x;\n            hal::cta_barrier();", roof)
        self.assertIn("tcgen05_fence_before_thread_sync()", roof)

        with open(os.path.join(REPO_ROOT, "probes", "03_movement", "dma_and_overlap_bench.cu"), "r", encoding="utf-8") as f:
            dma_ov = f.read()
        self.assertGreaterEqual(dma_ov.count("tcgen05_fence_after_thread_sync()"), 4)

    def test_verify_isa_sm100a_and_sm103a_rules(self) -> None:
        # Both sm_100a (with tcgen05 kind::i8) and sm_103a (excluding tcgen05 kind::i8) must pass
        sm100_sass = verify_isa._build_synthetic_sass_for_sm(100)
        _, k100 = verify_isa.parse_isa_dump(sm100_sass, backend="nvidia")
        ok100, res100, uncov100 = verify_isa.verify_isa_kernels(k100, backend="nvidia", arch="sm_100a")
        self.assertTrue(ok100, [r for r in res100 if not r.passed])
        self.assertEqual(uncov100, [])

        # On sm_100a, missing/DCE'd kInt8 tcgen05 instance must FAIL; on sm_103a it is allowed
        i8_stub_sass = sm100_sass + """
        Function : _ZN8gpucalib7compute27probe_tcgen05_mma_1sm_kernelILNS0_11Tcgen05KindE10kInt8M128N128K32ELb0EEEvPji
        /*0000*/                   EXIT ;
        """
        _, k_i8_stub = verify_isa.parse_isa_dump(i8_stub_sass, backend="nvidia")
        ok_100_fail, _, _ = verify_isa.verify_isa_kernels(k_i8_stub, backend="nvidia", arch="sm_100a")
        self.assertFalse(ok_100_fail)
        ok_103_pass, res103, uncov103 = verify_isa.verify_isa_kernels(k_i8_stub, backend="nvidia", arch="sm_103a")
        self.assertTrue(ok_103_pass, [r for r in res103 if not r.passed])
        self.assertEqual(uncov103, [])

    @unittest.skipUnless(shutil.which("clang++"), "clang++ required for B300 host-stub build test")
    def test_b300_package_compiles_and_executes_sm103a_path(self) -> None:
        clangxx = shutil.which("clang++")
        assert clangxx is not None

        with tempfile.TemporaryDirectory() as tmp:
            mock_inc = os.path.join(tmp, "mock_cuda_inc")
            staged_src = os.path.join(tmp, "staged_src")
            os.makedirs(mock_inc, exist_ok=True)
            os.makedirs(staged_src, exist_ok=True)

            with open(os.path.join(mock_inc, "cuda_runtime.h"), "w", encoding="utf-8") as f:
                f.write(_make_b300_mock_cuda_runtime_h())
            with open(os.path.join(mock_inc, "cuda.h"), "w", encoding="utf-8") as f:
                f.write(MOCK_CUDA_H)

            for sub in ("include", "probes", "fitters", "runner"):
                src_dir = os.path.join(B300_DIR, sub)
                dst_dir = os.path.join(staged_src, sub)
                for root, _, files in os.walk(src_dir):
                    rel_root = os.path.relpath(root, src_dir)
                    out_root = os.path.join(dst_dir, rel_root) if rel_root != "." else dst_dir
                    os.makedirs(out_root, exist_ok=True)
                    for fname in files:
                        if not fname.endswith((".cu", ".cuh", ".hpp", ".h")):
                            continue
                        in_p = os.path.join(root, fname)
                        with open(in_p, "r", encoding="utf-8") as rf:
                            transformed = transform_cuda_source_for_host_cpp(rf.read())
                        out_name = fname[:-3] + ".cpp" if fname.endswith(".cu") else fname
                        with open(os.path.join(out_root, out_name), "w", encoding="utf-8") as wf:
                            wf.write("#include <cuda_runtime.h>\n" + transformed)

            common_flags = [
                clangxx, "-std=c++17", "-O1",
                "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                f"-I{mock_inc}",
                f"-I{os.path.join(staged_src, 'include')}",
                f"-I{os.path.join(staged_src, 'probes')}",
                f"-I{os.path.join(staged_src, 'fitters')}",
            ]

            cpp_sources = [os.path.join(staged_src, p[:-3] + ".cpp") for p in CU_SOURCES]
            objs = [os.path.join(tmp, f"b300_{i}.o") for i in range(len(cpp_sources))]

            def compile_one(args_tuple):
                src_file, obj_file = args_tuple
                proc = subprocess.run(
                    common_flags + ["-c", src_file, "-o", obj_file],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if proc.returncode != 0:
                    raise AssertionError(f"Compilation failed for {src_file}:\n{proc.stderr}")

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(compile_one, zip(cpp_sources, objs)))

            b300_bin = os.path.join(tmp, "b300_stub_calibrator")
            subprocess.run([clangxx, "-std=c++17", "-O1", *objs, "-o", b300_bin], check=True)

            out_json = os.path.join(tmp, "b300_quick_profile.json")
            subprocess.run([b300_bin, "--suite", "all", "--quick", "--output", out_json], check=True)

            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)

            meta = data["device_meta"]
            self.assertEqual(meta["compute_capability"], "10.3a")
            self.assertEqual(meta["sm_count"], 160)
            self.assertEqual(meta["tmem_per_sm_bytes"], 262144)
            self.assertTrue(meta["supports_tcgen05"])
            self.assertFalse(meta["supports_tcgen05_i8"])
            self.assertFalse(meta["supports_wgmma"])
            self.assertTrue(meta["supports_tma"])

            comp = data["compute_subsystem"]
            self.assertIn("cvt.rn.e2m1x2.f32", comp["single_instruction_isa"]["instructions"])
            mufu = comp["sfu_special_functions"]["hardware_approx_mufu"]
            self.assertIn("ex2.approx.f16x2", mufu)
            self.assertIn("ex2.approx.ftz.bf16x2", mufu)
            self.assertIn("tanh.approx.bf16x2", mufu)

            tc = comp["tensor_core"]
            self.assertNotIn("hopper_wgmma_async", tc)
            tc5 = tc["blackwell_tcgen05"]
            self.assertIn("1sm_m128n256k64.f32.nvfp4.e2m1", tc5)
            self.assertIn("2sm_m256n256k64.f32.nvfp4.e2m1", tc5)
            self.assertNotIn("1sm_m128n128k32.s32.s8.s8", tc5)
            self.assertIn("blackwell_tcgen05_overlap", comp["pipeline_concurrency_matrix"])

            roof_hbm = comp["empirical_roofline"]["hbm_cold_tier"]
            self.assertIn("blackwell_tcgen05_bf16", roof_hbm)
            self.assertIn("blackwell_tcgen05_nvfp4", roof_hbm)

            hier = data["memory_subsystem"]["hierarchy_and_topology"]
            self.assertIn("multism_cross_die_spread_cycles", hier["l2_partition_asymmetry"])
            self.assertIn("hopper_dsmem_cluster2_remote_sm_cycles", hier["memory_paths_latency"])

            mov = data["movement_subsystem"]
            self.assertTrue(mov["hopper_tma_engine"]["supported"])
            self.assertIn("blackwell_tmem_and_clc_movement", mov["intra_sm_and_async_copy"])
            cluster_sizes = [r["cluster_size"] for r in mov["hopper_tma_engine"]["tma_cluster_multicast_sweep"]]
            self.assertIn(16, cluster_sizes)

            summary = data["calibrated_model_summary"]
            self.assertEqual(summary["s0_silicon_invariants"]["tmem_per_sm_bytes"], 262144)
            self.assertIn("tcgen05_2sm_nvfp4_n256", summary["s1_bare_isa_ceilings"]["compute_units"])

    def test_b300_fitter_and_stage2_modeler_end_to_end(self) -> None:
        raw_b300 = {
            "device_meta": {
                "name": "NVIDIA B300",
                "compute_capability": "10.3a",
                "sm_count": 160,
                "warp_size": 32,
                "max_threads_per_sm": 2048,
                "max_warps_per_sm": 64,
                "regs_per_sm": 65536,
                "shared_mem_per_sm_bytes": 233472,
                "shared_mem_per_block_optin_bytes": 232448,
                "tmem_per_sm_bytes": 262144,
                "supports_tcgen05": True,
                "supports_tcgen05_i8": False,
                "driver_reported_l2_bytes": 134217728,
                "total_global_mem_bytes": 288000000000,
                "cuda_runtime_version": 12090,
                "backend_hal": "nvidia_ptx",
            },
            "calibration_environment": {
                "max_observed_silicon_sm_clock_mhz": 1965.0,
                "median_sustained_silicon_sm_clock_mhz": 1845.0,
            },
            "compute_subsystem": {
                "single_instruction_isa": {
                    "fma.rn.f32": {"true_latency_cycles": 4.0, "full_chip_sustained_tops_or_tflops": 78.0},
                    "cvt.rn.e2m1x2.f32": {"true_latency_cycles": 8.0, "full_chip_sustained_tops_or_tflops": 80.5},
                },
                "sfu_special_functions": {
                    "hardware_approx_mufu": {
                        "ex2.approx.ftz.f32": {"true_latency_cycles": 15.0, "peak_ops_per_cycle_per_sm": 32.0},
                        "ex2.approx.ftz.bf16x2": {"true_latency_cycles": 15.0, "peak_ops_per_cycle_per_sm": 64.0},
                    }
                },
                "tensor_core": {
                    "warp_mma_sync": {
                        "m16n8k32.s32.s8.s8.s32": {"true_latency_cycles": 16.0, "full_chip_sustained_tflops_or_tops": 2100.0},
                        "m16n8k16.f64.f64.f64.f64": {"true_latency_cycles": 24.0, "full_chip_sustained_tflops_or_tops": 10.0},
                    },
                    "blackwell_tcgen05": {
                        "2sm_m256n256k16.f32.bf16.bf16": {"single_group_drain_cycles": 20.0, "full_chip_sustained_tflops_or_tops": 2250.0},
                        "2sm_m256n256k16.f32.f16.f16": {"single_group_drain_cycles": 20.0, "full_chip_sustained_tflops_or_tops": 2250.0},
                        "2sm_m256n128k8.f32.tf32.tf32": {"single_group_drain_cycles": 18.0, "full_chip_sustained_tflops_or_tops": 1125.0},
                        "2sm_m256n256k32.f32.e4m3.e4m3": {"single_group_drain_cycles": 20.0, "full_chip_sustained_tflops_or_tops": 4500.0},
                        "2sm_m256n256k64.f32.nvfp4.e2m1": {"single_group_drain_cycles": 22.0, "full_chip_sustained_tflops_or_tops": 13500.0},
                    },
                },
                "pipeline_concurrency_matrix": {
                    "blackwell_tcgen05_overlap": {
                        "tcgen05_bf16__sfu_ex2_f32": {"concurrency_efficiency_eta": 0.94},
                        "tcgen05_bf16__sfu_ex2_bf16x2": {"concurrency_efficiency_eta": 0.95},
                        "tcgen05_bf16__tmem_ld": {"concurrency_efficiency_eta": 0.91},
                    }
                },
                "empirical_roofline": {
                    "hbm_cold_tier": {
                        "blackwell_tcgen05_bf16": {
                            "zero_compute_peak_bw_gbps": 7600.0,
                            "asymptotic_peak_tflops_or_tops": 2250.0,
                            "sweep_points": [
                                {"arithmetic_intensity_ops_per_byte": 64.0, "achieved_compute_tflops_or_tops": 486.0},
                                {"arithmetic_intensity_ops_per_byte": 256.0, "achieved_compute_tflops_or_tops": 1710.0},
                                {"arithmetic_intensity_ops_per_byte": 512.0, "achieved_compute_tflops_or_tops": 2160.0},
                                {"arithmetic_intensity_ops_per_byte": 1024.0, "achieved_compute_tflops_or_tops": 2240.0},
                            ],
                        }
                    }
                },
            },
            "memory_subsystem": {
                "hierarchy_and_topology": {
                    "detected_hierarchy": {
                        "l1_data_cache": {"capacity_per_sm_bytes": 262144, "hit_latency_cycles": 32.0},
                        "l2_cache": {"total_capacity_bytes": 134217728, "hit_latency_cycles": 230.0},
                    },
                    "l2_partition_asymmetry": {"multism_cross_die_spread_cycles": 38.0},
                    "loaded_latency_vs_bandwidth": {
                        "unloaded_hbm_latency_ns": 265.0,
                        "max_loaded_latency_multiplier": 1.85,
                    },
                    "hbm_littles_law_saturation": {"peak_hbm_read_bw_gbps": 7600.0},
                }
            },
            "movement_subsystem": {
                "intra_sm_and_async_copy": {
                    "blackwell_tmem_and_clc_movement": {
                        "tmem_ld_32x32b_x16_bytes_per_cycle_sm": 256.0,
                        "tmem_cp_32x128b_warpx4_bytes_per_cycle_sm": 128.0,
                        "clc_try_cancel_roundtrip_cycles": 44.0,
                    }
                }
            },
            "interconnect_and_rdma": {
                "cluster_and_nvlink_topology": {
                    "tier1_nvlink_p2p_and_nvls": {
                        "ce_p2p_unidirectional_gbps": 820.0,
                        "ce_p2p_bidirectional_total_gbps": 1610.0,
                    }
                }
            },
        }

        prof = build_hardware_profile_from_calibrator_json(raw_b300)
        self.assertEqual(prof.quota.cu_count, 160)
        self.assertEqual(prof.quota.arch_code, "10.3a")
        self.assertTrue(prof.quota.supports_tma)
        self.assertTrue(prof.quota.supports_fp8_mma)
        self.assertAlmostEqual(prof.compute.units["mma_nvfp4"].peak_rate_tops_burst, 13500.0)
        self.assertAlmostEqual(prof.compute.units["mma_bf16"].peak_rate_tops_burst, 2250.0)
        self.assertIn("sfu_exp2_bf16x2", prof.compute.units)
        self.assertIsNotNone(prof.supplement)
        bw_sup = prof.supplement["blackwell_architecture"]
        self.assertEqual(bw_sup["tmem_per_sm_bytes"], 262144)
        self.assertGreater(bw_sup["tmem_ld_peak_gbps"], 50000.0)
        self.assertEqual(bw_sup["l2_multism_cross_die_spread_cycles"], 38.0)

        # Standalone b300_gpu_perf_calibrator fitter CLI must also run with zero repo dependency
        with tempfile.TemporaryDirectory() as tmp:
            in_p = os.path.join(tmp, "raw.json")
            out_p = os.path.join(tmp, "modeler.json")
            with open(in_p, "w", encoding="utf-8") as f:
                json.dump(raw_b300, f)
            env = dict(os.environ)
            env["PYTHONPATH"] = os.path.join(B300_DIR, "fitters")
            subprocess.run(
                [sys.executable, os.path.join(B300_DIR, "fitters", "b300_profile_fitter.py"),
                 "--input", in_p, "--output", out_p],
                env=env,
                check=True,
            )
            self.assertTrue(os.path.exists(out_p))

        platform = modeler.PerfModelingPlatform(prof, max_candidates_per_dag=120)
        spec = generate_operator_configs("llm_c01_spec_tree_paged_fp8_gqa")[4]
        report = platform.evaluate_kernel(spec)
        self.assertGreater(report.optimal_latency_us, 0.0)
        self.assertLess(report.optimal_latency_us, report.unfused_reference_latency_us)
        self.assertTrue(len(report.top_k_equivalent_cluster) >= 1)


if __name__ == "__main__":
    unittest.main()
