"""Public matrix strategies must agree with the physical lowering and work ledger."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from c550_native_panel import specialization_bindings
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.matrix_arithmetic import arithmetic_candidates, programs_for
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, MemoryLayout, MovementEngine, SwizzleMode, WaitPolicy
from vllm_gemm_replay import lower_panels


class MatrixArithmeticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = HardwareProfile.load_json(str(ROOT/"profiles/c550_operator_profile.json"))
        cls.spec = extract_kernel_spec(read_tensor_function("def mm(x, w): return x @ w.T"), {
            "x":{"shape":[37,288],"dtype":"bf16"}, "w":{"shape":[70,288],"dtype":"bf16"}})
        cls.dag, = cls.spec.candidate_dags
        names = cls.dag.stages[0].active_axes
        cls.base = StrategyPoint(cls.dag.dag_id,tuple(zip(names,(32,32,64))),256,
                                  movement_engine=MovementEngine.BSM_DIRECT,vector_width_bytes=16,
                                  pipeline_stages=2,wait_policy=WaitPolicy.DEFERRED,
                                  swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,mul_dtype=DType.BF16,acc_dtype=DType.FP32)
        cls.variants = arithmetic_candidates(cls.spec,cls.dag,[cls.base],programs_for(cls.profile))

    def ledger(self,point):
        ok,_,reason,occ = check_constraints_and_occupancy(self.spec,self.dag,point,self.profile)
        self.assertTrue(ok,reason)
        _,_,stages = evaluate_strategy_cost(self.spec,self.dag,point,occ,self.profile)
        loop = stages[0].matrix_loop
        report = dict(kernel_spec=self.spec.to_dict(), selected=dict(strategy=asdict(point),stages=[dict(matrix_loop=loop)]))
        config,_,_ = lower_panels(report,(37,70,288))
        return loop,config,occ

    def test_detaching_fragment_adds_and_extra_registers(self):
        direct,_,original = self.ledger(self.base)
        for mode,instructions,lowering in (("k16_fp32_add",1,1),("k16_kahan",4,2)):
            point = next(p for p in self.variants if p.matrix_accumulation==mode)
            loop,config,occ = self.ledger(point)
            self.assertEqual(config[23],lowering)
            self.assertEqual(loop["longest_accumulator_chain"],1)
            self.assertEqual(loop["arithmetic_schedule"]["extra_fp32_add_or_sub"],
                             256*direct["mma_wave_instructions"]*instructions)
            self.assertGreater(occ.live_registers_per_thread,original.live_registers_per_thread)

    def test_cross_wave_resources_and_materialized_wrapper(self):
        split = [p for p in self.variants if p.matrix_accumulation=="cta_split_k"]
        self.assertEqual([p.cta_k_segment_panels for p in split],[1,2,4,8])
        point = split[-1]
        loop,config,occ = self.ledger(point)
        cost = loop["arithmetic_schedule"]
        self.assertEqual(loop["cta_k_partition"]["selected_mapping"],"within_cta_k")
        self.assertEqual(occ.shared_mem_bytes_per_block,65536)
        self.assertEqual(occ.live_registers_per_thread,128)
        self.assertEqual(cost["extra_cta_barriers"],4)
        self.assertEqual(cost["exchange_lds128"],4*32)
        self.assertEqual(cost["extra_fp32_add_or_sub"],4*2048*4)
        self.assertEqual(config[30],8)
        self.assertIn("return overlap_8_2(x, w, out, m, n, k, stream, nullptr)",specialization_bindings([config]))
        self.assertEqual(arithmetic_candidates(self.spec,self.dag,[self.base],{}),[])

    def test_non_k_contiguous_weight_cannot_use_this_executable(self):
        spec = extract_kernel_spec(read_tensor_function("def mm(x, w): return x @ w"), {
            "x":{"shape":[37,288],"dtype":"bf16"}, "w":{"shape":[288,70],"dtype":"bf16"}})
        self.assertEqual(arithmetic_candidates(spec,spec.candidate_dags[0],[self.base],programs_for(self.profile)),[])

    def test_legacy_declared_layout_and_explicit_compiled_loop(self):
        spec = deepcopy(self.spec)
        dag = spec.candidate_dags[0]
        for tensor in spec.tensor_map().values():
            if tensor.physical_strides == (1, tensor.shape[0]):
                tensor.layout = MemoryLayout.COL_MAJOR
            tensor.stride_elements = 1  # Both declared layouts are dense.
            tensor.physical_strides = None
        programs = programs_for(self.profile)
        self.assertEqual(arithmetic_candidates(spec, dag, [self.base], programs), self.variants)
        spec.tags["compiled_matrix_loops"] = {dag.stages[0].stage_id: {"compiler": "actual device ISA"}}
        self.assertEqual(arithmetic_candidates(spec, dag, [self.base], programs), [])
