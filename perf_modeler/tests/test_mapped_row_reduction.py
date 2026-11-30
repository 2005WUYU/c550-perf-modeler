import unittest

from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source


def extract(code, **shapes):
    return extract_kernel_spec(read_tensor_function(code), {n:{"shape":s,"dtype":"fp32"} for n,s in shapes.items()})


class MappedRowReductionTest(unittest.TestCase):
    def test_shared_value_reuses_two_loads_and_preserves_subtraction_order(self):
        spec = extract("def f(x,y):\n    d = y-x\n    return (d*d).mean(-1)",x=[17,117],y=[17,117])
        program = spec.tags["row_map_reduction"]
        self.assertEqual([p["name"] for p in program["inputs"]],["y","x"])
        self.assertEqual([p["arguments"] for p in program["instructions"]],[["input0","input1"],["p0","p0"]])
        self.assertEqual(program["map_depth"],2)
        self.assertIn("unfused_eager",{d.dag_id for d in spec.candidate_dags})

    def test_broadcast_row_vector_and_three_independent_operands(self):
        spec=extract("def f(x,y,z):\n    return ((x+y)*z).sum(-1)",x=[3,17,119],y=[119],z=[3,17,119])
        program=spec.tags["row_map_reduction"]
        self.assertEqual(program["rows"],51)
        self.assertEqual(program["inputs"][1]["outer_strides"],(0,0))

    def test_transposed_intermediate_and_nonlast_reduction_keep_existing_candidates(self):
        for code in ("def f(x,y):\n    return (x*y).T.sum(-1)",
                     "def f(x,y):\n    return (x*y).sum(0)"):
            self.assertNotIn("row_map_reduction",extract(code,x=[17,17],y=[17,17]).tags)

    def test_public_rows_account_for_all_input_reads_and_one_envelope(self):
        r=evaluate_source("def f(x,g):\n    return (x*g).sum(-1)",
                          {"x":{"shape":[85,255],"dtype":"fp32"},"g":{"shape":[85,255],"dtype":"fp32"}})
        w=next(s["wave_reduction"] for s in r["selected"]["stages"] if s.get("wave_reduction"))
        self.assertEqual(w["read_bytes"],85*255*2*4)
        self.assertEqual(w["wave_load_requests"],2*sum(w["per_operand_wave_reads_by_lane_bytes"].values()))
        self.assertEqual(w["map_dependency_levels"],1)
        self.assertAlmostEqual(w["body_us"],w["empty_kernel_body_us"]+max(w["in_kernel_service_us"],
                                                                      w.get("previous_stage_service_us",0)))

    def test_register_stream_charges_one_owner_and_keeps_shared_path_separate(self):
        from dataclasses import replace
        from perf_modeler.core.cost_estimator import evaluate_strategy_cost
        from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
        from perf_modeler.core.mapped_row_service import register_stream_program
        from perf_modeler.core.strategy_generator import generate_candidate_strategies
        from perf_modeler.schemas.profile_schema import HardwareProfile
        from perf_modeler.schemas.types import DType, ExecutionMode, ResidencePolicy

        spec = extract("def f(x,y,z):\n    return (x-y*z).sum(-1)",x=[51,193],y=[51,193],z=[51,193])
        spec.execution_mode = ExecutionMode.STREAM_AMORTIZED
        profile = HardwareProfile.load_json("profiles/c550_operator_profile.json")
        dag = next(d for d in spec.candidate_dags if d.dag_id=="fused_kernel")
        candidates = generate_candidate_strategies(spec)
        strategy = next(s for s in candidates if s.dag_id==dag.dag_id
                        and s.block_threads==128 and s.tile_sizes[0][1]==51
                        and all(m==ResidencePolicy.REGISTER_RETAIN for _,m in s.edge_residences))
        legal,_,_,occ = check_constraints_and_occupancy(spec,dag,strategy,profile)
        self.assertTrue(legal)
        self.assertEqual(occ.shared_mem_bytes_per_block,0)
        self.assertEqual(occ.spill_bytes_per_thread,0)
        _,_,stages = evaluate_strategy_cost(spec,dag,strategy,occ,profile)
        owner = stages[-1].wave_reduction
        self.assertTrue(owner["joint_register_stream"])
        self.assertAlmostEqual(owner["body_us"],owner["in_kernel_service_us"]+owner["empty_kernel_body_us"])
        self.assertTrue(all(s.stage_total_us>=0 for s in stages))
        self.assertEqual(sum(s.hbm_bytes for s in stages),51*193*3*4+51*4)
        self.assertEqual(sum(s.device_kernel_launches for s in stages),1)
        shared = replace(strategy,edge_residences=tuple((k,ResidencePolicy.SMEM_TILE) for k,_ in strategy.edge_residences))
        self.assertIsNone(register_stream_program(spec,dag,shared,64))
        self.assertIsNone(register_stream_program(spec,dag,replace(strategy, acc_dtype=DType.FP64),64))
