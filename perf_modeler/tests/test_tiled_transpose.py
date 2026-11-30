import unittest
from pathlib import Path

from perf_modeler.core import tiled_transpose
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import MovementEngine


class TiledTransposeTest(unittest.TestCase):
    def spec(self, source, shape, strides, dtype="fp32"):
        return extract_kernel_spec(
            read_tensor_function(source), {"x": {"shape": shape, "strides": strides, "dtype": dtype}}
        )

    def test_padded_input_has_matching_register_tiles_and_physical_shared_quota(self):
        spec = self.spec("def f(x): return x.transpose(0,1).contiguous()", [107, 81], [96, 1])
        spec = KernelSpec.from_dict(spec.to_dict())
        profile = HardwareProfile.load_json(
            str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json")
        )
        choices = generate_candidate_strategies(spec, 64, wave_size=profile.quota.wave_size)
        shared = [p for p in choices if p.dag_id == tiled_transpose.DAG_ID]
        self.assertTrue(shared)
        for p in shared:
            tr, tc = (v for _, v in p.tile_sizes)
            dag = next(d for d in spec.candidate_dags if d.dag_id == p.dag_id)
            ok, _, reason, occ = check_constraints_and_occupancy(spec, dag, p, profile)
            if ok:
                self.assertEqual(occ.shared_mem_bytes_per_block, (tr + 1) * tc * 4)
                self.assertTrue(
                    any(
                        q.movement_engine == MovementEngine.LSU_SCALAR_VEC
                        and q.tile_sizes == p.tile_sizes
                        and q.block_threads == p.block_threads
                        and q.vector_width_bytes == 4
                        for q in choices
                    )
                )

    def test_word_copy_selection_depends_on_storage_width(self):
        source = "def f(x): return x.transpose(0,1).contiguous()"
        for dtype in ("fp32", "int32", "uint32", "int8", "bf16", "fp16", "fp64", "int64"):
            with self.subTest(dtype=dtype):
                spec = self.spec(source, [28, 71], [80, 1], dtype=dtype)
                candidates = [d for d in spec.candidate_dags if d.dag_id == tiled_transpose.DAG_ID]
                if dtype in ("fp32", "int32", "uint32"):
                    (candidate,) = candidates
                    self.assertEqual(candidate.vector_width_bytes_candidates, (4,))
                else:
                    self.assertEqual(candidates, [])

    def test_alias_and_arithmetic_are_not_materialized_transpose_copies(self):
        for source in ("def f(x): return x.t()", "def f(x): return x.t().relu()"):
            spec = self.spec(source.replace("x.t()", "x.transpose(0,1)"), [28, 71], [71, 1])
            self.assertNotIn(tiled_transpose.DAG_ID, [d.dag_id for d in spec.candidate_dags])
