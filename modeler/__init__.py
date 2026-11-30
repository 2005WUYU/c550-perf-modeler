"""Modular Phase-2 Operator Modeler & 5D Strategy Optimizer facade (`modeler/`).

Re-exports the Phase-2 P-HTDG analytical engine, 5D strategy search space, and platform API
from `perf_modeler` so calibrated H200 (`sm_90a`) and C550 (`xcore1002`) profiles share
a unified 4-layer directory layout (`include/` -> `probes/` -> `fitters/` -> `modeler/`).
"""

from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.schemas.kernel_schema import KernelSpec, ModelingReport
from perf_modeler.schemas.profile_schema import HardwareProfile

__all__ = [
    "HardwareProfile",
    "KernelSpec",
    "ModelingReport",
    "PerfModelingPlatform",
    "evaluate_strategy_cost",
    "generate_candidate_strategies",
]
