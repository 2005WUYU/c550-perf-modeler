"""90 算子 × 20 配置 = 1800 个标准测试集统一注册中心 (Unified Benchmark Registry)。"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from ..schemas.kernel_schema import KernelSpec
from ..schemas.types import Difficulty, Domain
from .aigc_ops import AIGC_OPERATOR_GENERATORS
from .llm_ops import LLM_OPERATOR_GENERATORS
from .rec_ops import REC_OPERATOR_GENERATORS


@dataclass(frozen=True)
class OperatorCatalogEntry:
    op_id: str
    name: str
    domain: Domain
    difficulty: Difficulty
    generator: Callable[[], List[KernelSpec]]


def _build_registry() -> Dict[str, OperatorCatalogEntry]:
    reg: Dict[str, OperatorCatalogEntry] = {}
    for domain, items in [
        (Domain.LLM_INFERENCE, LLM_OPERATOR_GENERATORS),
        (Domain.SEARCH_REC, REC_OPERATOR_GENERATORS),
        (Domain.AIGC, AIGC_OPERATOR_GENERATORS),
    ]:
        for op_id, name, diff, gen_fn in items:
            if op_id in reg:
                raise ValueError(f"Duplicate operator ID in catalog: {op_id}")
            reg[op_id] = OperatorCatalogEntry(
                op_id=op_id,
                name=name,
                domain=domain,
                difficulty=diff,
                generator=gen_fn,
            )
    return reg


OPERATOR_REGISTRY: Dict[str, OperatorCatalogEntry] = _build_registry()


def list_catalog_operators(
    domain: Optional[Domain] = None,
    difficulty: Optional[Difficulty] = None,
) -> List[OperatorCatalogEntry]:
    """按领域与难度筛选算子目录（全集严格为 90 个算子）。"""
    out = []
    for entry in OPERATOR_REGISTRY.values():
        if domain is not None and entry.domain != domain:
            continue
        if difficulty is not None and entry.difficulty != difficulty:
            continue
        out.append(entry)
    return out


def generate_operator_configs(op_id: str) -> List[KernelSpec]:
    """生成指定算子的全部 20 个 (dtype, shape, precision/skew) 测试配置。"""
    if op_id not in OPERATOR_REGISTRY:
        raise KeyError(f"Unknown operator id: {op_id}")
    specs = OPERATOR_REGISTRY[op_id].generator()
    if len(specs) != 20:
        raise AssertionError(f"Operator {op_id} generated {len(specs)} configs, expected 20")
    return specs


def generate_full_1800_suite(
    domain: Optional[Domain] = None,
    difficulty: Optional[Difficulty] = None,
) -> List[KernelSpec]:
    """一键生成完整 90 × 20 = 1800 个统一输入规格实例（支持按子集过滤）。"""
    suite: List[KernelSpec] = []
    for entry in list_catalog_operators(domain=domain, difficulty=difficulty):
        suite.extend(generate_operator_configs(entry.op_id))
    return suite
