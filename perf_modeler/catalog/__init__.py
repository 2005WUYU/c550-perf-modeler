"""90 算子 × 20 配置 = 1800 测试集目录模块导出。"""

from .registry import (
    OPERATOR_REGISTRY,
    OperatorCatalogEntry,
    generate_full_1800_suite,
    generate_operator_configs,
    list_catalog_operators,
)

__all__ = [
    "OPERATOR_REGISTRY",
    "OperatorCatalogEntry",
    "generate_full_1800_suite",
    "generate_operator_configs",
    "list_catalog_operators",
]
