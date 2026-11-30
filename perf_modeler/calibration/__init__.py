"""硬件微探针原始库与白盒参数拟合模块导出。"""

from .c550_raw_microprobes import C550_RAW_MICROPROBES_M0_M5
from .fitter import (
    build_c550_calibrated_profile,
    export_c550_calibration_artifacts,
    fit_littles_law_and_standalone_envelope,
    fit_local_spill_slope,
    fit_roofline_lp_exponent,
)
from .supplement import apply_supplement

__all__ = [
    "C550_RAW_MICROPROBES_M0_M5",
    "apply_supplement",
    "build_c550_calibrated_profile",
    "export_c550_calibration_artifacts",
    "fit_littles_law_and_standalone_envelope",
    "fit_local_spill_slope",
    "fit_roofline_lp_exponent",
]
