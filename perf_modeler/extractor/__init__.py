"""事前辅助开发侧：PyTorch 参考函数自动提取为统一 KernelSpec 接口。"""

from .pytorch_extractor import (
    SYMBOLIC_DIST,
    SYMBOLIC_F,
    SYMBOLIC_TORCH,
    InputSpec,
    TracerTensor,
    extract_kernel_spec,
    load_pytorch_function_from_file,
    parse_dtype,
    predict_pytorch_function,
)

__all__ = [
    "InputSpec",
    "SYMBOLIC_DIST",
    "SYMBOLIC_F",
    "SYMBOLIC_TORCH",
    "TracerTensor",
    "extract_kernel_spec",
    "load_pytorch_function_from_file",
    "parse_dtype",
    "predict_pytorch_function",
]
