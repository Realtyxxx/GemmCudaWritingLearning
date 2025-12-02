# <complete ModelNew code>
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


import sys
from pathlib import Path


def _resolve_kernel_src() -> Path:
    """选择 CUDA 源文件路径，默认使用 0-naive.cu。"""
    if len(sys.argv) == 2:
        return Path(sys.argv[1])
    repo_root = Path(__file__).parent
    return repo_root / "0-naive.cu"


src = _resolve_kernel_src()
if not src.exists():
    raise FileNotFoundError(f"kernel source not found: {src}")

print("using kernel src:", src)

cuda_src = src.read_text()


# Prototype declaration for load_inline
cpp_src = "torch::Tensor handwrite_matmul_cuda(torch::Tensor A, torch::Tensor B);"

# Build and load the CUDA extension
import os
from typing import Any

os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
matmul_ext: Any = load_inline(
    name=src.stem.replace('-', '_'),
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["handwrite_matmul_cuda"],
    verbose=True,
    extra_cuda_cflags=[
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        # 为了在 A100 上提升占用率，可按需限制寄存器；遇到回退可注释掉下一行
        # "-maxrregcount=64",
    ],
)

if matmul_ext is None:
    raise ImportError("Failed to load matmul_ext")

#########################################
#              PyTorch Model            #
#########################################


class ModelNew(nn.Module):
    """
    Optimized model that replaces torch.matmul(A.T, B) with a custom CUDA kernel.
    Expected input shapes:
        A: (K, M)  [will be implicitly transposed inside the kernel]
        B: (K, N)
    Output shape:
        C: (M, N)
    """

    def __init__(self):
        super().__init__()
        self.matmul = matmul_ext

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        if A.device.type != 'cuda' or B.device.type != 'cuda':
            raise RuntimeError("Inputs must be CUDA tensors")
        return self.matmul.handwrite_matmul_cuda(A, B)
