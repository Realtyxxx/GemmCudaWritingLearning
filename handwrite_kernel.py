# <complete ModelNew code>
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


import sys
from pathlib import Path

if 2 != len(sys.argv):
    print("Usage: python handwrite_kernel.py <path_to_cuda_kernel.cu>")
    sys.exit(1)


src = Path(sys.argv[1])

print("using kernel src: ", src)


cuda_src = open(src, "r").read()


# Prototype declaration for load_inline
cpp_src = "torch::Tensor handwrite_matmul_cuda(torch::Tensor A, torch::Tensor B);"

# Build and load the CUDA extension
import os
from typing import Any

os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
matmul_ext: Any = load_inline(
    name="matmul_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["handwrite_matmul_cuda"],
    verbose=False,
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
