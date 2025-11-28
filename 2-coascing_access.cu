#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <torch/extension.h>

#ifndef CHECK_CUDA
#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#endif

namespace {
constexpr int ceil_div(int m, int n) { return (m + n - 1) / n; }
} // namespace

#define BLOCK_SIZE 32

template <uint32_t blockSize, typename T>
__global__ void matmul_kernel(const T *__restrict__ A, const T *__restrict__ B,
                              T *__restrict__ C, int M, int N, int K) {
  int row = blockIdx.x * blockSize + threadIdx.x / blockSize;
  int col = blockIdx.y * blockSize + threadIdx.x % blockSize;
  T tmp = 0.0f;
  if (row >= M || col >= N) {
    return;
  }
  for (int i = 0; i < K; ++i) {
    tmp += A[row * K + i] * B[i * N + col];
  }
  C[row * N + col] = tmp;
}

torch::Tensor handwrite_matmul_cuda(torch::Tensor A, torch::Tensor B) {
  // Check tensor devices and dtypes
  CHECK_CUDA(A);
  CHECK_CUDA(B);
  TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
  TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");

  // Ensure contiguous memory
  A = A.contiguous();
  B = B.contiguous();

  int64_t K = A.size(0);
  int64_t M = A.size(1);
  int64_t N = B.size(1);
  TORCH_CHECK(B.size(0) == K,
              "Dimension mismatch: A.shape[0] must equal B.shape[0]");

  auto C = torch::empty({M, N}, A.options());

  dim3 block(32 * 32); // (x, y)
  dim3 grid(ceil_div(N, 32), ceil_div(M, 32));

  uint32_t shared_mem_needed = sizeof(float) * BLOCK_SIZE * BLOCK_SIZE * 2;
  matmul_kernel<BLOCK_SIZE, float><<<grid, block, shared_mem_needed>>>(
      A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("matmul_kernel failed: ") +
                             cudaGetErrorString(err));
  }

  return C;
}

// Interface for Python
// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
//   m.def("handwrite_matmul_cuda", &handwrite_matmul_cuda, "Matrix Multiply
//   (CUDA)");
// }
