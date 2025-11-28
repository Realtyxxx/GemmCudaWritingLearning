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

constexpr uint32_t BLOCK_SIZE = 32;

template <uint32_t blockSize, uint32_t tileK>
__global__ void matmul_kernel(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K) {

  int outputRow = blockIdx.x * blockSize + threadIdx.x / blockSize;
  int outputCol = blockIdx.y * blockSize + threadIdx.x % blockSize;

  if (outputRow >= M || outputCol >= N) {
    return;
  }
  __shared__ float As[blockSize][tileK];
  __shared__ float Bs[tileK][blockSize];

  uint32_t localRow = threadIdx.x / blockSize;
  uint32_t localCol = threadIdx.x % blockSize;

  A += blockIdx.x * blockSize * K;
  B += blockIdx.x * blockSize;

  float tmp = 0.0f;
  for (int bkIdx = 0; bkIdx < K; bkIdx += blockSize) {
    As[localRow][localCol] = A[localRow * K + localCol];
    Bs[localRow][localCol] = B[localRow * N + localCol];
    __syncthreads();
    A += blockSize;
    B += blockSize * K;

    for (int dotIdx = 0; dotIdx < blockSize; ++dotIdx) {
      tmp += As[localRow][dotIdx] * Bs[dotIdx][localCol];
    }
    __syncthreads();
  }
  C[outputRow * N + outputCol] = tmp;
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

  int64_t M = A.size(0);
  int64_t K = A.size(1);
  int64_t N = B.size(1);
  TORCH_CHECK(B.size(0) == K,
              "Dimension mismatch: A.shape[0] must equal B.shape[0]");

  auto C = torch::empty({M, N}, A.options());

  dim3 block(BLOCK_SIZE * BLOCK_SIZE); // (x, y)
  dim3 grid(ceil_div(N, BLOCK_SIZE), ceil_div(M, BLOCK_SIZE));

  matmul_kernel<BLOCK_SIZE, 32><<<grid, block>>>(
      A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("matmul_kernel failed: ") +
                             cudaGetErrorString(err));
  }

  return C;
}
