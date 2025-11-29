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

  uint32_t localRow = threadIdx.x / blockSize;
  uint32_t localCol = threadIdx.x % blockSize;

  int outputRow = blockIdx.y * blockSize + localRow;
  int outputCol = blockIdx.x * blockSize + localCol;

  __shared__ float As[blockSize][tileK];
  __shared__ float Bs[tileK][blockSize];

  float tmp = 0.0f;
  for (int bkIdx = 0; bkIdx < K; bkIdx += tileK) {
    int aCol = bkIdx + static_cast<int>(localCol);
    int bRow = bkIdx + static_cast<int>(localRow);

    if (outputRow < M && aCol < K) {
      As[localRow][localCol] = A[outputRow * K + aCol];
    } else {
      As[localRow][localCol] = 0.0f;
    }

    if (bRow < K && outputCol < N) {
      Bs[localRow][localCol] = B[bRow * N + outputCol];
    } else {
      Bs[localRow][localCol] = 0.0f;
    }
    __syncthreads();

    for (int dotIdx = 0; dotIdx < tileK; ++dotIdx) {
      tmp += As[localRow][dotIdx] * Bs[dotIdx][localCol];
    }
    __syncthreads();
  }

  if (outputRow < M && outputCol < N) {
    C[outputRow * N + outputCol] = tmp;
  }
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

  dim3 block(BLOCK_SIZE * BLOCK_SIZE); // (x, y) flattened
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
