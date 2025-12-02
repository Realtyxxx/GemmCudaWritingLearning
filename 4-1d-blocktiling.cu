#include <cassert>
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

constexpr uint32_t BM = 64;
constexpr uint32_t BN = 64;
constexpr uint32_t BK = 8;
constexpr uint32_t TM = 8;

template <uint32_t BM, uint32_t BK, uint32_t BN, uint32_t TM>
__global__ void matmul_kernel(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K) {

  const int cRow = blockIdx.y;
  const int cCol = blockIdx.x;

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // move to this kernel space;
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  assert(BM * BK == blockDim.x);
  assert(BN * BK == blockDim.x);

  // ! for compute C;
  const uint32_t threadCol = threadIdx.x % BN;
  const uint32_t threadRow = threadIdx.x / BN; // each thread compute TM row

  // ! A shared_mem access
  const uint32_t innerColA = threadIdx.x % BK;
  const uint32_t innerRowA = threadIdx.x / BK;

  // ! B shared mem access
  const uint32_t innerColB = threadIdx.x % BN;
  const uint32_t innerRowB = threadIdx.x / BN;

  float temp_result[TM] = {0}; // every threads need to compute 8 place

  for (int bK = 0; bK < K; bK += BK) {
    // ! read from global, store to shared
    const int globalARow = cRow * BM + innerRowA;
    const int globalACol = bK + innerColA;
    const bool aInBounds = globalARow < M && globalACol < K;
    As[innerRowA * BK + innerColA] =
        aInBounds ? A[innerRowA * K + innerColA] : 0.0f;

    const int globalBRow = bK + innerRowB;
    const int globalBCol = cCol * BN + innerColB;
    const bool bInBounds = globalBRow < K && globalBCol < N;
    Bs[innerRowB * BN + innerColB] =
        bInBounds ? B[innerRowB * N + innerColB] : 0.0f;

    __syncthreads();
    // iterate
    A += BK;
    B += BK * N;

    for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
      float tmpB = Bs[dotIdx * BN + threadCol];
      for (int t = 0; t < TM; ++t) {
        temp_result[t] += As[(threadRow * TM + t) * BK + dotIdx] * tmpB;
      }
    }
    __syncthreads();
  }
  for (int t = 0; t < TM; ++t) {
    const int globalCRow = cRow * BM + threadRow * TM + t;
    const int globalCCol = cCol * BN + threadCol;
    if (globalCRow < M && globalCCol < N) {
      C[(TM * threadRow + t) * N + threadCol] = temp_result[t];
    }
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
              "Dimension mismatch: A.shape[1] must equal B.shape[0]");

  auto C = torch::empty({M, N}, A.options());

  dim3 block(BM * BN / TM); // (x, y)
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));

  matmul_kernel<BM, BK, BN, TM><<<grid, block>>>(
      A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("matmul_kernel failed: ") +
                             cudaGetErrorString(err));
  }

  return C;
}
