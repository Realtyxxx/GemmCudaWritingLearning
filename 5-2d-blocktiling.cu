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

constexpr uint32_t BM = 128;
constexpr uint32_t BN = 128;
constexpr uint32_t BK = 8;
constexpr uint32_t TM = 8;
constexpr uint32_t TC = 8;

// ! The compute Intensity is X * Y ^ 2 // 2 * X * Y ; and this shall be the
// value of Compute // Memory

template <uint32_t BM, uint32_t BK, uint32_t BN, uint32_t TM, uint32_t TC>
__global__ void __launch_bounds__((BM * BN) / (TM * TC)) matmul_kernel(const float *__restrict__ A,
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

  // ! for compute C;
  const uint32_t threadRow = threadIdx.x / (BN / TM);
  const uint32_t threadCol = threadIdx.x % (BN / TM);

  // ! A shared_mem access
  const uint32_t innerColA = threadIdx.x % (BK);
  const uint32_t innerRowA = threadIdx.x / (BK);

  const uint32_t innerColB = threadIdx.x % (BN);
  const uint32_t innerRowB = threadIdx.x / (BN);

  // blockDim.x == 16 * 16 == 256

  const uint32_t strideA = blockDim.x / BK;
  const uint32_t strideB = blockDim.x / BN;

  float temp_result[TM * TC] = {0}; // 每线程计算一个 TMxTC 子块
  float regM[TM] = {0};
  float regN[TC] = {0};

  for (int bK = 0; bK < K; bK += BK) {
    for (int iterRowA = 0; iterRowA < BM; iterRowA += strideA) { // row iter
      const int globalARow = cRow * BM + iterRowA + innerRowA;
      const int globalACol = bK + innerColA;
      const bool aInBounds = globalARow < M && globalACol < K;
      As[(iterRowA + innerRowA) * BK + innerColA] =
          aInBounds ? A[(iterRowA + innerRowA) * K + innerColA] : 0.0f;
    }
    for (int iterRowB = 0; iterRowB < BK; iterRowB += strideB) { // row iter
      const int globalBRow = bK + iterRowB + innerRowB;
      const int globalBCol = cCol * BN + innerColB;
      const bool bInBounds = globalBRow < K && globalBCol < N;
      Bs[(iterRowB + innerRowB) * BN + innerColB] =
          bInBounds ? B[(iterRowB + innerRowB) * N + innerColB] : 0.0f;
    }

    __syncthreads();

    A += BK;
    B += BK * N;

#if 1

    for (uint32_t dotIdx = 0; dotIdx < BK; ++dotIdx) {

      for (int i = 0; i < TM; ++i) {
        regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
      }
      for (int i = 0; i < TC; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TC + i];
      }

      for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TC; ++j) {
          temp_result[i * TC + j] += regM[i] * regN[j];
        }
      }
    }
    __syncthreads();

#else
    for (int tk = 0; tk < BK; tk++) {
      for (int tc = 0; tc < TC; tc++) {
        float tmpB = Bs[tk * BN + threadCol * TC + tc];
        for (int tm = 0; tm < TM; tm++) {
          temp_result[tm * TM + tc] +=
              As[(threadRow * TM + tm) * BK + tk] * tmpB;
        }
      }
    }
    __syncthreads();
#endif
  }
  for (int tm = 0; tm < TM; tm++) {
    for (int tc = 0; tc < TC; tc++) {
      const int globalCRow = cRow * BM + threadRow * TM + tm;
      const int globalCCol = cCol * BN + threadCol * TC + tc;
      if (globalCRow < M && globalCCol < N) {
        C[(threadRow * TM + tm) * N + (threadCol * TC + tc)] =
            temp_result[tm * TC + tc];
      }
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

  dim3 block(BM * BN / TM / TC, 1,
             1);

  dim3 grid(ceil_div(N, BN), ceil_div(M, BM), 1);

  matmul_kernel<BM, BK, BN, TM, TC><<<grid, block>>>(
      A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("matmul_kernel failed: ") +
                             cudaGetErrorString(err));
  }

  return C;
}
