#include "mini-llama/cuda/ops.h"

#include <stdexcept>

#include "../check.h"
#include "mini-llama/validation.h"
#include "reduction.cuh"

namespace mini_llama::cuda {
namespace {

__global__ void Normalize(const float* x, const float* weight, float* y, int n, float eps) {
  float sum = 0;
  for (int i = threadIdx.x; i < n; i += 32) {
    sum += x[i] * x[i];
  }
  const float scale = rsqrtf(block_reduce_sum<32>(sum) / n + eps);
  for (int i = threadIdx.x; i < n; i += 32) {
    y[i] = x[i] * scale * weight[i];
  }
}

}  // namespace

CudaTensor RmsNorm(const CudaTensor& x, const CudaTensor& weight, float eps) {
  if (x.shape().size() != 1 || x.shape() != weight.shape() ||
      !validation::IsNonnegativeFinite(eps)) {
    throw std::invalid_argument("invalid CUDA RMSNorm inputs");
  }
  CudaTensor out({x.shape()[0]});
  Normalize<<<1, 32>>>(x.data(), weight.data(), out.data(), x.shape()[0], eps);
  Check(cudaGetLastError(), "Normalize");
  return out;
}

}  // namespace mini_llama::cuda
