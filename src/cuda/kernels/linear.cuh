#pragma once

#include "../check.h"
#include "mini-llama/cuda/quant_registry.h"
#include "reduction.cuh"

namespace mini_llama::cuda {

// 每个 warp 计算一个输出。Linear 和词嵌入共享同一个权重解码方法。
template <class Format>
__global__ void LinearKernel(const float* x, const typename Format::Block* w,
                             float* y, int rows, int cols) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= rows) {
    return;
  }
  const auto* weights = w + static_cast<std::size_t>(row) * (cols / Format::kElements);
  float sum = 0;
  for (int i = threadIdx.x; i < cols; i += 32) {
    sum += x[i] * Format::Decode(weights, i);
  }
  sum = block_reduce_sum<32>(sum);
  if (threadIdx.x == 0) {
    y[row] = sum;
  }
}

template <class Format>
CudaTensor LaunchLinear(const CudaTensor& x, const CudaQuantizedTensor& weight) {
  const int rows = weight.Shape()[0];
  CudaTensor y({rows});
  const auto* w = static_cast<const typename Format::Block*>(weight.Data());
  constexpr int warps = 4;
  LinearKernel<Format><<<(rows - 1) / warps + 1, dim3(32, warps)>>>(
      x.data(), w, y.data(), rows, weight.Shape()[1]);
  Check(cudaGetLastError(), "LinearKernel");
  return y;
}

}  // namespace mini_llama::cuda
