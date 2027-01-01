#pragma once

#include "../check.h"
#include "mini-llama/cuda/quant_registry.h"

namespace mini_llama::cuda {

template <class Format>
__global__ void ReadRowKernel(const typename Format::Block* row, float* dst, int cols) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cols) {
    dst[i] = Format::Decode(row, i);
  }
}

template <class Format>
CudaTensor LaunchReadRow(const CudaQuantizedTensor& weight, int index) {
  const int cols = weight.Shape().back();
  CudaTensor out({cols});
  const auto* w = static_cast<const typename Format::Block*>(weight.Data());
  const auto* row = w + static_cast<std::size_t>(index) * (cols / Format::kElements);
  ReadRowKernel<Format><<<(cols - 1) / 128 + 1, 128>>>(row, out.data(), cols);
  Check(cudaGetLastError(), "ReadRowKernel");
  return out;
}

}  // namespace mini_llama::cuda
