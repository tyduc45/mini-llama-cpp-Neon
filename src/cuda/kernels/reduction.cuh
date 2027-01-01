#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>

namespace mini_llama::cuda {

template <std::size_t block_size> __device__ float block_reduce_max(float x) {
  static_assert(block_size == 32);
  for (int stride = 16; stride > 0; stride /= 2) {
    x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, stride));
  }
  return __shfl_sync(0xffffffffu, x, 0);
}

template <std::size_t block_size> __device__ float block_reduce_sum(float x) {
  static_assert(block_size == 32);
  for (int stride = 16; stride > 0; stride /= 2) {
    x += __shfl_down_sync(0xffffffffu, x, stride);
  }
  return __shfl_sync(0xffffffffu, x, 0);
}

// 每个元素始终由同一线程读写，允许 in 和 out 指向同一行。
template <std::size_t block_size = 32>
__device__ void softmax(const float *in, float *out, std::size_t len) {
  float local_max = -CUDART_INF_F;
  for (std::size_t i = threadIdx.x; i < len; i += block_size) {
    local_max = fmaxf(local_max, in[i]);
  }
  const float max_val = block_reduce_max<block_size>(local_max);

  float local_sum = 0.0f;
  for (std::size_t i = threadIdx.x; i < len; i += block_size) {
    const float e = __expf(in[i] - max_val);
    out[i] = e;
    local_sum += e;
  }
  const float sum = block_reduce_sum<block_size>(local_sum);
  for (std::size_t i = threadIdx.x; i < len; i += block_size) {
    out[i] /= sum;
  }
}

template <std::size_t block_size>
__global__ void softmax_rows(float *scores, std::size_t len) {
  float *row = scores + blockIdx.x * len;
  softmax<block_size>(row, row, len);
}

}  // namespace mini_llama::cuda
