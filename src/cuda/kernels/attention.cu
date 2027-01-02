#include "mini-llama/cuda/ops.h"

#include <cmath>
#include <stdexcept>

#include "../check.h"
#include "reduction.cuh"

namespace mini_llama::cuda {
namespace {

// 一个 warp 负责一个位置，长短上下文使用相同的点积顺序。
__device__ float Score(const float* q, const float* key, int dim, float scale) {
  float dot = 0;
  for (int d = threadIdx.x; d < dim; d += 32) {
    dot += q[d] * key[d];
  }
  return block_reduce_sum<32>(dot) * scale;
}

__device__ void SumValues(const float* probs, const float* values, float* out,
                          int length, int dim, std::size_t stride) {
  const int lane = threadIdx.y * blockDim.x + threadIdx.x;
  for (int d = lane; d < dim; d += blockDim.x * blockDim.y) {
    float sum = 0;
    for (int t = 0; t < length; ++t) {
      sum += probs[t] * values[t * stride + d];
    }
    out[d] = sum;
  }
}

constexpr int kSharedPositions = 128;

// 每个 block 处理一个查询头。分数保留在共享内存，省去临时张量和两次启动。
__global__ void ShortAttention(const float* q, const float* keys, const float* values,
                               float* out, int length, int kv_heads, int dim, float scale) {
  __shared__ float scores[kSharedPositions];
  const int h = blockIdx.x;
  const int kv = h / (gridDim.x / kv_heads);
  const std::size_t stride = static_cast<std::size_t>(kv_heads) * dim;
  for (int t = threadIdx.y; t < length; t += blockDim.y) {
    const auto* key = keys + t * stride + kv * dim;
    const float score = Score(q + h * dim, key, dim, scale);
    if (threadIdx.x == 0) {
      scores[t] = score;
    }
  }
  __syncthreads();
  if (threadIdx.y == 0) {
    softmax<32>(scores, scores, length);
  }
  __syncthreads();

  SumValues(scores, values + kv * dim, out + h * dim, length, dim, stride);
}

__global__ void Scores(const float* q, const float* keys, float* scores,
                       int length, int kv_heads, int dim, float scale) {
  const int t = blockIdx.x * blockDim.y + threadIdx.y;
  if (t >= length) {
    return;
  }
  const int h = blockIdx.y;
  const int kv = h / (gridDim.y / kv_heads);
  const auto* key = keys + (static_cast<std::size_t>(t) * kv_heads + kv) * dim;
  const float score = Score(q + h * dim, key, dim, scale);
  if (threadIdx.x == 0) {
    scores[static_cast<std::size_t>(h) * length + t] = score;
  }
}

__global__ void WeightedSum(const float* probs, const float* values, float* out,
                            int length, int kv_heads, int dim) {
  const int h = blockIdx.x;
  const int kv = h / (gridDim.x / kv_heads);
  const auto* p = probs + static_cast<std::size_t>(h) * length;
  const std::size_t stride = static_cast<std::size_t>(kv_heads) * dim;
  SumValues(p, values + kv * dim, out + h * dim, length, dim, stride);
}

}  // namespace

CudaTensor Attention(const CudaTensor& q, const CudaKVCache& cache, int layer, int pos) {
  cache.Offset(layer, pos);
  const auto base = cache.Offset(layer, 0);
  const int kv_heads = cache.keys().shape()[2];
  const int dim = cache.keys().shape()[3];
  if (q.shape().size() != 2 || q.shape()[1] != dim || q.shape()[0] % kv_heads != 0) {
    throw std::invalid_argument("CUDA attention shape or head count mismatch");
  }
  const int heads = q.shape()[0];
  const int length = pos + 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  const auto* keys = cache.keys().data() + base;
  const auto* values = cache.values().data() + base;
  CudaTensor out(q.shape());
  if (length <= kSharedPositions) {
    ShortAttention<<<heads, dim3(32, 4)>>>(
        q.data(), keys, values, out.data(), length, kv_heads, dim, scale);
    Check(cudaGetLastError(), "ShortAttention");
    return out;
  }

  CudaTensor scores({heads, length});

  Scores<<<dim3(pos / 4 + 1, heads), dim3(32, 4)>>>(
      q.data(), keys, scores.data(), length, kv_heads, dim, scale);
  Check(cudaGetLastError(), "Scores");

  softmax_rows<32><<<heads, 32>>>(scores.data(), length);
  Check(cudaGetLastError(), "softmax_rows");

  WeightedSum<<<heads, 128>>>(scores.data(), values, out.data(), length, kv_heads, dim);
  Check(cudaGetLastError(), "WeightedSum");
  return out;
}

}  // namespace mini_llama::cuda
