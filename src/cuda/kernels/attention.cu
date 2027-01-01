#include "mini-llama/cuda/ops.h"

#include <cmath>
#include <stdexcept>

#include "../check.h"
#include "reduction.cuh"

namespace mini_llama::cuda {
namespace {

// 同组查询头共享 K 和 V。每个 warp 计算一个 (head, position) 的分数。
__global__ void Scores(const float* q, const float* keys, float* scores,
                       int length, int kv_heads, int dim, float scale) {
  const int t = blockIdx.x * blockDim.y + threadIdx.y;
  if (t >= length) {
    return;
  }
  const int h = blockIdx.y;
  const int kv = h / (gridDim.y / kv_heads);
  const auto* key = keys + (static_cast<std::size_t>(t) * kv_heads + kv) * dim;
  float dot = 0;
  for (int d = threadIdx.x; d < dim; d += 32) {
    dot += q[h * dim + d] * key[d];
  }
  dot = block_reduce_sum<32>(dot);
  if (threadIdx.x == 0) {
    scores[static_cast<std::size_t>(h) * length + t] = dot * scale;
  }
}

__global__ void WeightedSum(const float* probs, const float* values, float* out,
                            int length, int kv_heads, int dim) {
  const int h = blockIdx.x;
  const int kv = h / (gridDim.x / kv_heads);
  const auto* p = probs + static_cast<std::size_t>(h) * length;
  const std::size_t stride = static_cast<std::size_t>(kv_heads) * dim;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float sum = 0;
    for (int t = 0; t < length; ++t) {
      sum += p[t] * values[t * stride + kv * dim + d];
    }
    out[h * dim + d] = sum;
  }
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
  CudaTensor scores({heads, length});
  CudaTensor out(q.shape());

  Scores<<<dim3(pos / 4 + 1, heads), dim3(32, 4)>>>(
      q.data(), cache.keys().data() + base, scores.data(), length, kv_heads, dim,
      1.0f / std::sqrt(static_cast<float>(dim)));
  Check(cudaGetLastError(), "Scores");

  softmax_rows<32><<<heads, 32>>>(scores.data(), length);
  Check(cudaGetLastError(), "softmax_rows");

  WeightedSum<<<heads, 128>>>(scores.data(), cache.values().data() + base,
                             out.data(), length, kv_heads, dim);
  Check(cudaGetLastError(), "WeightedSum");
  return out;
}

}  // namespace mini_llama::cuda
