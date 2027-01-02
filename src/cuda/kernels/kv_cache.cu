#include "mini-llama/cuda/kv_cache.h"

#include <stdexcept>

#include "../check.h"

namespace mini_llama::cuda {
namespace {

// 每层只追加一个位置，合并两个小向量的设备复制。
__global__ void WriteKV(float* keys, float* values, const float* k,
                        const float* v, std::size_t n) {
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    keys[i] = k[i];
    values[i] = v[i];
  }
}

}  // namespace

void CudaKVCache::Write(int layer, int pos, const CudaTensor& k,
                        const CudaTensor& v) {
  const auto offset = Offset(layer, pos);
  const auto& s = keys_.shape();
  if (k.shape().size() != 2 || k.shape()[0] != s[2] || k.shape()[1] != s[3] ||
      v.shape() != k.shape()) {
    throw std::invalid_argument("CUDA KV shape mismatch");
  }
  WriteKV<<<1, 128>>>(keys_.data() + offset, values_.data() + offset,
                      k.data(), v.data(), k.size());
  Check(cudaGetLastError(), "WriteKV");
}

}  // namespace mini_llama::cuda
