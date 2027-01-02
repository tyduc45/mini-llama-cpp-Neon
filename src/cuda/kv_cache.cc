#include "mini-llama/cuda/kv_cache.h"

#include <stdexcept>
#include <utility>

namespace mini_llama::cuda {

CudaKVCache::CudaKVCache(int layers, int positions, int heads, int dim)
    : keys_({layers, positions, heads, dim}), values_(keys_.shape()) {}

std::size_t CudaKVCache::Offset(int layer, int pos) const {
  const auto& s = keys_.shape();
  if (layer < 0 || layer >= s[0] || pos < 0 || pos >= s[1]) {
    throw std::out_of_range("CUDA KV layer or position out of range");
  }
  const std::size_t slot = static_cast<std::size_t>(layer) * capacity() + pos;
  return slot * s[2] * s[3];
}

void CudaKVCache::Reserve(int positions) {
  if (positions <= capacity()) {
    return;
  }
  const auto& s = keys_.shape();
  CudaKVCache larger(s[0], positions, s[2], s[3]);
  // 扩容会改变层间步长，每层分别迁移，旧数据始终留在设备上。
  const auto count = keys_.size() / s[0];
  for (int layer = 0; layer < s[0]; ++layer) {
    const auto from = Offset(layer, 0);
    const auto to = larger.Offset(layer, 0);
    larger.keys_.CopyFrom(keys_, from, to, count);
    larger.values_.CopyFrom(values_, from, to, count);
  }
  *this = std::move(larger);
}

}  // namespace mini_llama::cuda
