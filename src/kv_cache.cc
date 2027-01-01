#include "../include/mini-llama/kv_cache.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace mini_llama {
namespace {

std::size_t HeadOffset(const Tensor &cache, int layer, int pos, int kv_head,
                       const char *name) {
  if (cache.num_dims() != 4) {
    throw std::runtime_error(std::string(name) + " must be a 4D tensor");
  }
  cache.ValidateStorage(name);
  const auto &shape = cache.shape;
  if (layer < 0 || layer >= shape[0] || pos < 0 || pos >= shape[1] ||
      kv_head < 0 || kv_head >= shape[2]) {
    throw std::out_of_range(std::string(name) + " index out of range");
  }

  const std::size_t slot = static_cast<std::size_t>(layer) * shape[1] + pos;
  return (slot * shape[2] + kv_head) * shape[3];
}

} // namespace

void KVCache::Reserve(int positions) {
  if (positions <= capacity()) {
    return;
  }
  if (keys.num_dims() != 4 || keys.shape != values.shape) {
    throw std::runtime_error("KVCache::Reserve expected matching 4D tensors");
  }
  keys.ValidateStorage("keys");
  values.ValidateStorage("values");
  const auto &shape = keys.shape;
  KVCache larger(shape[0], positions, shape[2], shape[3]);
  // 序列长度是第二维，扩容改变层间步长，每层分别搬迁。
  const auto old_stride = keys.size() / shape[0];
  const auto new_stride = larger.keys.size() / shape[0];
  for (int layer = 0; layer < shape[0]; ++layer) {
    std::copy_n(keys.data.data() + layer * old_stride, old_stride,
                larger.keys.data.data() + layer * new_stride);
    std::copy_n(values.data.data() + layer * old_stride, old_stride,
                larger.values.data.data() + layer * new_stride);
  }
  *this = std::move(larger);
}

void KVCache::Write(int layer, int pos, const Tensor &k, const Tensor &v) {
  const auto offset = HeadOffset(keys, layer, pos, 0, "keys");
  if (keys.shape != values.shape) {
    throw std::runtime_error(
        "KVCache::Write keys and values must have the same shape");
  }
  values.ValidateStorage("values");
  if (k.num_dims() != 2 || k.shape != v.shape || k.shape[0] != keys.shape[2] ||
      k.shape[1] != keys.shape[3]) {
    throw std::out_of_range(
        "KVCache::Write expected [n_kv_heads, head_dim] tensors");
  }
  k.ValidateStorage("KVCache::Write k");
  v.ValidateStorage("KVCache::Write v");

  std::copy(k.data.begin(), k.data.end(), keys.data.data() + offset);
  std::copy(v.data.begin(), v.data.end(), values.data.data() + offset);
}

const float *KVCache::KeyPtr(int layer, int pos, int kv_head) const {
  return keys.data.data() + HeadOffset(keys, layer, pos, kv_head, "keys");
}

const float *KVCache::ValuePtr(int layer, int pos, int kv_head) const {
  return values.data.data() + HeadOffset(values, layer, pos, kv_head, "values");
}

} // namespace mini_llama
