#include "../include/mini-llama/kv_cache.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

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
