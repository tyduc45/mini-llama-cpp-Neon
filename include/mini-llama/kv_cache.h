#ifndef INCLUDE_MINI_LLAMA_KV_CACHE_H
#define INCLUDE_MINI_LLAMA_KV_CACHE_H

#include "tensor.h"

namespace mini_llama {
class KVCache {
public:
  Tensor keys;
  Tensor values;
  KVCache(int n_layers, int max_seq_len, int n_kv_heads, int head_dim) {
    keys = MakeTensor4D(n_layers, max_seq_len, n_kv_heads, head_dim);
    values = MakeTensor4D(n_layers, max_seq_len, n_kv_heads, head_dim);
  }
  int capacity() const { return keys.shape.at(1); }
  void Reserve(int positions);
  void Write(int layer, int pos, const Tensor &k, const Tensor &v);
  const float *KeyPtr(int layer, int pos, int kv_head) const;
  const float *ValuePtr(int layer, int pos, int kv_head) const;
};
} // namespace mini_llama
#endif
