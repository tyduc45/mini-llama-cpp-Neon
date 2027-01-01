#pragma once

#include "tensor.h"

namespace mini_llama::cuda {

// [layer, position, kv_head, head_dim]
class CudaKVCache {
 public:
  CudaKVCache(int layers, int positions, int heads, int dim);

  int capacity() const { return keys_.shape()[1]; }
  const CudaTensor& keys() const { return keys_; }
  const CudaTensor& values() const { return values_; }

  void Reserve(int positions);
  void Write(int layer, int pos, const CudaTensor& k, const CudaTensor& v);
  std::size_t Offset(int layer, int pos) const;

 private:
  CudaTensor keys_;
  CudaTensor values_;
};

}  // namespace mini_llama::cuda
