#pragma once

#include "forward.h"

namespace mini_llama {

struct CudaBackend {
  using Model = cuda::CudaModel;
  using Cache = cuda::CudaKVCache;
  using TensorType = cuda::CudaTensor;

  static Model Prepare(const ModelWeights& weights) { return Model(weights); }
  static constexpr auto ForwardBatch = cuda::ForwardBatch;
  static constexpr auto ForwardToken = cuda::ForwardToken;
};

}  // namespace mini_llama
