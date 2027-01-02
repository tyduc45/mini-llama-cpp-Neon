#pragma once

#include "forward.h"

namespace mini_llama {

struct CpuBackend {
  using Model = MiniLlamaModel;
  using Cache = KVCache;
  using TensorType = Tensor;

  static constexpr auto Prepare = PrepareCpuModel;
  static constexpr auto ForwardBatch = mini_llama::ForwardBatch;
  static constexpr auto ForwardToken = mini_llama::ForwardToken;
};

}  // namespace mini_llama
