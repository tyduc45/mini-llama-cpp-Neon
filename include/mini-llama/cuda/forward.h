#pragma once

#include "kv_cache.h"
#include "model.h"

namespace mini_llama::cuda {

Tensor ForwardToken(const CudaModel& model, int token, int pos, CudaKVCache& cache);
Tensor ForwardBatch(const CudaModel& model, const std::vector<int>& tokens,
                    int start_pos, CudaKVCache& cache);

}  // namespace mini_llama::cuda
