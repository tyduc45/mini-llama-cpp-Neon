#pragma once

#include "kv_cache.h"
#include "mini-llama/model_config.h"
#include "quantized_tensor.h"

namespace mini_llama::cuda {

CudaTensor Linear(const CudaTensor& x, const CudaQuantizedTensor& weight,
                  const CudaTensor* add = nullptr);
CudaTensor ReadRow(const CudaQuantizedTensor& weight, int row);
CudaTensor RmsNorm(const CudaTensor& x, const CudaTensor& weight, float eps);
void AddInPlace(CudaTensor& x, const CudaTensor& delta);
CudaTensor SwiGlu(const CudaTensor& gate, const CudaTensor& up);
void Rope(CudaTensor& q, CudaTensor& k, int pos, float theta, RopeType type);
CudaTensor Attention(const CudaTensor& q, const CudaKVCache& cache, int layer, int pos);

}  // namespace mini_llama::cuda
