#pragma once

#include <optional>

#include "mini-llama/model_weights.h"
#include "quantized_tensor.h"
#include "tensor.h"

namespace mini_llama {
struct CudaBackend;
}

namespace mini_llama::cuda {

struct CudaLayerWeights {
  CudaTensor attention_norm;
  CudaQuantizedTensor wq, wk, wv;
  CudaTensor bq, bk, bv;
  CudaQuantizedTensor wo;
  CudaTensor ffn_norm;
  CudaQuantizedTensor w_gate, w_up, w_down;
};

struct CudaModel {
  using Backend = CudaBackend;

  explicit CudaModel(const ModelWeights& src);

  ModelConfig config;
  CudaQuantizedTensor token_embedding;
  std::vector<CudaLayerWeights> layers;
  CudaTensor final_norm;
  // GGUF 省略输出矩阵时，直接复用词嵌入显存。
  std::optional<CudaQuantizedTensor> lm_head;
};

}  // namespace mini_llama::cuda
