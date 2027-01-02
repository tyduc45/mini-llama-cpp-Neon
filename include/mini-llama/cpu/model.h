#pragma once

#include "mini-llama/model_weights.h"
#include "tensor.h"

namespace mini_llama {

struct CpuBackend;

struct CpuLayerWeights {
  Tensor attention_norm;
  Tensor wq, wk, wv;
  Tensor bq, bk, bv;
  Tensor wo;
  Tensor ffn_norm;
  Tensor w_gate, w_up, w_down;
};

struct MiniLlamaModel {
  using Backend = CpuBackend;

  ModelConfig config;
  QuantizedTensor token_embedding;
  std::vector<CpuLayerWeights> layers;
  Tensor final_norm;
  Tensor lm_head;
};

MiniLlamaModel PrepareCpuModel(const ModelWeights& weights);

}  // namespace mini_llama
