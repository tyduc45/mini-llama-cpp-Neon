#pragma once

#include <vector>

#include "model_config.h"
#include "quantized_tensor.h"

namespace mini_llama {

// q_dim = n_heads * head_dim，kv_dim = n_kv_heads * head_dim。
struct LayerWeights {
  QuantizedTensor attention_norm;  // [dim]
  QuantizedTensor wq;              // [q_dim, dim]
  QuantizedTensor wk;              // [kv_dim, dim]
  QuantizedTensor wv;              // [kv_dim, dim]
  QuantizedTensor bq;              // 可选 [q_dim]
  QuantizedTensor bk;              // 可选 [kv_dim]
  QuantizedTensor bv;              // 可选 [kv_dim]
  QuantizedTensor wo;              // [dim, q_dim]
  QuantizedTensor ffn_norm;        // [dim]
  QuantizedTensor w_gate;          // [hidden_dim, dim]
  QuantizedTensor w_up;            // [hidden_dim, dim]
  QuantizedTensor w_down;          // [dim, hidden_dim]
};

// 加载器保留原始权重编码。每个后端只在初始化时转换一次。
struct ModelWeights {
  ModelConfig config;
  QuantizedTensor token_embedding;   // [vocab_size, dim]
  std::vector<LayerWeights> layers;  // [n_layers]
  QuantizedTensor final_norm;        // [dim]
  QuantizedTensor lm_head;           // [vocab_size, dim]
};

}  // namespace mini_llama
