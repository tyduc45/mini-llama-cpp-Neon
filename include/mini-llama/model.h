#ifndef INCLUDE_MINI_LLAMA_MODEL_H_
#define INCLUDE_MINI_LLAMA_MODEL_H_

#include <vector>

#include "tensor.h"

namespace mini_llama {

enum class RopeType {
  kNormal, // 相邻分量配对
  kNeoX,   // 前后两半的对应分量配对
};

struct ModelConfig {
  int vocab_size = 128;
  int dim = 32;
  int hidden_dim = 86;
  int n_layers = 2;
  int n_heads = 4;
  int n_kv_heads = 4;
  int head_dim = 8;
  int max_seq_len = 128;
  float rope_theta = 10000.0f;
  float rms_norm_eps = 1e-5f;
  RopeType rope_type = RopeType::kNormal;
};

// q_dim = n_heads * head_dim，kv_dim = n_kv_heads * head_dim。
struct LayerWeights {
  Tensor attention_norm; // [dim]
  Tensor wq;             // [q_dim, dim]
  Tensor wk;             // [kv_dim, dim]
  Tensor wv;             // [kv_dim, dim]
  Tensor bq;             // 可选 [q_dim]
  Tensor bk;             // 可选 [kv_dim]
  Tensor bv;             // 可选 [kv_dim]
  Tensor wo;             // [dim, q_dim]
  Tensor ffn_norm;       // [dim]
  Tensor w_gate;         // [hidden_dim, dim]
  Tensor w_up;           // [hidden_dim, dim]
  Tensor w_down;         // [dim, hidden_dim]
};

struct MiniLlamaModel {
  ModelConfig config;
  Tensor token_embedding;           // [vocab_size, dim]
  std::vector<LayerWeights> layers; // [n_layers]
  Tensor final_norm;                // [dim]
  Tensor lm_head;                   // [vocab_size, dim]
};

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_MODEL_H_
