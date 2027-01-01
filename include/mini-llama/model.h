#ifndef INCLUDE_MINI_LLAMA_MODEL_H_
#define INCLUDE_MINI_LLAMA_MODEL_H_

#include <memory>
#include <vector>

#include "quantized_tensor.h"

namespace mini_llama {

enum class RopeType {
  kNormal,  // 相邻分量配对
  kNeoX,    // 前后两半的对应分量配对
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

namespace cuda {
struct CudaModel;
}

struct MiniLlamaModel {
  ModelConfig config;
  QuantizedTensor token_embedding;   // [vocab_size, dim]
  std::vector<LayerWeights> layers;  // [n_layers]
  QuantizedTensor final_norm;        // [dim]
  QuantizedTensor lm_head;           // [vocab_size, dim]
  std::shared_ptr<const cuda::CudaModel> cuda_weights;
};

enum class MiniLlamaDeviceType { kCpu, kCuda };

// 在 token 循环前准备一次，保留源模型的映射和原始编码。
MiniLlamaModel PrepareModel(const MiniLlamaModel& src,
                            MiniLlamaDeviceType device);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_MODEL_H_
