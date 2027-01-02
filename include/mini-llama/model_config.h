#pragma once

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

}  // namespace mini_llama
