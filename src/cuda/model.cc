#include "mini-llama/cuda/model.h"

#include <limits>
#include <stdexcept>

#include "mini-llama/cuda/ops.h"
#include "mini-llama/cuda/quant_registry.h"
#include "mini-llama/validation.h"

namespace mini_llama::cuda {
namespace {

ModelConfig Validate(const MiniLlamaModel& src) {
  const auto& c = src.config;
  if (c.n_layers <= 0 || src.layers.size() != static_cast<std::size_t>(c.n_layers) ||
      c.dim <= 0 || c.hidden_dim <= 0 || c.vocab_size <= 0 || c.max_seq_len <= 0 ||
      c.n_heads <= 0 || c.n_kv_heads <= 0 || c.n_heads % c.n_kv_heads ||
      c.head_dim <= 0 || c.head_dim % 2 ||
      c.n_heads > std::numeric_limits<int>::max() / c.head_dim ||
      !validation::IsNonnegativeFinite(c.rms_norm_eps) ||
      !validation::IsPositiveFinite(c.rope_theta)) {
    throw std::invalid_argument("invalid CUDA model configuration");
  }
  return c;
}

CudaQuantizedTensor Matrix(const QuantizedTensor& src, int rows, int cols) {
  if (src.Shape() != std::vector<int>{rows, cols}) {
    throw std::invalid_argument("invalid CUDA weight shape");
  }
  GetQuantOps(src.Type());
  return CudaQuantizedTensor(src);
}

CudaTensor Vector(const QuantizedTensor& src, int size) {
  if (src.Shape() != std::vector<int>{size}) {
    throw std::invalid_argument("invalid CUDA vector shape");
  }
  // 归一化和偏置只在加载时解码一次，沿用该格式的 GPU 读行算子。
  return ReadRow(CudaQuantizedTensor(src), 0);
}

CudaTensor Bias(const QuantizedTensor& src, int size) {
  return src.Empty() ? CudaTensor{} : Vector(src, size);
}

}  // namespace

CudaModel::CudaModel(const MiniLlamaModel& src)
    : config(Validate(src)),
      token_embedding(Matrix(src.token_embedding, config.vocab_size, config.dim)),
      final_norm(Vector(src.final_norm, config.dim)) {
  const auto& c = config;
  const int q = c.n_heads * c.head_dim;
  const int kv = c.n_kv_heads * c.head_dim;
  layers.reserve(c.n_layers);
  for (const auto& w : src.layers) {
    layers.push_back({
        Vector(w.attention_norm, c.dim),
        Matrix(w.wq, q, c.dim), Matrix(w.wk, kv, c.dim), Matrix(w.wv, kv, c.dim),
        Bias(w.bq, q), Bias(w.bk, kv), Bias(w.bv, kv),
        Matrix(w.wo, c.dim, q),
        Vector(w.ffn_norm, c.dim),
        Matrix(w.w_gate, c.hidden_dim, c.dim), Matrix(w.w_up, c.hidden_dim, c.dim),
        Matrix(w.w_down, c.dim, c.hidden_dim),
    });
  }
  if (src.lm_head.Data() != src.token_embedding.Data() ||
      src.lm_head.Type() != src.token_embedding.Type() ||
      src.lm_head.Shape() != src.token_embedding.Shape()) {
    lm_head.emplace(Matrix(src.lm_head, c.vocab_size, c.dim));
  }
}

}  // namespace mini_llama::cuda
