#include "mini-llama/cuda/forward.h"

#include <algorithm>
#include <stdexcept>

#include "mini-llama/cuda/ops.h"

namespace mini_llama::cuda {
namespace {

CudaTensor ProjectHeads(const CudaTensor& h, const CudaQuantizedTensor& weight,
                        const CudaTensor& bias, int heads, int dim) {
  auto projected = Linear(h, weight);
  if (bias.size()) {
    AddInPlace(projected, bias);
  }
  projected.Reshape({heads, dim});
  return projected;
}

CudaTensor ForwardLayer(const CudaTensor& x, const CudaLayerWeights& w,
                        const ModelConfig& c, int pos, int layer, CudaKVCache& cache) {
  auto h = RmsNorm(x, w.attention_norm, c.rms_norm_eps);
  auto q = ProjectHeads(h, w.wq, w.bq, c.n_heads, c.head_dim);
  auto k = ProjectHeads(h, w.wk, w.bk, c.n_kv_heads, c.head_dim);
  auto v = ProjectHeads(h, w.wv, w.bv, c.n_kv_heads, c.head_dim);
  Rope(q, k, pos, c.rope_theta, c.rope_type);

  cache.Write(layer, pos, k, v);
  auto attn = Attention(q, cache, layer, pos);
  attn.Reshape({c.n_heads * c.head_dim});
  auto residual = Linear(attn, w.wo);
  AddInPlace(residual, x);

  auto h2 = RmsNorm(residual, w.ffn_norm, c.rms_norm_eps);
  auto gate = Linear(h2, w.w_gate);
  auto up = Linear(h2, w.w_up);
  auto out = Linear(SwiGlu(gate, up), w.w_down);
  AddInPlace(out, residual);
  return out;
}

CudaTensor HiddenState(const CudaModel& model, int token, int pos, CudaKVCache& cache) {
  auto x = ReadRow(model.token_embedding, token);
  for (int layer = 0; layer < model.config.n_layers; ++layer) {
    x = ForwardLayer(x, model.layers[layer], model.config, pos, layer, cache);
  }
  return x;
}

}  // namespace

Tensor ForwardBatch(const CudaModel& model, const std::vector<int>& tokens,
                    int start_pos, CudaKVCache& cache) {
  const int limit = std::min(model.config.max_seq_len, cache.capacity());
  if (tokens.empty() || start_pos < 0 || start_pos >= limit ||
      tokens.size() > static_cast<std::size_t>(limit - start_pos)) {
    throw std::out_of_range("invalid CUDA batch or position");
  }

  // 提示词中间位置只需写 KV，只有末位需要词表投影和回传。
  CudaTensor x;
  int pos = start_pos;
  for (int token : tokens) {
    x = HiddenState(model, token, pos++, cache);
  }
  auto h = RmsNorm(x, model.final_norm, model.config.rms_norm_eps);
  const auto& head = model.lm_head ? *model.lm_head : model.token_embedding;
  return Linear(h, head).Download();
}

Tensor ForwardToken(const CudaModel& model, int token, int pos, CudaKVCache& cache) {
  return ForwardBatch(model, {token}, pos, cache);
}

}  // namespace mini_llama::cuda
